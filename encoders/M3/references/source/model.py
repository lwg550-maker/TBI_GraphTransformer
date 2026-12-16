"""Dual-clock event Transformer with optional organ-level attention."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import CAP_H, LANDMARKS

def load_ontology(path=None):
    path = Path(path) if path else Path(__file__).parent / "assets" / "ontology.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    vocabulary = registry["vocabulary"]
    organs = registry["organs"]
    membership = registry["token_to_organ"]
    if len(set(vocabulary)) != len(vocabulary) or len(set(organs)) != len(organs):
        raise ValueError("Vocabulary and organ names must be unique")
    if set(membership) - set(vocabulary):
        raise ValueError("Mapped token missing from vocabulary")
    # Padding, CLS and unassigned concepts have no direct organ membership.
    index = torch.tensor([-1, -1] + [organs.index(membership[k]) if k in membership
                                      else -1 for k in vocabulary], dtype=torch.long)
    edges = torch.zeros((len(organs), len(organs)), dtype=torch.bool)
    for left, right in registry["edges"]:
        i, j = organs.index(left), organs.index(right)
        if i == j or edges[i, j]:
            raise ValueError("Organ priors require unique undirected edges")
        edges[i, j] = edges[j, i] = True
    return vocabulary, index, edges


def pack_windows(windows, device):
    """Pack (concept IDs, four fields, ICU landmark hours) with one visible CLS."""
    if not windows:
        raise ValueError("At least one window required")
    length = 1 + max(len(ids) for ids, _, _ in windows)
    ids = torch.zeros(len(windows), length, dtype=torch.long)
    fields = torch.zeros(len(windows), length, 4, dtype=torch.float32)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    hours = torch.empty(len(windows), dtype=torch.float32)
    for i, (tokens, values, hour) in enumerate(windows):
        if hour not in LANDMARKS:
            raise ValueError("Input landmark is outside the rolling ICU schedule")
        hours[i] = float(hour)
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        values = torch.as_tensor(values, dtype=torch.float32).reshape(-1, 4)
        if tokens.shape != values.shape[:1] or (tokens < 2).any():
            raise ValueError("Each event needs a concept ID >= 2 and four input fields")
        stop = 1 + len(tokens)
        ids[i, 0] = 1
        ids[i, 1:stop] = tokens
        fields[i, 1:stop] = values
        valid[i, :stop] = True
    allow = None if valid.all() else valid[:, None, None, :].to(device)
    return ids.to(device), fields.to(device), allow, hours.to(device)


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("width must be divisible by a positive head count")
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.post = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 3 * width), nn.SiLU(), nn.Linear(3 * width, width))

    def forward(self, x, allowed, organ_bias=None):
        batch, seq, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, seq, 3, self.heads, width // self.heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        if organ_bias is None:
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0., is_causal=False)
        else:
            # The short organ sequence permits an explicit differentiable logit bias.
            scores = (q @ k.transpose(-1, -2)).float() * q.shape[-1] ** -0.5
            scores = (scores + organ_bias).masked_fill(~allowed, float("-inf"))
            z = scores.softmax(dim=-1).to(v.dtype) @ v
        x = x + self.mix(z.transpose(1, 2).reshape(batch, seq, width))
        return x + self.ff(self.post(x))


class OrganReadout(nn.Module):
    def __init__(self, organ_index, adjacency, width, heads, graph):
        super().__init__()
        self.register_buffer("organ_index", organ_index.clone().long())
        # CLS supplies an always-visible key. Only organ pairs receive the prior.
        self.register_buffer("prior", F.pad(adjacency.bool(), (1, 0, 1, 0)))
        n_organs = adjacency.shape[0]
        self.identity = nn.Parameter(torch.empty(n_organs, width))
        nn.init.normal_(self.identity, std=0.02)
        self.attention = AttentionBlock(width, heads)
        self.mix = nn.Linear(width, width, bias=False)
        self.gain = nn.Parameter(torch.tensor(0.1))
        self.prior_strength = nn.Parameter(torch.ones(heads)) if graph else None

    def forward(self, x, ids, allow):
        # Dense membership over nine organs avoids atomic scatter in the pooling sum.
        group = self.organ_index[ids]
        n_organs = self.identity.shape[0]
        membership = F.one_hot(group + 1, n_organs + 1)[:, :, 1:].bool()
        if allow is not None:
            membership = membership & allow[:, 0, 0, :, None]
        with torch.autocast(device_type=x.device.type, enabled=False):
            pool = membership.transpose(1, 2).float()
            counts = pool.sum(dim=-1, keepdim=True)
            mean = (pool @ x.float()) / counts.clamp_min(1)
        present = counts.squeeze(-1) > 0
        organs = mean.to(x.dtype) + self.identity
        tokens = torch.cat((x[:, :1], organs), dim=1)
        allowed_keys = F.pad(present, (1, 0), value=True)[:, None, None, :]
        bias = self.prior.float() * (self.prior_strength[:, None, None]
                                     if self.prior_strength is not None else 0.)
        updated = self.attention(tokens, allowed_keys, bias)[:, 1:]
        combined = (updated * present.unsqueeze(-1)).sum(dim=1)
        combined = combined / present.sum(dim=1, keepdim=True).clamp_min(1)
        return x[:, 0] + self.gain * self.mix(combined)


class GraphTransformer(nn.Module):
    """All arms return occurrence, last numeric value and vital proportion logits.

    encode() returns the reusable patient-window representation. Inputs exclude any
    event that was unavailable at the requested landmark. Use pack_windows for padding.
    """

    def __init__(self, arm, organ_index, adjacency, width=128, heads=4, blocks=4):
        super().__init__()
        if arm not in ("baseline", "organ", "graph"):
            raise ValueError("Unknown model arm")
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1] or not adjacency.shape[0]:
            raise ValueError("Organ adjacency must be a non-empty square matrix")
        if not torch.equal(adjacency, adjacency.T) or adjacency.diagonal().any():
            raise ValueError("Organ prior must be symmetric with zero diagonal")
        if (organ_index.ndim != 1 or organ_index.numel() < 3 or not (organ_index[:2] == -1).all()
                or organ_index.min() < -1 or organ_index.max() >= adjacency.shape[0]):
            raise ValueError("Invalid concept-to-organ index")
        self.arm = arm
        n_concepts = len(organ_index) - 2
        self.events = nn.Embedding(n_concepts + 2, width, padding_idx=0)
        self.fields = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(AttentionBlock(width, heads) for _ in range(blocks))
        self.readout = nn.LayerNorm(width)
        # Initialize these in reference order before drawing any organ parameters.
        self.occurrence = nn.Linear(width, n_concepts)
        self.numeric = nn.Linear(width, n_concepts)
        self.abnormal_proportion = nn.Linear(width, 4)
        self.landmark_projection = nn.Linear(1, width)
        self.organs = None if arm == "baseline" else OrganReadout(
            organ_index, adjacency, width, heads, graph=(arm == "graph"))

    def encode(self, ids, fields, allow, landmark_h):
        if landmark_h.shape != ids.shape[:1]:
            raise ValueError("Each window requires one ICU landmark in hours")
        x = self.events(ids) + self.fields(fields)
        phase = self.landmark_projection(landmark_h.float().reshape(-1, 1) / CAP_H)
        x = torch.cat((x[:, :1] + phase.unsqueeze(1), x[:, 1:]), dim=1)
        for block in self.blocks:
            x = block(x, allow)
        pooled = x[:, 0] if self.organs is None else self.organs(x, ids, allow)
        return self.readout(pooled)

    def forward(self, ids, fields, allow, landmark_h):
        z = self.encode(ids, fields, allow, landmark_h)
        return self.occurrence(z), self.numeric(z), self.abnormal_proportion(z)

    def load_encoder_state(self, state):
        """Strictly validate an encoder-only state for this arm, excluding task heads."""
        heads = ("occurrence.", "numeric.", "abnormal_proportion.")
        expected = {key for key in self.state_dict() if not key.startswith(heads)}
        if set(state) != expected:
            raise ValueError("Encoder tensors do not match this architecture and arm")
        self.load_state_dict(state, strict=False)
