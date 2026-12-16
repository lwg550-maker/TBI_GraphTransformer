"""Pointwise event encoder with the shared organ graph attention and readout."""
from pathlib import Path

import torch
from torch import nn

from data import CAP_H, EXTRACTION_H, HORIZON_H, LANDMARKS, LOOKBACK_H
from model import GraphTransformer, load_ontology
from reference_train import ENCODER_FORMAT, Encoder, NETWORK, digest


ARM = "organ_attention_gnn"
LANDMARK_INPUT = {
    "unit": "hours_since_icu_entry",
    "divisor": CAP_H,
    "transform": "linear_with_bias",
    "destination": "global_token_before_organ_attention",
    "applications_per_window": 1,
}
EVENT_ENCODER = {
    "type": "pointwise_residual_mlp",
    "activation": "silu",
    "hidden_width_multiplier": 3,
    "global_pool": "masked_event_mean_with_learned_summary_and_landmark",
}


class PointwiseBlock(nn.Module):
    def __init__(self, source_block):
        super().__init__()
        self.post = source_block.post
        self.ff = source_block.ff

    def forward(self, events):
        return events + self.ff(self.post(events))


class OrganAttentionGNN(GraphTransformer):
    def __init__(self, organ_index, adjacency, **network):
        # Construct the shared modules in the original seeded initialization order.
        # Keep only the feed-forward branch of each event block before training starts.
        super().__init__("graph", organ_index, adjacency, **network)
        self.arm = ARM
        self.blocks = nn.ModuleList(PointwiseBlock(block) for block in self.blocks)

    def encode(self, ids, fields, allow, landmark_h):
        if landmark_h.shape != ids.shape[:1]:
            raise ValueError("Each window requires one ICU landmark in hours")
        inputs = self.events(ids) + self.fields(fields)
        events = inputs[:, 1:]
        for block in self.blocks:
            events = block(events)
        visible = ids[:, 1:] >= 2
        if allow is not None:
            visible = visible & allow[:, 0, 0, 1:]
        events = events.masked_fill(~visible.unsqueeze(-1), 0)
        mean = events.sum(dim=1, dtype=torch.float32) / visible.sum(dim=1, keepdim=True).clamp_min(1)
        phase = self.landmark_projection(landmark_h.float().unsqueeze(1) / CAP_H)
        summary = inputs[:, 0] + mean.to(inputs.dtype) + phase
        x = torch.cat((summary.unsqueeze(1), events), dim=1)
        return self.readout(self.organs(x, ids, allow))


def load_encoder(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    contract = payload["contract"]
    if (payload.get("format") != ENCODER_FORMAT or contract.get("arm") != ARM
            or contract.get("event_encoder") != EVENT_ENCODER or contract.get("config") != NETWORK
            or contract.get("landmark_input") != LANDMARK_INPUT
            or contract.get("training_landmarks_h") != list(LANDMARKS)
            or contract.get("lookback_h") != LOOKBACK_H
            or contract.get("prediction_horizon_h") != HORIZON_H
            or contract.get("last_landmark_h") != CAP_H or contract.get("extraction_cap_h") != EXTRACTION_H):
        raise ValueError("Incompatible organ attention GNN encoder")
    vocabulary, index, edges = load_ontology()
    if (contract["vocabulary"] != vocabulary or contract["organ_index"] != index.tolist()
            or contract["adjacency"] != edges.tolist()
            or contract["ontology_sha256"] != digest(Path(__file__).parent / "assets/ontology.json")):
        raise ValueError("Encoder and organ ontology differ")
    with torch.random.fork_rng(devices=[]):
        network = OrganAttentionGNN(index, edges, **contract["config"])
    network.load_encoder_state(payload["state"])
    if not torch.equal(network.organs.organ_index, index) or not torch.equal(network.organs.prior[1:, 1:], edges):
        raise ValueError("Encoder and frozen organ graph buffers differ")
    return Encoder(network).to(device).eval(), contract
