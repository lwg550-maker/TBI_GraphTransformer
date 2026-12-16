"""Train the eICU organ attention GNN paired with the two Transformer runs."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch

from estimate_scaling import DATA, DATA_SHA
from gnn import ARM, EVENT_ENCODER, LANDMARK_INPUT, OrganAttentionGNN, load_encoder
from periodic_view import PeriodicVitalData, digest
from model import GraphTransformer, load_ontology, pack_windows
import aux_train as aux
import train as core
from compare_three import compare_completed, event_reference, verify_protocol

HERE = Path(__file__).resolve().parent
PROTOCOL_SHA = "1d7c4ddab9905380a1cc919695faa6b730ce7849e9aeedafd8bdb4c3b1bdee1e"
MAX_EPOCHS = 10


class JointGNN(OrganAttentionGNN):
    def forward(self, ids, fields, allow, landmark_h):
        z = self.encode(ids, fields, allow, landmark_h)
        return self.occurrence(z), self.numeric(z), self.abnormal_proportion(z), self.mortality(z).squeeze(-1)


def read(path):
    return json.loads(path.read_bytes())


def parameter_digest(parameters):
    weights = sha256()
    for name, param in parameters:
        weights.update(name.encode("utf-8") + b"\0")
        weights.update(param.detach().cpu().numpy().tobytes())
    return weights.hexdigest()


def prepare():
    protocol_path = HERE / "mimic_protocol.json"
    scale_path = HERE / "scaling.json"
    if digest(protocol_path) != PROTOCOL_SHA:
        raise ValueError("The archived architecture and training protocol changed")
    protocol = read(protocol_path)
    for name, expected in protocol["source_sha256"].items():
        if digest(HERE / name) != expected:
            raise ValueError(f"Original model dependency changed: {name}")
    data = PeriodicVitalData(DATA)
    scaling = read(scale_path)
    if (data.manifest_digest != DATA_SHA or scaling["source_manifest_sha256"] != DATA_SHA
            or scaling["partition"] != "train" or scaling["reader_sha256"] != digest(HERE / "periodic_view.py")
            or scaling["builder_sha256"] != digest(HERE / "estimate_scaling.py")
            or len(scaling["train_shards"]) != 32 or any(not key.startswith("train/") for key in scaling["train_shards"])):
        raise ValueError("Unbound eICU-only scaling")
    for key, files in scaling["train_shards"].items():
        if files["base_sha256"] != data.base["files"][key] or files["flags_sha256"] != data.periodic_files[key]:
            raise ValueError(f"Prepared training shard differs: {key}")
    data.scaling = scaling["scale"]
    if not data.scaling or set(data.scaling) - set(data.vocabulary):
        raise ValueError("Invalid training statistics")
    lookup = {name: i for i, name in enumerate(data.vocabulary)}
    data.means, data.sds = data.original.normalization(lookup, data.scaling)
    vocabulary, index, edges = load_ontology()
    graph_contract = core.make_contract(data, "graph", index, edges)
    if (vocabulary != data.vocabulary or len(vocabulary) != 100 or edges.shape != (9,9) or int(edges.sum()) != 28
            or graph_contract != {**protocol["contract"], "data_sha256": DATA_SHA, "scaling": data.scaling}):
        raise ValueError("The input or graph architecture differs")
    device = core.configure(protocol["seed"])
    # The GNN keeps the graph's original random initialization order, retaining
    # only the pointwise branch of each event block before any training.
    model = JointGNN(index, edges, **graph_contract["config"])
    model.mortality = torch.nn.Linear(graph_contract["embedding_width"], 1)
    contract = {**graph_contract, "arm": ARM, "event_encoder": dict(EVENT_ENCODER),
                "landmark_input": dict(LANDMARK_INPUT)}
    binding = {k:protocol[k] for k in ("seed", "optimizer", "learning_rate", "weight_decay", "clip_norm", "batch")}
    binding.update(offset_epoch=0, arm=ARM, event_loss_weights=protocol["loss_weights"], mortality_weight=.10,
                   initialization="shared weights and all heads freshly initialized in paired graph RNG order; empty AdamW state",
                   initial_weights_sha256=parameter_digest(model.named_parameters()),
                   trainable_parameters=sum(p.numel() for p in model.parameters()),
                   selection="minimum fixed validation_event_loss; earliest on ties",
                   validation_seed=data.base["fixed_validation_seed"], checkpoint_interval=512,
                   scaling_sha256=digest(scale_path), data_sha256=DATA_SHA, protocol_sha256=PROTOCOL_SHA,
                   source_code_sha256={name:digest(HERE/name) for name in
                      ("train_scratch.py", "estimate_scaling.py", "periodic_view.py", "aux_train.py", "gnn.py",
                       "reference_train.py", "compare_runs.py", "compare_three.py")},
                   environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                    device=torch.cuda.get_device_name(device), bf16=torch.cuda.is_bf16_supported(),
                                    python=platform.python_version()))
    verify_protocol({**binding, "epochs": MAX_EPOCHS, "contract": contract})
    return model.to(device), data, device, contract, binding


def optimizer_for(model, binding):
    return torch.optim.AdamW(model.parameters(), lr=binding["learning_rate"], weight_decay=binding["weight_decay"])


def update(model, opt, rows, device, binding):
    opt.zero_grad(set_to_none=True)
    terms, _, _ = aux.batch_terms(model, rows, device)
    loss = aux.objective(terms, binding["mortality_weight"])
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite joint loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), binding["clip_norm"], error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def held_metrics(model, data, device, binding):
    result = aux.validate(model, data, device, binding["validation_seed"], binding["batch"], binding["mortality_weight"])
    assert (result["validation_windows"], result["validation_mortality_labels"], result["validation_mortality_positive"]) == (18024, 17878, 1538)
    return result


def check_initialization(model, contract, binding):
    index = torch.tensor(contract["organ_index"], dtype=torch.long)
    edges = torch.tensor(contract["adjacency"], dtype=torch.bool)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(binding["seed"])
        graph = GraphTransformer("graph", index, edges, **contract["config"])
        graph.mortality = torch.nn.Linear(contract["embedding_width"], 1)
    graph_state, gnn_state = graph.state_dict(), model.state_dict()
    removed = {f"blocks.{i}.{name}" for i in range(contract["config"]["blocks"])
               for name in ("norm.weight", "norm.bias", "qkv.weight", "mix.weight")}
    assert set(graph_state) - set(gnn_state) == removed and set(gnn_state) <= set(graph_state)
    assert all(torch.equal(value.cpu(), graph_state[name]) for name, value in gnn_state.items())
    event_weights = parameter_digest((name, value) for name, value in graph.named_parameters()
                                     if not name.startswith("organs."))
    assert event_weights == event_reference("run.json")["initial_weights_sha256"]
    return len(removed)


def preflight(path):
    model, data, device, contract, binding = prepare()
    removed = check_initialization(model, contract, binding)
    opt = optimizer_for(model, binding)
    assert not opt.state
    model.train()
    stream = data.iter_batches("train", 0, binding["seed"], **binding["batch"])
    first, second = next(stream), next(stream)
    stream.close()
    initial_loss = update(model, opt, first, device, binding)
    prior_grad = model.organs.prior_strength.grad
    assert prior_grad is not None and torch.count_nonzero(prior_grad).item() > 0
    trial = io.BytesIO()
    torch.save(dict(state=model.state_dict(), optimizer=opt.state_dict(), rng=aux.get_rng(device), epoch=0, skip=1, steps=1), trial)
    expected_loss = update(model, opt, second, device, binding)
    expected = core.cpu_state(model.state_dict())
    trial.seek(0)
    ck = torch.load(trial, weights_only=True, map_location="cpu")
    model.load_state_dict(ck["state"], strict=True)
    opt.load_state_dict(ck["optimizer"])
    aux.set_rng(ck["rng"], device)
    stream = data.iter_batches("train", ck["epoch"], binding["seed"], **binding["batch"])
    for _ in range(ck["skip"]):
        next(stream)
    resumed_loss = update(model, opt, next(stream), device, binding)
    stream.close()
    assert expected_loss == resumed_loss and all(torch.equal(expected[k], t.cpu()) for k,t in model.state_dict().items())
    held = next(data.iter_batches("validation", 0, binding["validation_seed"], **binding["batch"]))
    model.eval()
    keys = (*core.HEADS, "mortality.")
    exported = io.BytesIO()
    torch.save(dict(format=core.ENCODER_FORMAT, contract=contract,
                    state={k: v for k, v in expected.items() if not k.startswith(keys)}), exported)
    exported.seek(0)
    encoder, restored_contract = load_encoder(exported, device)
    assert restored_contract == contract
    with torch.inference_mode():
        inputs = pack_windows([(r[0], r[1], r[6]) for r in held], device)
        vectors = model.encode(*inputs)
        torch.testing.assert_close(encoder(*inputs), vectors, rtol=0, atol=0)
    assert vectors.shape == (len(held),128) and torch.isfinite(vectors).all()
    result = dict(status="passed", binding=binding, first_loss=initial_loss, gpu_resume_bitwise_equal=True,
                  initial_weights_match_paired_references=True, removed_event_attention_tensors=removed,
                  clinical_attention_bias_received_gradients=True, independent_export_exact=True,
                  shape=list(vectors.shape), optimizer_states=len(opt.state), formal_parameter_updates=0)
    core.save_json(path, result)
    print(json.dumps({k:v for k,v in result.items() if k!="binding"}), flush=True)


def check_cursor(ck, contract, binding):
    history = ck["history"]
    if (ck["binding"] != binding or ck["contract"] != contract or ck["epoch"] != len(history)
            or [r["epoch"] for r in history] != list(range(1, ck["epoch"]+1)) or ck["skip"] < 0
            or ck["steps"] != (history[-1]["steps"] if history else 0) + ck["skip"]):
        raise ValueError("Inconsistent resume cursor")


def verify_completed(run, state, device, data, contract, binding, end):
    latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    check_cursor(latest, contract, binding)
    assert latest["epoch"] == end and latest["skip"] == 0 and latest["history"] == read(run / "history.json")
    model, optimizer = state
    model.load_state_dict(latest["state"], strict=True)
    optimizer.load_state_dict(latest["optimizer"])
    aux.set_rng(latest["rng"], device)
    recovered = aux.get_rng(device)
    assert all(recovered[k] == latest["rng"][k] for k in ("python","numpy"))
    assert all(torch.equal(recovered[k],latest["rng"][k]) for k in ("torch_cpu","torch_device"))
    assert len(optimizer.state) == sum(len(group["params"]) for group in optimizer.param_groups)
    best = min(latest["history"], key=lambda r:(r["validation_event_loss"],r["epoch"]))
    assert best["epoch"] == latest["best"]["epoch"]
    model.load_state_dict(latest["best"]["state"], strict=True)
    replay = held_metrics(model,data,device,binding)
    assert all(best[k] == v for k,v in replay.items())
    encoder, exported = load_encoder(run / "encoder.pt", device)
    manifest = torch.load(run / "encoder.pt", map_location="cpu", weights_only=True)
    assert exported == contract and manifest["selected_epoch"] == best["epoch"]
    held = next(data.iter_batches("validation", 0,binding["validation_seed"],**binding["batch"]))
    model.eval()
    with torch.inference_mode():
        args = pack_windows([(r[0],r[1],r[6]) for r in held],device)
        vectors = encoder.encode(*args)
        assert vectors.shape == (len(held),128) and torch.isfinite(vectors).all()
        torch.testing.assert_close(vectors, model.encode(*args), rtol=0, atol=0)
    result = dict(status="passed", selected=best, final=latest["history"][-1], next_epoch=end+1,
                  fixed_validation_exact=True, shape=list(vectors.shape), optimizer_states=len(optimizer.state),
                  encoder_sha256=digest(run/"encoder.pt"), latest_checkpoint_sha256=digest(run/"latest.pt"),
                  scaling_sha256=binding["scaling_sha256"])
    core.save_json(run/"verification.json",result)
    print(json.dumps(result),flush=True)


def fit(run, epochs, resume):
    model,data,device,contract,binding = prepare()
    receipt = read(HERE/"gpu_preflight.json")
    if receipt["status"]!="passed" or receipt["binding"]!=binding:
        raise ValueError("The active protocol differs from the GPU preflight")
    opt = optimizer_for(model,binding)
    latest, status = run/"latest.pt", run/"status.json"
    scheduled = {**binding, "epochs":epochs, "contract":contract}
    history, best = [], None
    start = skip = steps = 0

    def save_cursor(epoch, consumed):
        state = dict(binding=binding, contract=contract, planned_epochs=epochs,
                     epoch=epoch, skip=consumed, steps=steps, history=history, best=best,
                     state=model.state_dict(), optimizer=opt.state_dict(), rng=aux.get_rng(device))
        core.atomic(latest, lambda f: torch.save(state,f))

    if resume:
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        check_cursor(ck,contract,binding)
        if epochs < ck["planned_epochs"]:
            raise ValueError("Recovery must preserve or extend the planned budget")
        model.load_state_dict(ck["state"],strict=True)
        opt.load_state_dict(ck["optimizer"])
        aux.set_rng(ck["rng"],device)
        start,skip,steps = (ck[k] for k in ("epoch","skip","steps"))
        history,best = ck["history"],ck["best"]
        del ck
        aux.publish(run,history,best,contract,binding)
    else:
        save_cursor(0,0)
    core.save_json(run/"run.json",scheduled)

    for index in range(start, epochs):
        core.save_json(status,dict(stage="training",epoch=index+1,target_epoch=epochs,pid=os.getpid()))
        model.train()
        batches = 0
        for batches, rows in enumerate(data.iter_batches("train",index,binding["seed"],**binding["batch"]),1):
            if batches <= skip:
                continue
            loss = update(model,opt,rows,device,binding)
            steps += 1
            if steps % binding["checkpoint_interval"] == 0:
                save_cursor(index,batches)
                print(json.dumps(dict(epoch=index+1,step=steps,batch=batches,loss=loss)),flush=True)
        if not batches or batches < skip:
            raise ValueError("Invalid training batch cursor")
        skip = 0
        record = dict(epoch=index+1, additional_epoch=index+1, steps=steps, **held_metrics(model,data,device,binding))
        history.append(record)
        improved = best is None or record["validation_event_loss"] < best["loss"]
        if improved:
            best = dict(epoch=index+1,additional_epoch=index+1,loss=record["validation_event_loss"],state=core.cpu_state(model.state_dict()))
        save_cursor(index+1,0)
        aux.publish(run,history,best if improved else None,contract,binding)
        print(json.dumps(record,allow_nan=False),flush=True)
    core.save_json(status,dict(stage="verifying",completed_epoch=epochs,pid=os.getpid()))
    verify_completed(run,(model,opt),device,data,contract,binding,epochs)
    if epochs == MAX_EPOCHS:
        core.save_json(run/"comparison.json", compare_completed(run))
    core.save_json(status,dict(stage="completed",completed_epoch=epochs,next_epoch=epochs+1,steps=steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--preflight", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    if args.preflight:
        preflight(args.preflight)
        return
    if (not args.resume and args.epochs != MAX_EPOCHS) or (args.resume and not (args.run/"latest.pt").is_file()):
        parser.error("Start a new 10-epoch run or resume an existing checkpoint")
    args.run.mkdir(parents=True,exist_ok=args.resume)
    with core.exclusive_run(args.run):
        try:
            fit(args.run,args.epochs,args.resume)
        except Exception as exc:
            core.save_json(args.run/"status.json",dict(stage="failed",error=str(exc)))
            raise


if __name__ == "__main__":
    main()
