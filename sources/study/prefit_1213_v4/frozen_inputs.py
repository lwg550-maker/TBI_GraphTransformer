"""Generate and use versioned frozen embeddings without changing the package."""
import io
from runpy import run_path
import sys

import numpy as np

from common import ROOT, json_bytes, local, output, publish_bytes, require
from check_tables import BASE
from conditional_inputs import checked_file, file_stamp, packet_map
from model_input import PreparedInput, input_stamp, model_parts


class FrozenScoringError(RuntimeError):
    """Runtime failure after validating the package and preparing the inputs."""


def encoding_context(database, hour, model, variant, baseline, event_file, manifest):
    model_id, _ = model_parts(model)
    require(model_id != "M0", "M0 does not have a frozen embedding")
    return {"database": database, "hour": hour, "model": model, "variant": variant,
            "source_sha256": manifest["source"]["sha256"], "event_file": event_file,
            "encoder_sha256": manifest["source_linked_sha256"][manifest["frozen"][model_id]],
            "baseline_sha256": baseline.stamp["matrix_sha256"], "windows_sha256": baseline.stamp["windows_sha256"]}


def embed_packets(kind, packets):
    """Use the validated bundle API in a process dedicated to one encoder."""
    sys.path.insert(0, str(ROOT/"gcs_1213"))
    from frozen import open_frozen
    import torch

    # The bundle also imports a module called encode. Give the shared
    # batching helper a private name so it cannot shadow that module.
    score = run_path(str(local("gcs_1213/encode.py")), run_name="_prefit_encoder_batch")["score"]

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    api, net, contract = open_frozen(kind)
    samples = []
    for w, packet in packets.items():
        record = api.prepare_window(packet, contract, require_id=True, thin_concepts=None)
        require(record[0] == w and record[1][2] == packet["landmark_h"] and
                len(record[1][0]) == len(packet["events"]), "Frozen event identity does not match the qualified packet")
        samples.append(record)
    by_size = sorted(samples, key=lambda row: (len(row[1][0]), row[0]))
    try:
        a = score(api, net, by_size, 16, 2048)
        b = score(api, net, by_size[::-1], 11, 1870)
    except RuntimeError as error:
        raise FrozenScoringError(type(error).__name__) from error
    require(a.keys() == b.keys() == packets.keys(), "Incomplete frozen vector output")
    worst = max(float(np.max(np.abs(a[w]-b[w]))) for w in packets)
    require(worst <= 1e-5, "Frozen batch replay exceeds 1e-5")
    return a, worst


def publish_embedding(context, windows, embeddings, max_abs_diff, relative):
    data = np.asarray(embeddings, dtype=np.float32)
    require(data.shape == (len(windows), 128) and np.isfinite(data).all() and
            0 <= max_abs_diff <= 1e-5, "Invalid frozen vector output or replay")
    body = io.BytesIO()
    np.savez_compressed(body, window_id=np.asarray(windows), embedding=data)
    vector = output(relative+".npz")
    publish_bytes(vector, body.getvalue())
    archive = vector.relative_to(ROOT).as_posix()
    receipt = {"status": "PASS", "context": context, "vector": file_stamp(archive),
               "embedding_dimensions": 128, "feature_columns": 135, "n": len(windows),
               "max_replay_abs_diff": max_abs_diff}
    publish_bytes(output(relative+".json"), json_bytes(receipt))
    return receipt


def generate_embeddings(context, baseline, relative):
    packets = packet_map(checked_file(context["event_file"]))
    require(packets.keys() == set(baseline.window_ids) and all(
            packet["landmark_h"] == context["hour"] for packet in packets.values()),
            "Frozen encoder input has a wrong population or landmark")
    kind, _ = model_parts(context["model"])
    vectors, worst = embed_packets(kind, packets)
    return publish_embedding(context, baseline.window_ids, [vectors[w] for w in baseline.window_ids], worst, relative)


def load_embedding(context, receipt, baseline, columns):
    """Enforce model, version, event hash and 128D vector provenance."""
    require(receipt["status"] == "PASS" and receipt["context"] == context and receipt["n"] == len(baseline.window_ids)
            and receipt["embedding_dimensions"] == 128 and receipt["feature_columns"] == 135
            and 0 <= receipt["max_replay_abs_diff"] <= 1e-5, "Wrong frozen vector receipt")
    checked_file(context["event_file"])
    kind, _ = model_parts(context["model"])
    require(tuple(columns) == (*BASE, *(f"{kind}_emb_{i:03d}" for i in range(1, 129))),
            "Frozen feature order differs")
    with np.load(checked_file(receipt["vector"]), allow_pickle=False) as archive:
        require(set(archive.files) == {"window_id", "embedding"}, "Unexpected embedding archive fields")
        np.testing.assert_array_equal(archive["window_id"], baseline.window_ids)
        vectors = archive["embedding"]
    require(vectors.shape == (len(baseline.window_ids), 128) and np.isfinite(vectors).all(),
            "Incomplete or nonfinite frozen vectors")
    summary = baseline.x[:, [baseline.columns.index(name) for name in BASE]]
    x = np.column_stack((summary, vectors))
    x.flags.writeable = False
    keep_raw = tuple(k for k in BASE if k in baseline.keep_raw)
    stamp = input_stamp(context["database"], context["hour"], context["model"], context["variant"],
                        baseline.window_ids, context["source_sha256"], context["event_file"]["sha256"],
                        context["baseline_sha256"], context["encoder_sha256"], receipt["vector"]["sha256"])
    return PreparedInput(baseline.window_ids, x, tuple(columns), keep_raw, baseline.index,
                         baseline.study_role, stamp).checked(context["database"], context["hour"], context["model"],
                                                           context["variant"])
