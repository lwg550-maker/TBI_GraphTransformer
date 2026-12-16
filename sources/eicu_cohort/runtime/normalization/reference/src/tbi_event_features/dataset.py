"""Stream raw MIMIC extracts into deterministic, outcome-blind event partitions."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, TextIO

from .materialize import (
    MaterializedEvent,
    assert_outcome_blind_columns,
    build_observation_event,
    build_procedure_events,
    build_treatment_events,
)


class _DeterministicGzipCsv:
    def __init__(self, path: Path, fieldnames: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fieldnames = fieldnames
        self._binary = path.open("wb")
        self._gzip = gzip.GzipFile(filename="", mode="wb", fileobj=self._binary, mtime=0)
        self._text: TextIO = io.TextIOWrapper(self._gzip, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self._text, fieldnames=fieldnames, extrasaction="raise")
        self.writer.writeheader()
        self.rows = 0

    def write(self, row: dict[str, object]) -> None:
        self.writer.writerow(row)
        self.rows += 1

    def close(self) -> None:
        self._text.flush()
        self._text.close()
        self._binary.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_event(event: MaterializedEvent) -> tuple[dict[str, object], bytes]:
    row = asdict(event)
    for field in ("effective_time", "available_time", "visible_time"):
        row[field] = getattr(event, field).isoformat(sep=" ")
    row["hours_from_icu"] = f"{event.hours_from_icu:.9f}"
    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return row, hashlib.sha256(canonical.encode("utf-8")).digest()


def _copy_safe_csv(source: Path, destination: Path) -> tuple[int, list[str]]:
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        assert_outcome_blind_columns(fields)
        writer = _DeterministicGzipCsv(destination, fields)
        try:
            for row in reader:
                writer.write(row)
        finally:
            writer.close()
    return writer.rows, fields


def _iter_csv(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def materialize_dataset(raw_dir: Path | str, output_dir: Path | str) -> dict[str, object]:
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    required = [
        "cohort.csv",
        "risk_sets.csv",
        "observations.csv",
        "treatments.csv",
        "procedures.csv",
        "ventilation_states.csv",
    ]
    cohort_path = raw_dir / "cohort.csv"
    if not cohort_path.exists():
        raise FileNotFoundError("missing raw extracts: cohort.csv")
    with cohort_path.open("r", encoding="utf-8-sig", newline="") as handle:
        assert_outcome_blind_columns(list(csv.DictReader(handle).fieldnames or []))
    missing = [name for name in required if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing raw extracts: {', '.join(missing)}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cohort_rows, cohort_fields = _copy_safe_csv(
        raw_dir / "cohort.csv", output_dir / "cohort.csv.gz"
    )
    risk_rows, risk_fields = _copy_safe_csv(
        raw_dir / "risk_sets.csv", output_dir / "risk_sets.csv.gz"
    )
    ventilation_state_rows, ventilation_state_fields = _copy_safe_csv(
        raw_dir / "ventilation_states.csv", output_dir / "ventilation_states.csv.gz"
    )

    event_fields = MaterializedEvent.field_names()
    assert_outcome_blind_columns(event_fields)
    writers: dict[tuple[str, str], _DeterministicGzipCsv] = {}
    dedup: set[bytes] = set()
    raw_counts: Counter[str] = Counter()
    exclusion_counts: Counter[tuple[str, str]] = Counter()
    exclusion_stays: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    qc_counts: Counter[tuple[str, str, str, str]] = Counter()
    qc_stays: defaultdict[tuple[str, str, str, str], set[int]] = defaultdict(set)

    def accept(event: MaterializedEvent) -> None:
        row, fingerprint = _canonical_event(event)
        if fingerprint in dedup:
            exclusion_counts[(event.source_table, "exact_duplicate_after_normalization")] += 1
            exclusion_stays[(event.source_table, "exact_duplicate_after_normalization")].add(
                str(event.stay_id)
            )
            return
        dedup.add(fingerprint)
        key = (event.source_table, event.bucket)
        if key not in writers:
            path = (
                output_dir
                / "events"
                / f"source={event.source_table}"
                / f"bucket={event.bucket}"
                / "part-000.csv.gz"
            )
            writers[key] = _DeterministicGzipCsv(path, event_fields)
        writers[key].write(row)
        qc_key = (event.source_table, event.concept, event.event_kind, event.bucket)
        qc_counts[qc_key] += 1
        qc_stays[qc_key].add(event.stay_id)

    for row in _iter_csv(raw_dir / "observations.csv"):
        raw_counts["observations"] += 1
        event, reason = build_observation_event(row)
        if event is not None:
            accept(event)
        else:
            source = row.get("source_table", "observations")
            exclusion_counts[(source, reason or "unknown")] += 1
            exclusion_stays[(source, reason or "unknown")].add(row.get("stay_id", ""))

    for row in _iter_csv(raw_dir / "treatments.csv"):
        raw_counts["treatments"] += 1
        events, reason = build_treatment_events(row)
        if events:
            for event in events:
                accept(event)
        else:
            exclusion_counts[("inputevents", reason or "unknown")] += 1
            exclusion_stays[("inputevents", reason or "unknown")].add(row.get("stay_id", ""))

    for row in _iter_csv(raw_dir / "procedures.csv"):
        raw_counts["procedures"] += 1
        events, reason = build_procedure_events(row)
        if events:
            for event in events:
                accept(event)
        else:
            exclusion_counts[("procedureevents", reason or "unknown")] += 1
            exclusion_stays[("procedureevents", reason or "unknown")].add(
                row.get("stay_id", "")
            )

    for writer in writers.values():
        writer.close()

    qc_path = output_dir / "TOKEN_QC.csv"
    with qc_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_table", "concept", "event_kind", "bucket", "n_tokens", "n_stays"])
        for key in sorted(qc_counts):
            writer.writerow([*key, qc_counts[key], len(qc_stays[key])])

    exclusion_path = output_dir / "EXCLUSION_LOG.csv"
    with exclusion_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_table", "reason", "n_rows_or_tokens", "n_stays"])
        for key in sorted(exclusion_counts):
            writer.writerow([*key, exclusion_counts[key], len(exclusion_stays[key])])

    files: list[dict[str, object]] = []
    tracked = [
        output_dir / "cohort.csv.gz",
        output_dir / "risk_sets.csv.gz",
        output_dir / "ventilation_states.csv.gz",
        qc_path,
        exclusion_path,
    ]
    tracked.extend(sorted(writer.path for writer in writers.values()))
    rows_by_path = {
        output_dir / "cohort.csv.gz": cohort_rows,
        output_dir / "risk_sets.csv.gz": risk_rows,
        output_dir / "ventilation_states.csv.gz": ventilation_state_rows,
        **{writer.path: writer.rows for writer in writers.values()},
    }
    for path in tracked:
        rel = path.relative_to(output_dir).as_posix()
        files.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "rows": rows_by_path.get(path),
                "sha256": _sha256(path),
            }
        )

    input_files = [
        {
            "path": name,
            "bytes": (raw_dir / name).stat().st_size,
            "sha256": _sha256(raw_dir / name),
        }
        for name in required
    ]
    manifest: dict[str, object] = {
        "schema_version": "tbi-outcome-blind-events-v3",
        "format": "gzip-compressed CSV",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "outcome_blind_scan": "PASS",
        "forbidden_fields_checked": sorted(
            {"hospital_expire_flag", "deathtime", "dischtime", "outtime", "mortality", "death", "label", "target"}
        ),
        "cohort_rows": cohort_rows,
        "risk_set_rows": risk_rows,
        "ventilation_state_rows": ventilation_state_rows,
        "raw_rows": dict(raw_counts),
        "accepted_tokens": sum(writer.rows for writer in writers.values()),
        "duplicate_tokens_removed": sum(
            count
            for (source, reason), count in exclusion_counts.items()
            if reason == "exact_duplicate_after_normalization"
        ),
        "cohort_columns": cohort_fields,
        "risk_set_columns": risk_fields,
        "ventilation_state_columns": ventilation_state_fields,
        "event_columns": event_fields,
        "input_files": input_files,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    (output_dir / "DATASET_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
