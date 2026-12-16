"""Create auditable early ICU training and fixed validation windows from frozen inputs."""
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from dataset import (CAP_H, CLOCKS, DEFAULT_PREPARED, EXTRACTION_H, HORIZON_H, LANDMARKS,
                     LANDMARK_DIVISOR, LOOKBACK_H, PARTS, SECONDS, SEED, SPLITS, digest,
                     eligible_hours, shard_rng, verify)
from targets import load_targets


HERE = Path(__file__).resolve().parent
PROJECT = (Path(__file__).resolve().parents[2] / 'inputs')
INPUT_MANIFEST = "e48e18a2a961e3233813d0e6aa7d8ed3257405409c72d35470344264831b6b0c"
MEMBERSHIP_MANIFEST = "e14966f00b9aed41fbf85a9f5c44adc7f23f936cf2ef23b19d9a6a9bb6da402b"
OUTCOME_MANIFEST = "916ee663aafa378d152b0e776ffc9d8ea5c7faf670b0a39806b3be0242c8f931"


def reviewed_json(path, expected):
    verify(path, expected)
    return json.loads(path.read_bytes())


def frozen_inputs(project):
    prepared = project / "private/rolling_prepared"
    membership = project / "private/rolling_membership"
    mortality = project / "organ_attention_gnn/private/hospital_mortality"
    source = reviewed_json(prepared / "manifest.json", INPUT_MANIFEST)
    members = reviewed_json(membership / "manifest.json", MEMBERSHIP_MANIFEST)
    outcomes = reviewed_json(mortality / "manifest.json", OUTCOME_MANIFEST)
    if (source["source_membership_sha256"] != MEMBERSHIP_MANIFEST
            or source["source_membership_files"] != members["files"]
            or outcomes["status"] != "verified"
            or outcomes["frozen_prepared_manifest_sha256"] != INPUT_MANIFEST
            or outcomes["frozen_membership_manifest_sha256"] != MEMBERSHIP_MANIFEST):
        raise ValueError("Source windows, membership and outcomes have different bindings")
    for name, expected in members["files"].items():
        verify(membership / name, expected)
    outcome_file = mortality / outcomes["table"]
    outcome_hash = outcomes["files_sha256"][outcomes["table"]]
    verify(outcome_file, outcome_hash)
    return prepared, source, members, outcome_file, outcome_hash


class Moments:
    def __init__(self, names):
        self.names = names
        self.stats = np.zeros((len(names), 3), np.float64)

    def add_column(self, idx, values):
        values = values[np.isfinite(values)].astype(np.float64, copy=False)
        if not len(values):
            return
        n0, m0, ss0 = self.stats[idx]
        n = n0 + len(values)
        m1 = values.mean()
        shift = m1 - m0
        self.stats[idx] = (n, m0 + shift * len(values) / n,
                           ss0 + np.square(values - m1).sum() + shift * shift * (n0 * len(values)) / n)

    def result(self):
        return {name: [int(n), float(mean), max(float(np.sqrt(ss / n)), 1e-6)]
                for name, (n, mean, ss) in zip(self.names, self.stats, strict=True) if n}


class Labels:
    """Finite numbers encode present targets. NaN independently masks a target."""

    def __init__(self, specs, vocabulary):
        self.specs = specs
        self.index = {name: i for i, name in enumerate(vocabulary)}
        self.size = len(vocabulary)
        self.binary = [i for i, s in enumerate(specs) if s.family in ("occurrence", "mortality")]
        self.death = [i for i, s in enumerate(specs) if s.family == "mortality"]
        if len(self.death) != 1:
            raise ValueError("Expected one hospital-mortality target")
        self.death = self.death[0]
        self.occurrence = [(i, tuple(self.index[c] for c in s.concepts)) for i, s in enumerate(specs)
                           if s.family == "occurrence"]
        self.numeric, self.therapy = {}, []
        self.treatment = np.zeros(self.size, dtype=bool)
        for i, s in enumerate(specs):
            if s.family == "treatment":
                code = self.index[s.concepts[0]]
                self.therapy.append((i, code, s))
                self.treatment[code] = True
            elif s.family in ("physiology", "ratio"):
                code = self.index[s.concepts[0]]
                self.numeric.setdefault(code, []).append((i, s))

    def sample(self, t, a, c, v, end, hour, death):
        clock = hour * SECONDS
        horizon = clock + HORIZON_H * SECONDS
        upper = min(horizon, end)
        full = end >= horizon
        first, last = t.searchsorted((clock, upper), side="right")
        eligible = (a[first:last] <= upper) & (t[first:last] < end)
        selected = np.flatnonzero(eligible) + first
        out = np.full(len(self.specs), np.nan, dtype=np.float32)
        out[self.death] = death
        present = np.bincount(c[selected], minlength=self.size).astype(bool, copy=False)
        for i, codes in self.occurrence:
            if any(present[code] for code in codes):
                out[i] = 1.0
            elif full:
                out[i] = 0.0
        finite = selected[np.isfinite(v[selected])]
        for i, code, spec in self.therapy:
            if spec.requires_full_window and not full:
                continue
            readings = finite[(c[finite] == code) & (v[finite] > 0)]
            if len(readings) < spec.min_count:
                continue
            if spec.aggregate == "max":
                out[i] = v[readings].max()
            elif spec.aggregate == "sum":
                # Concurrent distinct treatment records can share the same code
                # and occurrence time, especially after a product group mapping.
                distinct = np.unique(np.rec.fromarrays((t[readings], a[readings], v[readings]), names="t,a,v"))
                out[i] = distinct["v"].sum(dtype=np.float64)
            else:
                raise ValueError(f"Unknown therapy aggregate {spec.aggregate}")
        numeric = finite[~self.treatment[c[finite]]]
        if not len(numeric):
            return out
        order = numeric[np.lexsort((a[numeric], t[numeric], c[numeric]))]
        codes, times, clocks, values = c[order], t[order], a[order], v[order]
        # Reject conflicting measurements at the same two clocks, then use the
        # latest admissible recorded value once per concept and occurrence time.
        changes = (codes[1:] != codes[:-1]) | (times[1:] != times[:-1]) | (clocks[1:] != clocks[:-1])
        groups = np.r_[0, np.flatnonzero(changes) + 1]
        good = np.minimum.reduceat(values, groups) == np.maximum.reduceat(values, groups)
        canonical = groups[good]
        codes, times, values = codes[canonical], times[canonical], values[canonical]
        if not len(codes):
            return out
        prefer = np.r_[(codes[:-1] != codes[1:]) | (times[:-1] != times[1:]), True]
        codes, times, values = codes[prefer], times[prefer], values[prefer]
        starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
        for left, right in zip(starts, np.r_[starts[1:], len(codes)], strict=True):
            specs = self.numeric.get(int(codes[left]))
            if specs is None:
                continue
            measurements = values[left:right]
            for index, spec in specs:
                if (spec.requires_full_window and not full) or len(measurements) < spec.min_count:
                    continue
                if spec.aggregate == "min":
                    out[index] = measurements.min()
                elif spec.aggregate == "max":
                    out[index] = measurements.max()
                elif spec.aggregate == "last":
                    tail = spec.tail_hours
                    if tail is None or times[right - 1] >= upper - tail * SECONDS:
                        out[index] = measurements[-1]
                elif spec.aggregate == "fraction":
                    abnormal = np.zeros(len(measurements), dtype=bool)
                    if spec.lower is not None:
                        abnormal |= measurements <= spec.lower
                    if spec.upper is not None:
                        abnormal |= measurements >= spec.upper
                    out[index] = abnormal.mean()
                else:
                    raise ValueError(f"Unknown aggregate {spec.aggregate}")
        return out


class Counts:
    def __init__(self, specs, death):
        self.total = self.retained = self.short = self.death_only = self.short_death_only = 0
        self.width = len(specs)
        self.death = death
        self.valid = np.zeros(self.width, dtype=np.int64)
        self.valid_short = self.valid.copy()
        self.positive = self.valid.copy()

    def update(self, labels, short):
        valid = np.isfinite(labels)
        death_only = valid[:, self.death] & (valid.sum(axis=1) == 1)
        self.total += len(labels)
        self.retained += int(valid.any(axis=1).sum())
        self.short += int(short.sum())
        self.death_only += int(death_only.sum())
        self.short_death_only += int((death_only & short).sum())
        self.valid += valid.sum(axis=0)
        self.valid_short += valid[short].sum(axis=0)
        self.positive += (valid & (labels == 1.0)).sum(axis=0)

    def brief(self):
        return {k: getattr(self, k) for k in ("total", "retained", "short", "death_only", "short_death_only")}


def make_shard(source, output, split, part, mortality, labels, counts, input_mom, target_mom):
    with np.load(source, allow_pickle=False) as old:
        stays, observed, offsets = (old[k] for k in ("stay_key", "observed_s", "offsets"))
        fields = tuple(old[k] for k in ("occurred", "recorded", "concept", "value"))
    rng = shard_rng(SEED, 0, part)
    events = ([], [], [], [])
    new_offsets, window_offsets, hours, outcome, lengths = [0], [0], [], [], []
    short, held, sampled = [], [], []
    visible_concepts, visible_values = [], []
    for i, key in enumerate(stays):
        if str(key) not in mortality:
            raise ValueError("An input stay is missing its matched split mortality row")
        hospital_death, mortality_hours = mortality.pop(str(key))
        end = observed[i]
        eligible = eligible_hours(end)
        if not eligible:
            raise ValueError("Frozen stay lacks the original 6h eligibility")
        pick = int(rng.choice(len(eligible)))
        old_slice = slice(offsets[i], offsets[i + 1])
        t, a, c, v = (x[old_slice] for x in fields)
        cap = (t >= 0) & (t <= EXTRACTION_H * SECONDS) & (a <= EXTRACTION_H * SECONDS)
        t, a, c, v = (x[cap] for x in (t, a, c, v))
        for chunks, values in zip(events, (t, a, c, v), strict=True):
            chunks.append(values)
        new_offsets.append(new_offsets[-1] + len(t))
        if split == "train":
            # At least one eligible landmark can see the event. Earliest is
            # sufficient because the lookback grows only more restrictive.
            first = CLOCKS.searchsorted(np.maximum(t, a), side="left")
            at = CLOCKS[np.minimum(first, len(CLOCKS) - 1)]
            visible = (first < len(CLOCKS)) & (at < end) & (at - t <= LOOKBACK_H * SECONDS)
            visible_concepts.append(c[visible])
            visible_values.append(v[visible])
            chosen_hours = eligible
            sampled.append(window_offsets[-1] + pick)
        else:
            chosen_hours = (eligible[pick],)
            held.append((window_offsets[-1], len(eligible)))
        for hour in chosen_hours:
            death = float(hospital_death) if hour in mortality_hours else np.nan
            row = labels.sample(t, a, c, v, end, hour, death)
            hours.append(hour)
            outcome.append(row)
            short.append(end < (hour + HORIZON_H) * SECONDS)
            lengths.append(int(np.sum((t <= hour * SECONDS) & (a <= hour * SECONDS))))
        window_offsets.append(window_offsets[-1] + len(chosen_hours))
    rows = np.asarray(outcome, dtype=np.float32)
    short = np.asarray(short, dtype=bool)
    counts[split].update(rows, short)
    if split == "train":
        counts["train_epoch0"].update(rows[sampled], short[sampled])
        codes = np.concatenate(visible_concepts)
        visible = np.concatenate(visible_values)
        for i in np.unique(codes):
            input_mom.add_column(int(i), visible[codes == i])
        for i, spec in enumerate(labels.specs):
            if spec.family in ("physiology", "treatment"):
                target_mom.add_column(i, rows[:, i])
    t, a, c, v = (np.concatenate(x) for x in events)
    np.savez(output, stay_key=stays, observed_s=observed, offsets=np.asarray(new_offsets),
             occurred=t, recorded=a, concept=c, value=v, window_offsets=np.asarray(window_offsets),
             hours=np.asarray(hours, dtype=np.uint8), labels=rows, held_index=np.asarray(held, dtype=np.int64))
    return len(stays), max(lengths, default=0)


def write_reports(reports, manifest, counts, specs, binary):
    reports.mkdir(parents=True, exist_ok=True)
    fields = ("key", "family", "concepts", "aggregate", "unit", "lower", "upper", "min_count",
              "requires_full_window", "tail_hours")
    groups = ("train", "train_epoch0", "validation")
    extras = [f"{split}_{suffix}" for split in groups
              for suffix in ("windows", "valid", "missing", "coverage_pct", "valid_short", "positive")]
    with (reports / "coverage.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *extras])
        writer.writeheader()
        for index, spec in enumerate(specs):
            detail = {key: getattr(spec, key) for key in fields}
            detail["concepts"] = " + ".join(spec.concepts)
            for split in groups:
                summary = counts[split]
                valid = int(summary.valid[index])
                detail.update({f"{split}_windows": summary.total, f"{split}_valid": valid,
                               f"{split}_missing": summary.total - valid,
                               f"{split}_coverage_pct": round(100 * valid / summary.total, 4),
                               f"{split}_valid_short": int(summary.valid_short[index]),
                               f"{split}_positive": int(summary.positive[index]) if index in binary else ""})
            writer.writerow(detail)
    (reports / "preparation.json").write_text(json.dumps(
        {k: v for k, v in manifest.items() if k not in ("vocabulary", "files", "input_scaling",
                                                       "target_scaling", "targets")},
        ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(project, output, reports, definition):
    if output.exists():
        raise FileExistsError("Choose a new prepared directory")
    source, source_meta, membership, outcome_file, outcome_hash = frozen_inputs(project)
    vocabulary = source_meta["vocabulary"]
    specs = load_targets(definition, vocabulary)
    labeller = Labels(specs, vocabulary)
    input_mom = Moments(vocabulary)
    target_mom = Moments([s.key for s in specs])
    counts = {s: Counts(specs, labeller.death) for s in (*SPLITS, "train_epoch0")}
    files, source_hashes, maxima = {}, {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="prepare-early-") as temp:
        stage = Path(temp) / "prepared"
        for split in SPLITS:
            (stage / split).mkdir(parents=True)
            table = pq.read_table(outcome_file, filters=[("split", "=", split)],
                                  columns=["stay_key", "hospital_death", "mortality_landmarks_h"])
            outcomes = {row["stay_key"]: (row["hospital_death"], frozenset(row["mortality_landmarks_h"]))
                        for row in table.to_pylist()}
            if len(outcomes) != table.num_rows:
                raise ValueError("Duplicate mortality rows in the frozen split")
            stays = max_length = 0
            for part in range(PARTS):
                relative = f"{split}/{part:02}.npz"
                expected = source_meta["files"][relative]
                verify(source / relative, expected)
                number, longest = make_shard(source / relative, stage / relative, split, part, outcomes,
                                             labeller, counts, input_mom, target_mom)
                stays += number
                max_length = max(max_length, longest)
                source_hashes[relative] = expected
                files[relative] = digest(stage / relative)
            old = membership["counts"][split]
            if stays != old["stays"] or outcomes:
                raise ValueError("Prepared stay population differs from the frozen split")
            if split == "train" and counts["train"].total != sum(old["landmarks"][str(h)] for h in LANDMARKS):
                raise ValueError("Eligible early training windows differ from the original aggregate counts")
            maxima[split] = max_length
            print(f"{split}: {stays} stays, {counts[split].total} windows, max {max_length} input events", flush=True)
        manifest = {"format": "early_icu_mortality_windows", "landmarks": list(LANDMARKS), "cap_h": CAP_H,
                    "lookback_h": LOOKBACK_H, "horizon_h": HORIZON_H, "extraction_h": EXTRACTION_H,
                    "landmark_divisor": LANDMARK_DIVISOR, "fixed_validation_seed": SEED,
                    "vocabulary": vocabulary, "input_scaling": input_mom.result(),
                    "target_scaling": target_mom.result(), "targets": [asdict(s) for s in specs], "files": files,
                    "input_manifest_sha256": INPUT_MANIFEST, "membership_manifest_sha256": MEMBERSHIP_MANIFEST,
                    "mortality_manifest_sha256": OUTCOME_MANIFEST, "mortality_table_sha256": outcome_hash,
                    "target_definition_sha256": digest(definition), "verified_source_shards": source_hashes,
                    "counts": {s: counts[s].brief() for s in counts}, "max_input_events": maxima,
                    "code_sha256": {name: digest(HERE / name) for name in ("prepare_data.py", "dataset.py", "targets.py")}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                             encoding="utf-8")
        stage.rename(output)
    write_reports(reports, manifest, counts, specs, labeller.binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--reports", type=Path, default=HERE / "reports")
    parser.add_argument("--targets", type=Path, default=HERE / "targets.json")
    args = parser.parse_args()
    prepare(args.project, args.out, args.reports, args.targets)
