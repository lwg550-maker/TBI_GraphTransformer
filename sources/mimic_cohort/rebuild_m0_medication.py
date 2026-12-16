"""Re-anchor MIMIC treatment overlap to the early motor score used by M0."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from extract import (DB_HELPER, identity, load_mimic_landmarks, make_connector, medications,
                     verified_snapshot)
from rebuild_m0 import HERE, sha256, verify_hashes, write_json
from summary import SECOND
from treatment import assess


def main():
    source = HERE / "run_01" / "mimic"
    base = HERE / "m0_122_run_02"
    target = base / "mimic_medication"
    reference = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    matrix = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    paths = ("private/cohort.csv", "private/encoder_windows.jsonl", "private/medication_sensitivity.csv")
    verify_hashes(source, {name: reference["sha256"][name] for name in paths})
    feature_path = "mimic/private/m0.csv"
    verify_hashes(base, {feature_path: matrix["output_sha256"][feature_path]})
    patients, hashes = load_mimic_landmarks()
    if {str(h): digest for h, digest in hashes.items()} != reference["reference_csv_sha256"]:
        raise ValueError("MIMIC reference admissions no longer match the verified extraction")
    persons = {identity("mimic", p["patient_id"]): p["patient_id"] for p in patients}

    with make_connector(DB_HELPER)("mimic") as connection:
        verified_snapshot(connection)
        evidence, _, _ = medications(connection, patients)

    fields = ("window_id", "gcs_motor_assessment_s", "sedation_at_assessment",
              "paralytic_last_12h", "paralytic_at_assessment")
    counts = Counter()
    with TemporaryDirectory(prefix=".medication-", dir=base) as temporary:
        stage = Path(temporary) / "payload"
        private = stage / "private"
        private.mkdir(parents=True)
        with ((source / paths[0]).open(encoding="utf-8", newline="") as cohort,
              (source / paths[1]).open(encoding="utf-8") as windows,
              (source / paths[2]).open(encoding="utf-8", newline="") as old,
              (base / feature_path).open(encoding="utf-8", newline="") as features,
              (private / "medication_sensitivity.csv").open("w", encoding="utf-8", newline="") as out):
            writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for patient, line, previous, m0 in zip(csv.DictReader(cohort), windows, csv.DictReader(old),
                                                   csv.DictReader(features), strict=True):
                packet = json.loads(line)
                hour = int(patient["landmark_h"])
                key = patient["window_id"]
                if not key == packet["window_id"] == previous["window_id"] == m0["window_id"]:
                    raise ValueError("MIMIC sensitivity inputs are misaligned")
                motor = min((e["occurred_s"] for e in packet["events"]
                             if e["concept"] == "obs:gcs_motor:score" and e["occurred_s"] <= 6 * SECOND),
                            default=None)
                hours_ago = m0["gcs_motor_first_0_6h_hours_ago"]
                if (motor is None) != (hours_ago == "") or (motor is not None and not math.isclose(
                        (hour * SECOND - motor) / SECOND, float(hours_ago), abs_tol=1e-10)):
                    raise ValueError("Sensitivity assessment clock differs from M0")
                records = evidence.get(persons[patient["patient_key"]], ())
                sedation, paralytic = None, None
                if motor is not None:
                    sedation = assess(records, "sedative", motor, motor, available_by=hour * SECOND)[0]
                    paralytic = assess(records, "paralytic", motor, motor, available_by=hour * SECOND)[0]
                writer.writerow(dict(window_id=key, gcs_motor_assessment_s=motor,
                                     sedation_at_assessment=sedation, paralytic_at_assessment=paralytic,
                                     paralytic_last_12h=previous["paralytic_last_12h"]))
                counts[hour, "windows"] += 1
                counts[hour, "early_assessment"] += int(motor is not None)
                counts[hour, "sedation_overlap"] += int(sedation == 1)
                counts[hour, "paralytic_overlap"] += int(paralytic == 1)
                counts[hour, "recent_paralytic_observed"] += int(previous["paralytic_last_12h"] == "1")
        totals = {hour: {field: n for (h, field), n in counts.items() if h == hour} for hour in (12, 24)}
        for hour, group in totals.items():
            checked = [g for g in matrix["databases"]["mimic"]["groups"] if g["landmark_h"] == hour]
            if (group["windows"] != sum(g["n"] for g in checked)
                    or group["early_assessment"] != sum(g["early_gcs_motor_available"] for g in checked)):
                raise ValueError("Sensitivity coverage differs from the verified M0 cohort")
        write_json(stage / "manifest.json", dict(anchor="first assessable motor GCS at 0-6 h, available by landmark",
                                                recent_paralytic_source_sha256=reference["sha256"][paths[2]],
                                                m0_matrix_sha256=matrix["output_sha256"][feature_path],
                                                matrix_sha256=sha256(private / "medication_sensitivity.csv"),
                                                groups=totals))
        stage.rename(target)
    print(json.dumps(totals, ensure_ascii=False))


if __name__ == "__main__":
    main()
