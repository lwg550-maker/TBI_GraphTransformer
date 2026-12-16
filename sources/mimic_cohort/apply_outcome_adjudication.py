"""Recreate MIMIC hospital outcome labels from the two adjudicated rosters."""

import argparse
import csv
import hashlib
import io
from pathlib import Path


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "private/reference/Statics/MIMIC_Physical_ICU_start"
DEFAULT_RUN = HERE / "physical_icu_landmarks_run_01"


def labels():
    result = {}
    for hour in (12, 24):
        filename = f"mimiciv31_tbi_landmark_{hour}h_continuous_care_physical_icu_start.csv"
        with (REFERENCE / f"{hour}h" / filename).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                patient = hashlib.sha256(f"GNNT24h:mimic:{int(row['subject_id'])}".encode()).hexdigest()[:24]
                key = f"mimic:{patient}:{hour}h"
                outcome = row["hospital_death"]
                if key in result or outcome not in {"0", "1", ""}:
                    raise ValueError("Invalid adjudicated roster")
                if not outcome and (row["hospital_expire_flag"], row["discharge_died_flag"]) != ("0", "1"):
                    raise ValueError("Unknown label lacks the documented discharge-code conflict")
                result[key] = outcome
    return result


def adjudicated_rows(run):
    reference = labels()
    private = run / "mimic/private"
    with ((private / "cohort.csv").open(encoding="utf-8", newline="") as cohort,
          (private / "outcomes.csv").open(encoding="utf-8", newline="") as original):
        for person, old in zip(csv.DictReader(cohort), csv.DictReader(original), strict=True):
            key = person["window_id"]
            if key != old["window_id"]:
                raise ValueError("Cohort and original outcomes are misaligned")
            updated = reference.pop(key)
            if updated != old["hospital_death"] and (updated != "" or old["hospital_death"] != "0"
                    or person["partition"] != "development"):
                raise ValueError("Adjudication changed a label outside the approved cases")
            yield key, updated
    if reference:
        raise ValueError("The source cohort does not include every adjudicated window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run = (HERE / args.run).resolve()
    if run.parent != HERE:
        parser.error("Use a run directly under this cohort package")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("window_id", "hospital_death"))
    writer.writerows(adjudicated_rows(run))
    data = buffer.getvalue().encode()
    path = run / "mimic/private/outcomes_adjudicated.csv"
    if args.verify:
        if path.read_bytes() != data:
            raise ValueError("Published adjudicated outcomes differ from the roster")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    print("Adjudicated MIMIC labels verified")


if __name__ == "__main__":
    main()
