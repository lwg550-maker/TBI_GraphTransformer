"""Export the verified eICU physical-ICU-start cohort and landmark subsets."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import json
import sys


PACKAGE = Path(__file__).resolve().parent
AUDIT_DIRECTORY = PACKAGE.parents[1] / "eICU_Audit"
HOURS = (0, 6, 12, 24, 48)
IDS = ("uniquepid", "patienthealthsystemstayid", "patientunitstayid")


def group_name(hours):
    return f"{hours}h" if hours else "all"


def filename(hours):
    name = f"landmark_{hours:02}h" if hours else "master"
    return f"eicu_crd20_tbi_{name}_physical_icu_start.csv"


def validate_export(records, hours, audit):
    screening = audit["screening"]
    if hours:
        counts = audit["merge_supported_by_recorded_units"][str(hours)]
        expected_count = counts["included"]
        expected_statuses = {
            state: counts.get(f"hospital_outcome_{state}", 0)
            for state in ("alive", "expired", "unknown", "conflict")
        }
    else:
        expected_count = screening["mother_icu_proxy"]
        expected_statuses = {
            state: screening.get(f"mother_outcome_{state}", 0)
            for state in ("alive", "expired", "unknown", "conflict")
        }
    if not records or len(records) != expected_count:
        raise ValueError(f"Patient count differs from the audit for {group_name(hours)}.")
    actual = Counter(row["hospital_outcome_status"] for row in records)
    if any(actual[state] != count for state, count in expected_statuses.items()):
        raise ValueError(f"Outcome counts differ from the audit for {group_name(hours)}.")
    for field in IDS:
        values = {row[field] for row in records}
        if len(values) != len(records) or None in values or "" in values:
            raise ValueError(f"Missing or repeated {field} for {group_name(hours)}.")


def main(default_hours=0):
    parser = ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path, help="New CSV path for this cohort")
    output.add_argument("--batch-out", type=Path, help="Parent containing the five output directories")
    args = parser.parse_args()
    hours = HOURS if args.batch_out else (default_hours,)
    targets = {h: args.batch_out / group_name(h) / filename(h) if args.batch_out else args.out for h in hours}
    for target in targets.values():
        if target.exists() or not target.parent.is_dir():
            parser.error("Choose a new CSV path in an existing directory.")

    sys.path.insert(0, str(AUDIT_DIRECTORY))
    from audit_eicu import audit

    expected = json.loads((AUDIT_DIRECTORY / "audit_counts.json").read_text(encoding="utf-8-sig"))
    records = {h: [] for h in hours}
    actual = audit(cohort_rows=records)
    if json.loads(json.dumps(actual)) != expected:
        raise ValueError("The read-only audit differs from the verified eICU counts.")

    for h, rows in records.items():
        validate_export(rows, h, expected)
    for h, rows in records.items():
        rows.sort(key=lambda row: tuple(row[name] for name in IDS))
        with targets[h].open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({"cohort": group_name(h), "patients": len(rows),
                          "hospital_deaths": sum(row["hospital_death"] == 1 for row in rows)}))


if __name__ == "__main__":
    main()
