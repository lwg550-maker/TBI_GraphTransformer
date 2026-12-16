"""Build aggregate, reproducible four-landmark TBI feasibility tables."""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from psycopg.rows import dict_row


HERE = Path(__file__).resolve().parent
LANDMARKS = (6, 12, 24, 48)
SOURCE_ROOT = Path(os.environ.get("GNNT_SOURCE_ROOT", HERE.parent / "runtime/normalization/source"))
DB_HELPER = Path(os.environ.get("GNNT_DB_HELPER", HERE.parent / "runtime/db_readonly.py"))
DATABASES = {"mimic": "mimiciv31", "eicu": "eicu"}
SQL_HEADER = (
    "SET default_transaction_read_only = on;",
    "SET statement_timeout = '10min';",
)
SOURCE_SPLITS = ("pretrain_train", "pretrain_validation", "pretrain_audit")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_frozen_config(bundle):
    with ZipFile(bundle) as archive:
        checksums = dict(
            reversed(line.split(maxsplit=1))
            for line in archive.read("SHA256SUMS.txt").decode().splitlines()
            if line.strip()
        )
        config_data = archive.read("encoder_config.json")
        if hashlib.sha256(config_data).hexdigest() != checksums.get("encoder_config.json"):
            raise ValueError("Frozen package checksum mismatch for encoder_config.json")
        config = json.loads(config_data)
        checkpoint = config.get("recommended_checkpoint")
        if checkpoint is None and type(config.get("epoch")) is int and config["epoch"] > 0:
            checkpoint = f"transformer_epoch{config['epoch']}.pt"
        if checkpoint is None or checkpoint not in checksums:
            raise ValueError("Frozen encoder checkpoint is missing from the checksum manifest")
        if config["binding"]["config"]["width"] != 128 or config.get("representation_width", 128) != 128:
            raise ValueError("Unexpected frozen encoder width")
        if hashlib.sha256(archive.read(checkpoint)).hexdigest() != checksums[checkpoint]:
            raise ValueError(f"Frozen package checksum mismatch for {checkpoint}")
    config["checkpoint_name"] = checkpoint
    config["checkpoint_sha256"] = checksums[checkpoint]
    return config


def load_source_membership(source_root, config):
    manifest_path = source_root / "data/ready600_weightqc_v2/manifest.json"
    if sha256(manifest_path) != config["binding"]["data_sha256"]:
        raise ValueError("Prepared source manifest is not bound to frozen encoder")
    manifest = json.loads(manifest_path.read_bytes())
    if any(config[key] != manifest[key] for key in ("vocabulary", "scaling", "lookback_h")):
        raise ValueError("Source vocabulary, scaling or window differs from the encoder")
    cohort_path = source_root / "data/events606/cohort.json"
    if sha256(cohort_path) != manifest["identity"]["cohort"]:
        raise ValueError("Source cohort is not bound to the prepared manifest")
    cohort = json.loads(cohort_path.read_bytes())

    # The published archive carries fingerprints. The restricted keys are read locally.
    dependencies = {}
    for path, expected_hash in cohort["binding"].items():
        source_file = Path(path)
        if sha256(source_file) != expected_hash:
            raise ValueError(f"Bound pretraining dependency changed: {source_file.name}")
        dependencies[source_file.name] = source_file
    with dependencies["mimic_tbi_exclusions.csv"].open(encoding="utf-8-sig", newline="") as handle:
        excluded = {int(row["subject_id"]) for row in csv.DictReader(handle)}

    people = {}
    stays = {}
    with gzip.open(dependencies["targets_only.csv.gz"], "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            person, stay, split = int(row["subject_id"]), row["stay_id"], row["split"]
            if person in excluded:
                continue
            if people.setdefault(person, split) != split or stays.setdefault(stay, split) != split:
                raise ValueError("Source person or stay crosses pretraining partitions")
    if (
        len(excluded) != 517
        or len(people) != manifest["patients"]
        or Counter(stays.values()) != manifest["stays"]
        or stays.keys() != cohort["stays"].keys()
        or any(split != cohort["stays"][stay][0] for stay, split in stays.items())
    ):
        raise ValueError("Source membership differs from the frozen cohort receipt")
    return people


def make_connector(helper_path):
    spec = importlib.util.spec_from_file_location("tbi_local_db_readonly", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    @contextmanager
    def connect(database):
        with helper.connect(database) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT current_database(), current_setting('transaction_read_only')")
                if cursor.fetchone() != (DATABASES[database], "on"):
                    raise RuntimeError(f"Unexpected or writable database session for {database}")
            yield connection

    return connect


def read_cohort(connect, database):
    lines = (HERE / f"{database}_cohort.sql").read_text(encoding="utf-8-sig").splitlines()
    if tuple(lines[:2]) != SQL_HEADER:
        raise ValueError(f"Missing read-only SQL header for {database}")
    with connect(database) as connection, connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute("\n".join(lines[2:]))
        patients = cursor.fetchall()
    if not patients or len({p["patient_id"] for p in patients}) != len(patients):
        raise ValueError(f"{database} cohort is empty or contains repeated people")
    for patient in patients:
        patient["_eligible_hours"] = []
        if patient["status"] != "accepted":
            continue
        outcome = patient["outcome"]
        death = patient["death_s"]
        if outcome not in (None, 0, 1) or (outcome == 1 and death is None) or (outcome == 0 and death is not None):
            raise ValueError(f"Inconsistent death status in {database} cohort")
        if patient["icu_end_s"] is None or patient["hospital_end_s"] is None:
            raise ValueError(f"Accepted {database} index has incomplete follow-up clocks")
        for hour in LANDMARKS:
            if landmark_status(patient, hour) == "eligible":
                patient["_eligible_hours"].append(hour)
    return patients


def landmark_status(patient, hour):
    if patient["status"] != "accepted":
        return patient["status"]
    limit = hour * 3600
    death = patient["death_s"]
    exit_time = min(patient["icu_end_s"], patient["hospital_end_s"])
    if death is not None and death <= min(limit, exit_time):
        return "death_before_or_at_landmark"
    if exit_time <= limit:
        return "exit_before_or_at_landmark"
    return "eligible"


def strata(patients, mimic):
    groups = [("overall", "all", patients)]
    for dimension, key in (("era", "era"), ("case_evidence", "case_evidence"), ("index_status", "status"),
                           ("timing_issue", "timing_issue"), ("icu_record_source", "icu_record_source")):
        labels = sorted({str(p[key]) for p in patients if p.get(key) is not None})
        groups += [(dimension, label, [p for p in patients if str(p.get(key)) == label]) for label in labels]
    if mimic:
        groups += [
            ("mimic_bone_code", label, [p for p in patients if p[key]])
            for label, key in (("combination_only", "combo_only"), ("digit4_added_only", "fourth_digit4_only"))
        ]
    return groups


def index_flow(patients):
    return json.dumps(dict(sorted(Counter(p["status"] for p in patients).items())), ensure_ascii=False)


def cohort_summary(database, patients):
    records = []
    for group, label, members in strata(patients, database == "mimic"):
        prior_people = None
        prior_deaths = None
        for hour in LANDMARKS:
            disposition = Counter(landmark_status(p, hour) for p in members)
            eligible = [p for p in members if hour in p["_eligible_hours"]]
            people = {p["patient_id"] for p in eligible}
            deaths = sum(p["outcome"] == 1 for p in eligible)
            known = sum(p["outcome"] is not None for p in eligible)
            if prior_people is not None and not people <= prior_people:
                raise ValueError("Landmark risk sets are not nested")
            if prior_deaths is not None and deaths > prior_deaths:
                raise ValueError("Nested landmark death count increased")
            if len(people) != disposition["eligible"] or not 0 <= deaths <= known <= len(people):
                raise ValueError("Landmark cohort or outcome arithmetic does not reconcile")
            prior_people = people
            prior_deaths = deaths
            death_before = disposition["death_before_or_at_landmark"]
            exit_before = disposition["exit_before_or_at_landmark"]
            other = len(members) - len(eligible) - death_before - exit_before
            records.append(dict(
                database=database, group=group, stratum=label, landmark_h=hour,
                candidate_patients=len(members), index_status_counts=index_flow(members),
                excluded_index_status=other, death_before_or_at_landmark=death_before,
                left_index_icu_or_hospital_before_or_at_landmark=exit_before,
                eligible_patients=len(eligible), known_outcome=known,
                unknown_outcome=len(eligible) - known, deaths=deaths,
                mortality_pct=round(100 * deaths / known, 4) if known else None,
                alive_cross_hospital_transfers=sum(
                    bool(p["cross_hospital_transfer"]) and p["outcome"] == 0 for p in eligible
                ),
                hospital_death_time_proxy=sum(
                    p.get("death_time_source") in ("hospital_discharge_proxy", "discharge_proxy_after_conflict")
                    for p in eligible
                ),
                death_time_disagreement=sum(
                    bool(p.get("unit_death_after_hospital"))
                    or p.get("death_time_source") == "discharge_proxy_after_conflict" for p in eligible
                ),
            ))
    return records


def overlap_summary(patients, source_people):
    records = []
    for group, label, members in strata(patients, mimic=True):
        if group == "index_status":
            continue
        for hour in (0, *LANDMARKS):
            eligible = [p for p in members if hour in p["_eligible_hours"]] if hour else members
            overlaps = Counter(source_people.get(p["patient_id"]) for p in eligible)
            deaths = Counter(source_people.get(p["patient_id"]) for p in eligible if p["outcome"] == 1)
            exposed = sum(overlaps[s] for s in SOURCE_SPLITS[:2])
            exposed_deaths = sum(deaths[s] for s in SOURCE_SPLITS[:2])
            any_overlap = sum(overlaps[s] for s in SOURCE_SPLITS)
            any_overlap_deaths = sum(deaths[s] for s in SOURCE_SPLITS)
            records.append(dict(
                group=group, stratum=label, population="risk_set" if hour else "index_candidates",
                landmark_h=hour or None, patients=len(eligible),
                known_outcome=sum(p["outcome"] is not None for p in eligible), deaths=sum(deaths.values()),
                train_overlap=overlaps["pretrain_train"], train_overlap_deaths=deaths["pretrain_train"],
                selection_validation_overlap=overlaps["pretrain_validation"],
                selection_validation_overlap_deaths=deaths["pretrain_validation"],
                audit_only_overlap=overlaps["pretrain_audit"], audit_only_overlap_deaths=deaths["pretrain_audit"],
                train_or_selection_overlap=exposed, train_or_selection_overlap_deaths=exposed_deaths,
                any_source_overlap=any_overlap, any_source_overlap_deaths=any_overlap_deaths,
                no_source_overlap_patients=len(eligible) - any_overlap, no_source_overlap_deaths=deaths[None],
            ))
    return records


def write_csv(path, records):
    records = list(records)
    if not records:
        raise ValueError(f"Empty result for {path.name}")
    names = list(dict.fromkeys(key for row in records for key in row))
    if {"patient_id", "admission_id", "index_stay_id"} & set(names):
        raise ValueError("Output must contain aggregates only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                            prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=names)
            writer.writeheader()
            writer.writerows(records)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE.parent / "MIMIC_NTBI_Transformer.zip")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--db-helper", type=Path, default=DB_HELPER)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--section", choices=("all", "cohorts", "events"), default="all")
    args = parser.parse_args()

    config = read_frozen_config(args.bundle)
    connect = make_connector(args.db_helper)
    source_people = load_source_membership(args.source_root, config)
    if args.section != "events":
        mimic = read_cohort(connect, "mimic")
    eicu = read_cohort(connect, "eicu")

    if args.section != "events":
        cohort_rows = cohort_summary("mimic", mimic) + cohort_summary("eicu", eicu)
        for row in cohort_rows:
            if row["group"] == "overall":
                print(row["database"], row["landmark_h"], row["eligible_patients"], row["deaths"], flush=True)
        write_csv(args.output_dir / "cohort_landmarks.csv", cohort_rows)
        write_csv(args.output_dir / "mimic_pretraining_overlap.csv", overlap_summary(mimic, source_people))

    if args.section != "cohorts":
        from eicu_events import OLD_MAPPING, audit_events

        patients = [p for p in eicu if p["_eligible_hours"]]
        print(f"eICU event mapping catalog SHA-256 {sha256(OLD_MAPPING)}", flush=True)
        coverage = list(audit_events(connect, patients, config, args.source_root))
        strict = {
            row["landmark_h"]: row for row in coverage
            if row["scope"] == "overall" and row["level"] == "all" and row["mapping_set"] == "strict"
        }
        for hour in LANDMARKS:
            denominator = sum(hour in patient["_eligible_hours"] for patient in patients)
            row = strict[hour]
            if denominator != row["eligible_patients"]:
                raise ValueError("eICU coverage denominator differs from the landmark risk set")
            if row["retained_patients"] + row["empty_prefix_patients"] != denominator:
                raise ValueError("eICU retained and empty prefixes do not reconcile")
        write_csv(args.output_dir / "eicu_event_coverage.csv", coverage)
    print(f"Aggregate audit tables written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
