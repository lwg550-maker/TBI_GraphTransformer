"""Export the MIMIC-IV v3.1 adult TBI index cohort from a read-only local snapshot."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
CONFIG = None
CSV_NAME = "mimiciv31_tbi_master.csv"
QC_NAME = "extraction_qc.json"
DB = "mimiciv31"
FIELDS = (
    "subject_id", "hadm_id", "stay_id", "admittime", "dischtime", "icu_intime", "icu_outtime",
    "hospital_death", "hospital_expire_flag", "discharge_died_flag", "deathtime",
    "death_time_quality", "death_status_conflict", "death_label_source", "transfers_json",
)
TRANSFER_FIELDS = {"eventtype", "careunit", "intime", "outtime"}
TIME_QUALITY = {
    "missing", "before_admission", "no_discharge_time", "invalid_admission_window",
    "after_discharge", "within_admission",
}
TEST_TABLES = {
    "mimiciv_hosp.d_icd_diagnoses": "fixture_dictionary",
    "mimiciv_hosp.diagnoses_icd": "fixture_diagnoses",
    "mimiciv_hosp.admissions": "fixture_admissions",
    "mimiciv_hosp.patients": "fixture_patients",
    "mimiciv_hosp.transfers": "fixture_transfers",
    "mimiciv_icu.icustays": "fixture_icu",
}


def connect(config: Path):
    import psycopg

    return psycopg.connect(os.environ["TBI_MIMIC_DSN"], connect_timeout=8,
         options="-c default_transaction_read_only=on -c statement_timeout=600000 -c lock_timeout=5000")


def load_query() -> tuple[str, str]:
    text = (PACKAGE / "cohort.sql").read_text(encoding="utf-8-sig")
    _, begin, body = text.partition("-- QUERY_START\n")
    ctes, export, select = body.partition("-- EXPORT_SELECT\n")
    if not begin or not export or not ctes.lstrip().startswith("WITH"):
        raise ValueError("SQL extraction markers are missing.")
    return ctes, select.strip().removesuffix(";")


def run_selftest(conn, ctes: str, select: str) -> list[str]:
    wrapped = ctes + select
    for original, fixture in TEST_TABLES.items():
        wrapped = wrapped.replace(original, fixture)
    if "mimiciv_" in wrapped:
        raise ValueError("A production table remains in the synthetic query.")
    template = (PACKAGE / "selftest.sql").read_text(encoding="utf-8-sig")
    if template.count("-- COHORT_QUERY_HERE") != 1:
        raise ValueError("Invalid selftest fixture marker.")
    checks = conn.execute(template.replace("-- COHORT_QUERY_HERE", wrapped)).fetchall()
    failures = [name for name, passed in checks if not passed]
    if not checks or failures:
        raise RuntimeError(f"Synthetic cohort tests failed: {failures}")
    return [name for name, _ in checks]


def read_snapshot(conn, ctes: str) -> dict:
    query = ctes + """
    SELECT jsonb_build_object(
        'data', COALESCE((SELECT jsonb_agg(to_jsonb(e) ORDER BY e.subject_id) FROM exported e),'[]'::jsonb),
        'screening', (SELECT to_jsonb(s) FROM screening s),
        'source_checks', (SELECT to_jsonb(s) FROM source_checks s),
        'dictionary_code_counts', (SELECT jsonb_object_agg(code_path,n) FROM (
            SELECT code_path,count(*) AS n FROM eligible_codes GROUP BY 1
        ) c)
    )
    """
    return conn.execute(query).fetchone()[0]


def csv_bytes(rows: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        if set(row) != set(FIELDS) or not isinstance(row["transfers_json"], list):
            raise ValueError("Unexpected export schema.")
        writer.writerow({
            **row,
            "death_status_conflict": int(row["death_status_conflict"]),
            "transfers_json": json.dumps(row["transfers_json"], ensure_ascii=False, separators=(",", ":")),
        })
    return buffer.getvalue().encode("utf-8-sig")


def summarize_csv(data: bytes) -> dict[str, int]:
    csv.field_size_limit(4 * 1024 * 1024)
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or []) != FIELDS:
        raise ValueError("CSV column contract not satisfied.")
    unique_ids = {name: set() for name in ("subject_id", "hadm_id", "stay_id")}
    counts = dict.fromkeys((
        "patients", "admissions", "index_icu_stays", "died_in_hospital",
        "alive_at_discharge", "hospital_death_unknown", "death_time_after_discharge",
        "died_with_time_after_discharge", "died_with_missing_deathtime",
        "death_status_conflicts", "labels_inferred_without_primary_flag", "missing_icu_outtime",
        "missing_dischtime", "no_transfer_records", "transfer_records", "transfer_records_with_null_boundary",
    ), 0)
    for row in reader:
        if set(row) != set(FIELDS) or any(value is None for value in row.values()):
            raise ValueError("Ragged CSV row.")
        for name, seen in unique_ids.items():
            key = row[name]
            if not key.isdigit() or key in seen:
                raise ValueError(f"Missing or duplicate {name}.")
            seen.add(key)
        if not row["admittime"] or not row["icu_intime"]:
            raise ValueError("Missing required anchor timestamp.")
        death, raw = row["hospital_death"], row["hospital_expire_flag"]
        quality = row["death_time_quality"]
        if (death not in {"","0","1"} or row["death_status_conflict"] not in {"0","1"}
                or quality not in TIME_QUALITY or (raw in {"0","1"} and raw != death)):
            raise ValueError("Hospital death output does not match its contract.")
        if quality == "after_discharge" and not (
                datetime.fromisoformat(row["deathtime"]) > datetime.fromisoformat(row["dischtime"])):
            raise ValueError("Late death timestamp classification does not match source times.")
        transfers = json.loads(row["transfers_json"])
        if not isinstance(transfers, list) or any(not isinstance(t, dict) or set(t) != TRANSFER_FIELDS for t in transfers):
            raise ValueError("Unexpected transfer event schema.")
        counts["patients"] += 1
        counts["died_in_hospital"] += int(death == "1")
        counts["alive_at_discharge"] += int(death == "0")
        counts["hospital_death_unknown"] += int(death == "")
        counts["death_time_after_discharge"] += int(quality == "after_discharge")
        counts["died_with_time_after_discharge"] += int(death == "1" and quality == "after_discharge")
        counts["died_with_missing_deathtime"] += int(death == "1" and not row["deathtime"])
        counts["death_status_conflicts"] += int(row["death_status_conflict"])
        counts["labels_inferred_without_primary_flag"] += int(death != "" and raw == "")
        counts["missing_icu_outtime"] += int(not row["icu_outtime"])
        counts["missing_dischtime"] += int(not row["dischtime"])
        counts["no_transfer_records"] += int(not transfers)
        counts["transfer_records"] += len(transfers)
        counts["transfer_records_with_null_boundary"] += sum(
            t["intime"] is None or t["outtime"] is None for t in transfers
        )
    counts["admissions"] = len(unique_ids["hadm_id"])
    counts["index_icu_stays"] = len(unique_ids["stay_id"])
    if not counts["patients"]:
        raise ValueError("Empty extraction.")
    return counts


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def package_hashes() -> dict[str, str]:
    return {name: sha((PACKAGE / name).read_bytes())
            for name in ("cohort.sql", "extract_cohort.py", "selftest.sql")}


def verify_export(output: Path) -> dict:
    qc = json.loads((output / QC_NAME).read_text(encoding="utf-8"))
    data = (output / CSV_NAME).read_bytes()
    if (qc["csv_sha256"] != sha(data) or qc["source_file_sha256"] != package_hashes()
            or qc["summary"] != summarize_csv(data)):
        raise ValueError("On-disk artifact failed checksum, schema, or count verification.")
    return qc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Run only the synthetic SQL tests.")
    mode.add_argument("--verify", action="store_true", help="Read and verify existing export without a database connection.")
    parser.add_argument("--config", type=Path, default=CONFIG, help="Reserved. Reads TBI_MIMIC_DSN from the environment.")
    parser.add_argument("--out", type=Path, metavar="EXISTING_DIR", help="Explicit output directory for an extraction; no overwrite.")
    args = parser.parse_args()
    output = (args.out or PACKAGE).resolve(strict=True)
    if args.verify:
        print(json.dumps({"verified": True, **verify_export(output)["summary"]}))
        return
    if not args.test:
        if args.out is None or not output.is_dir():
            parser.error("Extraction requires --out with an existing directory.")
        if any(os.path.lexists(output / name) for name in (CSV_NAME, QC_NAME)):
            parser.error("Output already exists; use a different empty output directory.")
    ctes, select = load_query()
    with connect(args.config) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        db_name, read_only, isolation = conn.execute(
            "SELECT current_database(),current_setting('transaction_read_only'),current_setting('transaction_isolation')"
        ).fetchone()
        if (db_name, read_only, isolation) != (DB, "on", "repeatable read"):
            raise RuntimeError("Refusing unexpected connection or transaction state.")
        tests = run_selftest(conn, ctes, select)
        if args.test:
            print(json.dumps({"synthetic_tests_passed": tests}))
            return
        result = read_snapshot(conn, ctes)

    checks = result["source_checks"]
    if any(checks[name] != 0 for name in ("index_ineligible", "nonfirst_admission", "nonfirst_icu")):
        raise ValueError("At least one export row failed first adult admission / first ICU checks.")
    data = csv_bytes(result["data"])
    summary = summarize_csv(data)
    screening = result["screening"]
    if (summary["patients"] != screening["adult_coded_patients_with_icu"]
            or summary["patients"] != summary["died_in_hospital"] + summary["alive_at_discharge"] + summary["hospital_death_unknown"]
            or screening["coded_admissions"] != screening["adult_coded_admissions"]
                + screening["coded_admissions_under_18"] + screening["coded_admissions_age_unknown"]
            or screening["adult_coded_admissions"] != screening["adult_coded_admissions_no_icu_anchor"]
                + screening["adult_coded_admissions_with_icu"]):
        raise ValueError("Cohort screening and export counts do not reconcile.")
    qc = {
        "cohort_version": "1", "database_release": "MIMIC-IV v3.1", "database_name": db_name,
        "transaction_read_only": True, "transaction_isolation": isolation,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "screening": screening, "summary": summary, "source_checks": checks,
        "dictionary_code_counts": result["dictionary_code_counts"],
        "synthetic_tests_passed": tests, "csv_sha256": sha(data), "source_file_sha256": package_hashes(),
    }
    with (output / CSV_NAME).open("xb") as f:
        f.write(data)
    with (output / QC_NAME).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(qc, f, indent=2)
        f.write("\n")
    qc = verify_export(output)
    print(json.dumps({"verified": True, "screening": qc["screening"], "summary": qc["summary"],
                      "source_checks": qc["source_checks"], "synthetic_tests_passed": len(tests)}))


if __name__ == "__main__":
    main()
