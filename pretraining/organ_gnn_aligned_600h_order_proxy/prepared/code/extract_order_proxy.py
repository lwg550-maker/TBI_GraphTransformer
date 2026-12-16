"""Read eligible eICU medication orders for the unchanged non-TBI cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from aligned_data import BASE_SHA
from order_proxy import SQL_DRUG_NAMES, normalized, qualify
from probe_sources import SCOPE, digest, frozen_roster, read_connection, scope_params


QUERY = SCOPE + """
SELECT s.stay, s.through, m.medicationid, m.drugname, m.drugorderoffset, m.drugstartoffset,
       m.drugstopoffset, m.drugordercancelled, m.routeadmin, m.frequency, m.prn, m.dosage
FROM scope s JOIN public.medication m ON m.patientunitstayid=s.stay
WHERE (m.drugorderoffset <= s.through OR m.drugorderoffset IS NULL)
  AND (m.drugstartoffset <= s.through OR m.drugstartoffset IS NULL)
  AND (m.drugstopoffset > 0 OR m.drugstopoffset IS NULL OR m.drugstartoffset >= 0)
  AND m.drugname ~* %(drug_names)s
"""

FIELDS = pa.schema([
    ("stay", pa.int32()), ("order_id", pa.int32()), ("family", pa.string()), ("agent", pa.string()),
    ("start_min", pa.int32()), ("stop_min", pa.int32()), ("available_min", pa.int32()),
    ("continuous_evidence", pa.string()), ("route", pa.string()), ("frequency", pa.string()),
    ("dosage", pa.string()), ("cancelled", pa.string()), ("prn", pa.string()),
])


def extract(out, roster):
    params = {**scope_params(roster), "drug_names": SQL_DRUG_NAMES}
    rejected, accepted, supporting_fields = Counter(), Counter(), Counter()
    with read_connection() as con, con.cursor() as admin:
        admin.execute("SELECT current_database(), current_setting('transaction_read_only')")
        if admin.fetchone() != ("eicu", "on"):
            raise ValueError("Expected a local read-only eICU session")
        admin.execute("SET LOCAL statement_timeout = '8min'")
        with con.cursor("organ_gnn_continuous_orders") as cur, pq.ParquetWriter(out, FIELDS, compression="zstd") as stream:
            cur.execute(QUERY, params)
            while batch := cur.fetchmany(32768):
                chosen = []
                for stay, end, order_id, name, entered, start, stop, cancelled, route, frequency, prn, dosage in batch:
                    reason, qualified = qualify(name, entered, start, stop, cancelled, route, frequency, prn, dosage, end)
                    if qualified is None:
                        rejected[reason] += 1
                        continue
                    family, agent, evidence = qualified
                    accepted[agent] += 1
                    supporting_fields[evidence] += 1
                    chosen.append(dict(zip(FIELDS.names, (stay, order_id, family, agent, start, stop, entered, evidence,
                                                            normalized(route), normalized(frequency),
                                                            normalized(dosage), normalized(cancelled), normalized(prn)),
                                           strict=True)))
                if chosen:
                    stream.write_table(pa.Table.from_pylist(chosen, schema=FIELDS))
        con.rollback()
    return rejected, accepted, supporting_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    roster = frozen_roster()
    out.mkdir(parents=True, exist_ok=False)
    picked = out / "eligible_medication_orders.parquet"
    rejected, accepted, evidence = extract(picked, roster)
    receipt = {"eicu_base_manifest_sha256": BASE_SHA, "database": "eicu", "read_only": True,
               "roster_stays": {str(name): int(n) for name, n in roster.groupby("split").size().items()},
               "candidates": sum(rejected.values()) + sum(accepted.values()), "excluded": rejected,
               "eligible_orders": sum(accepted.values()), "eligible_by_agent": accepted, "evidence": evidence,
               "orders_sha256": digest(picked), "rules_code_sha256": digest(Path(__file__).with_name("order_proxy.py")),
               "query_code_sha256": digest(Path(__file__))}
    (out / "order_extraction.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in ("candidates", "excluded", "eligible_orders", "eligible_by_agent", "evidence")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
