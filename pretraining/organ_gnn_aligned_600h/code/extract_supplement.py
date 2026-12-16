"""Extract only explicitly reviewed missing event definitions from read-only eICU."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from aligned_data import BASE_SHA
from probe_sources import SCOPE, digest, frozen_roster, read_connection, scope_params


SCHEMA = pa.schema([("stay", pa.int32()), ("concept", pa.string()), ("occurred_s", pa.int32()),
                    ("recorded_s", pa.int32()), ("value", pa.float32())])

def statements(rules):
    marked = [row for row in rules if row["source"] == "note"]
    if marked:
        sql = SCOPE + """
, mapping AS (
    SELECT * FROM unnest(%(groups)s::text[], %(labels)s::text[], %(values)s::text[], %(roles)s::text[])
                  AS reviewed(note_type, note_path, note_value, role)
), confirmed AS (
    SELECT s.stay, n.noteoffset,
        min(greatest(n.noteoffset, n.noteenteredoffset)) FILTER (WHERE m.role='inserted') AS insertion,
        min(greatest(n.noteoffset, n.noteenteredoffset)) FILTER (WHERE m.role='planned_reason') AS planned,
        min(greatest(n.noteoffset, n.noteenteredoffset)) FILTER (WHERE m.role='extubated') AS removal,
        min(greatest(n.noteoffset, n.noteenteredoffset)) FILTER (WHERE m.role='self_extubation') AS self_removed
    FROM scope s JOIN public.note n ON n.patientunitstayid=s.stay
    JOIN mapping m ON m.note_type=n.notetype AND m.note_path=n.notepath AND m.note_value=n.notevalue
    WHERE n.noteoffset BETWEEN 0 AND s.through AND n.noteenteredoffset <= s.through
    GROUP BY s.stay, n.noteoffset
)
SELECT stay, 'procedure:intubation', noteoffset * 60, insertion * 60, NULL::real
FROM confirmed WHERE insertion IS NOT NULL
UNION ALL
SELECT stay, 'procedure:extubation', noteoffset * 60, greatest(removal, planned) * 60, NULL::real
FROM confirmed WHERE removal IS NOT NULL AND planned IS NOT NULL
    AND (self_removed IS NULL OR self_removed > greatest(removal, planned))
UNION ALL
SELECT stay, 'procedure:unplanned_extubation_patient', noteoffset * 60, self_removed * 60, NULL::real
FROM confirmed WHERE self_removed IS NOT NULL
"""
        yield "note", sql, {key: [row[field] for row in marked] for key, field in
                            (("groups", "group"), ("labels", "label"), ("values", "value"), ("roles", "role"))}

    marked = [row for row in rules if row["source"] == "intakeoutput"]
    if marked:
        sql = SCOPE + """
, mapping AS (
    SELECT * FROM unnest(%(paths)s::text[], %(labels)s::text[], %(concepts)s::text[], %(factors)s::double precision[])
                  AS reviewed(path, source_label, concept, factor)
)
SELECT s.stay, m.concept, x.intakeoutputoffset * 60,
       greatest(x.intakeoutputoffset, x.intakeoutputentryoffset) * 60, (x.cellvaluenumeric * m.factor)::real
FROM scope s JOIN public.intakeoutput x ON x.patientunitstayid = s.stay
JOIN mapping m ON m.path = x.cellpath AND m.source_label = x.celllabel
WHERE x.intakeoutputoffset BETWEEN 0 AND s.through AND x.intakeoutputentryoffset <= s.through
  AND x.cellvaluenumeric > 0 AND x.cellvaluenumeric < 'NaN'::numeric
"""
        yield "intakeoutput", sql, {key: [row[field] for row in marked] for key, field in
                                   (("paths", "path"), ("labels", "label"), ("concepts", "concept"),
                                    ("factors", "factor"))}


def validate_rules(spec):
    rules = spec["rules"]
    used = set()
    for rule in rules:
        source = rule["source"]
        if source == "note":
            key = (source, rule["group"], rule["label"], rule["value"])
            if rule["role"] not in {"inserted", "planned_reason", "extubated", "self_extubation"} or not rule["value"]:
                raise ValueError("Require a reviewed procedure evidence field")
        elif source == "intakeoutput":
            key = (source, rule["path"], rule["label"])
            accepted = {"therapy:osmotherapy_any:dose:mL", "therapy:antiepileptic_any:dose_unquantified",
                        "therapy:antiepileptic_any:dose:mg"}
            factor = rule["factor"]
            if ("|intake (ml)|" not in rule["path"].casefold() or rule["concept"] not in accepted
                    or (factor is None) != rule["concept"].endswith(":dose_unquantified")
                    or (factor is not None and not 0 < factor < 1000)):
                raise ValueError("Require an explicitly measured intake volume compatible with the GNN")
        else:
            raise ValueError("Unsupported supplemental source")
        if key in used:
            raise ValueError("Duplicate source mapping")
        used.add(key)
    return rules


def extract(scope, rules):
    params = scope_params(scope)
    events = set()
    per_source = Counter()
    with read_connection() as con, con.cursor() as admin:
        admin.execute("SELECT current_database(), current_setting('transaction_read_only')")
        if admin.fetchone() != ("eicu", "on"):
            raise ValueError("Expected the local read-only eICU database")
        admin.execute("SET LOCAL statement_timeout = '8min'")
        for i, (name, sql, rules_params) in enumerate(statements(rules)):
            with con.cursor(f"gnn_eicu_supplement_{i}") as cur:
                cur.execute(sql, {**params, **rules_params})
                while batch := cur.fetchmany(32768):
                    events.update(batch)
                    per_source[name] += len(batch)
                print(f"{name}: {per_source[name]} matched rows", flush=True)
        con.rollback()
    rows = [dict(zip(SCHEMA.names, row, strict=True)) for row in
            sorted(events, key=lambda t: (t[0], t[2], t[3], t[1], t[4] is not None, t[4] or 0.0))]
    return rows, per_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError("Supplement output must be a new directory")
    spec = json.loads(args.rules.read_bytes())
    if spec["format"] != "eicu_gnn_reviewed_supplement" or spec["eicu_base_sha256"] != BASE_SHA:
        raise ValueError("The supplemental source review uses a different eICU base")
    rules = validate_rules(spec)
    roster = frozen_roster()
    rows, sources = extract(roster, rules)
    root.mkdir(parents=True, exist_ok=False)
    parquet = root / "supplement.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), parquet, compression="zstd")
    outcome = {"eicu_base_sha256": BASE_SHA, "file": parquet.name, "sha256": digest(parquet),
               "rules_sha256": digest(args.rules), "rules": rules, "confirmed_source_counts": sources,
               "deduplicated_rows": len(rows), "by_concept": Counter(row["concept"] for row in rows),
               "read_only": True}
    print(json.dumps({key: outcome[key] for key in ("deduplicated_rows", "by_concept", "sha256")},
                     ensure_ascii=False), flush=True)
    (root / "supplement_manifest.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
