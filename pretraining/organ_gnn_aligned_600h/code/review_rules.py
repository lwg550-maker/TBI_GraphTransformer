"""Select only compatible timed source fields from the eICU inventories."""
import argparse
import json
from pathlib import Path
import re

from probe_sources import digest


OSMOTIC = re.compile(r"\b(mannitol|osmitrol)\b", re.I)
SALINE = re.compile(r"\b(saline|sodium chloride|nacl)\b", re.I)
THREE_PERCENT = re.compile(r"(?<![\d.])3(?:\.0)?\s*%")
ANTICONVULSANT = re.compile(r"\b(levetiracetam|keppra|phenytoin|dilantin|fosphenytoin|cerebyx|"
                           r"lacosamide|vimpat|valproate|depacon|phenobarbital)\b", re.I)
PREMIX_DOSE = re.compile(r"([\d,]+(?:\.[\d]+)?)\s*mg\s*/\s*([\d,]+(?:\.[\d]+)?)\s*ml\s+premix", re.I)


def amount_channel(path, label):
    if "|intake (ml)|" not in path.casefold():
        return None
    if OSMOTIC.search(label) or (THREE_PERCENT.search(label) and SALINE.search(label)):
        return "therapy:osmotherapy_any:dose:mL", 1.0
    if ANTICONVULSANT.search(label) and re.search(r"\b(ivpb|premix)\b", label, re.I):
        exact = PREMIX_DOSE.search(label)
        if exact:
            mass, volume = (float(value.replace(",", "")) for value in exact.groups())
            return "therapy:antiepileptic_any:dose:mg", mass / volume
        return "therapy:antiepileptic_any:dose_unquantified", None
    return None


def procedure_role(group, path, value):
    if group == "Intubation":
        prefix = "notes/Procedure Notes/Intubation/Technical Description/"
        proof = ("endotracheal tube inserted/", "Tube Passed/", "Tube secured at/",
                 "Tube position evaluated by ETCO2 detection/", "Tube position evaluated by auscultation/")
        if path.startswith(tuple(prefix + item for item in proof)):
            return "inserted"
    if group == "Extubation":
        prefix = "notes/Procedure Notes/Extubation/"
        if path == prefix + "Reason/Self extubation" and value == "Self extubation":
            return "self_extubation"
        if path.startswith(prefix + "Reason/") and value in {"No perceived need for further ventilatory support",
                                                            "No perceived need for further airway support"}:
            return "planned_reason"
        if path.startswith((prefix + "Evaluation/Air movement/", prefix + "Evaluation/Oxygenation/")):
            return "extubated"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--airway-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.source_inventory.read_bytes())
    airway = json.loads(args.airway_inventory.read_bytes())
    if inventory["source_manifest_sha256"] != airway["eicu_base_sha256"]:
        raise ValueError("Source reports use different eICU manifests")
    rules = []
    for path, label, valid, _ in inventory["tables"]["intake_output"]["histogram"]:
        channel = amount_channel(path, label) if valid else None
        if channel:
            concept, factor = channel
            rules.append({"source": "intakeoutput", "path": path, "label": label,
                          "concept": concept, "factor": factor})
    for group, path, value, _, n in airway["tables"]["structured_procedure_notes"]["histogram"]:
        role = procedure_role(group, path, value) if value and n else None
        if role:
            entry = {"source": "note", "group": group, "label": path, "value": value, "role": role}
            if entry not in rules:
                rules.append(entry)
    if not rules:
        raise ValueError("The inventories contain no compatible source rules")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"format": "eicu_gnn_reviewed_supplement",
                   "source_inventory_sha256": digest(args.source_inventory),
                   "airway_inventory_sha256": digest(args.airway_inventory),
                   "eicu_base_sha256": airway["eicu_base_sha256"], "rules": rules},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Selected {len(rules)} exact timed-source rule entries.")


if __name__ == "__main__":
    main()
