"""Use the audited 35-patient inference at ICUOffset for the sensitivity cohort."""
import pandas as pd
from timeline import ICU, IMC


class AnchorPolicy:
    def __init__(self, audit_path):
        audit = pd.read_csv(audit_path)
        assert len(audit) == 400 and audit.CaseID.is_unique
        self.expected = set(audit.loc[audit.group == 'ICU_and_other', 'CaseID'])
        assert len(self.expected) == 35
        self.used = set()

    def choose(self, case, rows, strict_status):
        at_origin = {row.HospitalUnit for row in rows if row.Offset == case.ICUOffset}
        mapped = at_origin & (ICU | IMC)
        infer = strict_status == 'ambiguous_first_icu' and len(mapped) == 1 and mapped <= ICU
        assert infer == (case.CaseID in self.expected)
        if not infer:
            return rows, 'v3_strict'
        self.used.add(case.CaseID)
        filtered = [row for row in rows
                    if row.Offset != case.ICUOffset or row.HospitalUnit in mapped]
        return filtered, 'inferred_unique_mapped_ICU'

    def verify(self):
        assert self.used == self.expected

