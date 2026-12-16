"""Generate medication-order proxy supervision without interpreting orders as delivery."""
from collections import defaultdict
from math import nan

GROUPS = ("transfusion","vasopressor","osmotherapy")


def merge(intervals):
    """Combine overlapping or contiguous coverage for one medication."""
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def labels(rows, landmark, observed, supported):
    limit = landmark + 24 * 60
    upper = min(limit, observed)
    full = observed >= limit
    by_family = defaultdict(lambda: defaultdict(list))
    uncertain = defaultdict(list)
    for family, agent, recorded, start, stop in rows:
        if start is None:
            if recorded is None or recorded <= upper:
                uncertain[family].append((agent, start, stop))
            continue
        if start > upper or start >= observed or recorded is not None and recorded > upper:
            continue
        if recorded is None or stop is None or stop < start or (stop == 0 and start >= 0):
            uncertain[family].append((agent, start, None if stop is None or stop <= start else stop))
        if recorded is not None:
            by_family[family][agent].append((recorded,start,stop))
    out = {}
    for family in GROUPS:
        positive = False
        ambiguous = any(start is None for _,start,_ in uncertain[family])
        for agent, orders in by_family[family].items():
            known_intervals = merge((start, stop) for _,start,stop in orders if stop is not None and stop > start)
            candidate_starts = {start for _,start,_ in orders if landmark < start < observed}
            for start in candidate_starts:
                if any(lo < start <= hi for lo,hi in known_intervals):
                    continue
                if any((s is None or s < start) and (e is None or e >= start)
                       for a,s,e in uncertain[family] if a==agent):
                    ambiguous = True
                else:
                    positive = True
        out[family+"_new_start"] = (1. if positive else 0. if full and not ambiguous and family in supported else nan)
    continued = []
    for agent, orders in by_family["vasopressor"].items():
        intervals = merge((start,stop) for _,start,stop in orders if stop is not None and stop > start)
        visible = [(start,stop) for recorded,start,stop in orders
                   if recorded <= landmark and start <= landmark and stop is not None and stop > start]
        for lo,hi in intervals:
            if lo < landmark < hi and any(lo <= start <= landmark < stop for start,stop in visible):
                if hi > upper and not full or any(
                    (start is None or start < upper) and (stop is None or stop > landmark)
                    for name,start,stop in uncertain["vasopressor"] if name==agent
                ):
                    return {**out,"vasopressor_continuation_hours":nan}
                continued.append((landmark,min(upper,hi)))
    if not continued:
        out["vasopressor_continuation_hours"] = nan
    else:
        out["vasopressor_continuation_hours"] = sum(hi-lo for lo,hi in merge(continued))/60
    return out


def first_actual(record, landmark, observed):
    """One positive per ICU episode (possibly reused across rolling windows)."""
    horizon=landmark+24*60
    upper=min(horizon,observed)
    if record is not None:
        occurred,available=record
        if occurred<=upper and occurred<observed:
            if available>upper:
                return nan
            if landmark<occurred:
                return 1.
    return 0. if observed>=horizon else nan
