"""Retained window target calculations, training moments, and label coverage."""
import numpy as np

from dataset import HORIZON_H, SECONDS


class Moments:
    def __init__(self, names):
        self.names = names
        self.stats = np.zeros((len(names), 3), np.float64)

    def add_column(self, idx, values):
        values = values[np.isfinite(values)].astype(np.float64, copy=False)
        if not len(values):
            return
        n0, m0, ss0 = self.stats[idx]
        n = n0 + len(values)
        m1 = values.mean()
        shift = m1 - m0
        self.stats[idx] = (n, m0 + shift * len(values) / n,
                           ss0 + np.square(values - m1).sum() + shift * shift * (n0 * len(values)) / n)

    def result(self):
        return {name: [int(n), float(mean), max(float(np.sqrt(ss / n)), 1e-6)]
                for name, (n, mean, ss) in zip(self.names, self.stats, strict=True) if n}


class Labels:
    """Finite numbers encode present targets. NaN independently masks a target."""

    def __init__(self, specs, vocabulary):
        self.specs = specs
        self.index = {name: i for i, name in enumerate(vocabulary)}
        self.size = len(vocabulary)
        self.binary = [i for i, s in enumerate(specs) if s.family in ("occurrence", "mortality")]
        self.death = [i for i, s in enumerate(specs) if s.family == "mortality"]
        if len(self.death) != 1:
            raise ValueError("Expected one hospital-mortality target")
        self.death = self.death[0]
        self.occurrence = [(i, tuple(self.index[c] for c in s.concepts)) for i, s in enumerate(specs)
                           if s.family == "occurrence"]
        self.numeric, self.therapy = {}, []
        self.treatment = np.zeros(self.size, dtype=bool)
        for i, s in enumerate(specs):
            if s.family == "treatment":
                code = self.index[s.concepts[0]]
                self.therapy.append((i, code, s))
                self.treatment[code] = True
            elif s.family in ("physiology", "ratio"):
                code = self.index[s.concepts[0]]
                self.numeric.setdefault(code, []).append((i, s))

    def sample(self, t, a, c, v, end, hour, death):
        clock = hour * SECONDS
        horizon = clock + HORIZON_H * SECONDS
        upper = min(horizon, end)
        full = end >= horizon
        first, last = t.searchsorted((clock, upper), side="right")
        eligible = (a[first:last] <= upper) & (t[first:last] < end)
        selected = np.flatnonzero(eligible) + first
        out = np.full(len(self.specs), np.nan, dtype=np.float32)
        out[self.death] = death
        present = np.bincount(c[selected], minlength=self.size).astype(bool, copy=False)
        for i, codes in self.occurrence:
            if any(present[code] for code in codes):
                out[i] = 1.0
            elif full:
                out[i] = 0.0
        finite = selected[np.isfinite(v[selected])]
        for i, code, spec in self.therapy:
            if spec.requires_full_window and not full:
                continue
            readings = finite[(c[finite] == code) & (v[finite] > 0)]
            if len(readings) < spec.min_count:
                continue
            if spec.aggregate == "max":
                out[i] = v[readings].max()
            elif spec.aggregate == "sum":
                # Concurrent distinct treatment records can share the same code
                # and occurrence time, especially after a product group mapping.
                distinct = np.unique(np.rec.fromarrays((t[readings], a[readings], v[readings]), names="t,a,v"))
                out[i] = distinct["v"].sum(dtype=np.float64)
            else:
                raise ValueError(f"Unknown therapy aggregate {spec.aggregate}")
        numeric = finite[~self.treatment[c[finite]]]
        if not len(numeric):
            return out
        order = numeric[np.lexsort((a[numeric], t[numeric], c[numeric]))]
        codes, times, clocks, values = c[order], t[order], a[order], v[order]
        # Reject conflicting measurements at the same two clocks, then use the
        # latest admissible recorded value once per concept and occurrence time.
        changes = (codes[1:] != codes[:-1]) | (times[1:] != times[:-1]) | (clocks[1:] != clocks[:-1])
        groups = np.r_[0, np.flatnonzero(changes) + 1]
        good = np.minimum.reduceat(values, groups) == np.maximum.reduceat(values, groups)
        canonical = groups[good]
        codes, times, values = codes[canonical], times[canonical], values[canonical]
        if not len(codes):
            return out
        prefer = np.r_[(codes[:-1] != codes[1:]) | (times[:-1] != times[1:]), True]
        codes, times, values = codes[prefer], times[prefer], values[prefer]
        starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
        for left, right in zip(starts, np.r_[starts[1:], len(codes)], strict=True):
            specs = self.numeric.get(int(codes[left]))
            if specs is None:
                continue
            measurements = values[left:right]
            for index, spec in specs:
                if (spec.requires_full_window and not full) or len(measurements) < spec.min_count:
                    continue
                if spec.aggregate == "min":
                    out[index] = measurements.min()
                elif spec.aggregate == "max":
                    out[index] = measurements.max()
                elif spec.aggregate == "last":
                    tail = spec.tail_hours
                    if tail is None or times[right - 1] >= upper - tail * SECONDS:
                        out[index] = measurements[-1]
                elif spec.aggregate == "fraction":
                    abnormal = np.zeros(len(measurements), dtype=bool)
                    if spec.lower is not None:
                        abnormal |= measurements <= spec.lower
                    if spec.upper is not None:
                        abnormal |= measurements >= spec.upper
                    out[index] = abnormal.mean()
                else:
                    raise ValueError(f"Unknown aggregate {spec.aggregate}")
        return out


class Coverage:
    def __init__(self, targets):
        self.width = len(targets)
        self.total = self.retained = self.short = self.death_only = 0
        self.valid = np.zeros(self.width, np.int64)
        self.short_valid = self.valid.copy()
        self.positive = self.valid.copy()
        self.pupil = np.zeros(3, np.int64)
        self.pupil_short = self.pupil.copy()
        self.duration = []
        self.pupil_col = next(i for i, r in enumerate(targets) if r["key"] == "pupil_reactivity")
        self.duration_col = next(i for i, r in enumerate(targets) if r["key"] == "vasopressor_continuation_hours")
        self.death_col = next(i for i, r in enumerate(targets) if r["family"] == "mortality")

    def update(self, values, short):
        valid = np.isfinite(values)
        self.total += len(values)
        self.retained += int(valid.any(axis=1).sum())
        self.short += int(short.sum())
        self.death_only += int((valid[:, self.death_col] & (valid.sum(axis=1) == 1)).sum())
        self.valid += valid.sum(axis=0)
        self.short_valid += valid[short].sum(axis=0)
        self.positive += (values == 1).sum(axis=0)
        pupil = values[:, self.pupil_col]
        for cls in range(3):
            self.pupil[cls] += (pupil == cls).sum()
            self.pupil_short[cls] += (pupil[short] == cls).sum()
        if self.pupil_short[2]:
            raise ValueError("Pupil class 2 used outside complete windows")
        self.duration.append(values[valid[:, self.duration_col], self.duration_col])

    def summary(self):
        hours = np.concatenate(self.duration).astype(np.float64)
        n = len(hours)
        if n and (hours.min() < 0 or hours.max() > 24):
            raise ValueError("Vasopressor duration outside the prediction horizon")
        p = np.percentile(hours, (0, 25, 50, 75, 90, 95, 100)).tolist() if n else [None] * 7
        bins = np.histogram(hours, bins=(0, 1, 3, 6, 12, 18, 24))[0]
        return {"windows": self.total, "supervised_windows": self.retained, "short_windows": self.short,
                "death_only_windows": self.death_only,
                "pupil": {"class_counts_0_1_2": self.pupil.tolist(),
                          "short_class_counts_0_1_2": self.pupil_short.tolist(),
                          "masked": self.total - int(self.pupil.sum()),
                          "short_masked": self.short - int(self.pupil_short.sum())},
                "vasopressor_hours": {"valid": n, "masked": self.total - n,
                    "valid_short": int(self.short_valid[self.duration_col]), "exactly_24_hours": int((hours == 24).sum()),
                    **dict(zip(("min", "p25", "median", "p75", "p90", "p95", "max"), p, strict=True)),
                    "mean": float(hours.mean()) if n else None,
                    "histogram_edges_h": [0, 1, 3, 6, 12, 18, 24], "histogram_counts": bins.tolist()}}
