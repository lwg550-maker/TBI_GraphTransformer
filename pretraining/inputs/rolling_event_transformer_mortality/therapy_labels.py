"""Reconstruct treatment labels from MIMIC-IV delivered-input segments."""
from dataclasses import dataclass
import math


SECONDS = 3600
HORIZON_S = 24 * SECONDS
EXTRACT_S = 624 * SECONDS
START_KEYS = {
    "transfusion": "transfusion_new_start",
    "vasopressor": "vasopressor_new_start",
    "osmotherapy": "osmotherapy_new_start",
}
DURATION_KEY = "vasopressor_continuation_hours"
TERMINAL = {"stopped", "finishedrunning"}
VALID_STATUS = TERMINAL | {"changed", "paused"}
NON_DELIVERY = {"rewritten", "flushed"}
STATUS_ALIASES = {"changedose/rate": "changed", "bolus": "finishedrunning"}
NAN = float("nan")


@dataclass(frozen=True, slots=True)
class Segment:
    start: float
    end: float
    recorded: float
    status: str
    order: object
    continuous: bool

    def active(self, clock):
        return self.start <= clock < self.end


@dataclass(frozen=True, slots=True)
class Course:
    family: str
    agent: str
    link: object
    rows: tuple[Segment, ...]
    confirmed_onset: bool
    onset_recorded: float

    @property
    def first(self):
        return self.rows[0].start


@dataclass(frozen=True, slots=True)
class Unresolved:
    family: str
    agent: str
    link: object
    start: float | None
    end: float | None

    def could_start(self, clock, horizon, observed):
        if self.start is None:
            return self.end is None or self.end > clock
        return inside(self.start, clock, horizon, observed)

    def could_be_active(self, clock):
        return ((self.start is None or self.start <= clock) and
                (self.end is None or self.end > clock))


def inside(when, clock, horizon, observed):
    return clock < when <= horizon and when < observed


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def order_key(value):
    return value if value not in (None, "", 0, -1) else None


def linked_courses(family, agent, link, segments):
    """Titration and pauses retain a link; explicit cessation can split it."""
    segments = sorted(set(segments), key=lambda r: (r.start, r.end, r.recorded, r.status, str(r.order)))
    runs = []
    active = []
    latest_end = -math.inf
    stopped = False
    for row in segments:
        if active and stopped and row.start >= latest_end:
            runs.append(active)
            active, stopped = [], False
        if not active or row.end > latest_end:
            latest_end, stopped = row.end, row.status == "stopped"
        elif row.end == latest_end:
            stopped |= row.status == "stopped"
        active.append(row)
    if active:
        runs.append(active)
    for index, rows in enumerate(runs):
        first = rows[0].start
        beginnings = [row.recorded for row in rows if row.start == first and
                      (index > 0 or row.order == link)]
        if index > 0:
            prior_end = max(row.end for row in runs[index - 1])
            stops = [r.recorded for r in runs[index - 1] if r.end == prior_end and r.status == "stopped"]
            beginnings = [max(min(beginnings), min(stops))]
        yield Course(family, agent, link, tuple(rows), bool(beginnings), min(beginnings, default=math.inf))


def possible_predecessors(courses):
    """Different order IDs alone cannot prove a new episode across a bag change."""
    same_agent = {}
    for index, course in enumerate(courses):
        same_agent.setdefault((course.family, course.agent), []).append(index)
    bounds = [max(row.end for row in course.rows) for course in courses]
    links = [set() for _ in courses]
    for indices in same_agent.values():
        ordered = sorted(indices, key=lambda i: courses[i].first)
        for position, current in enumerate(ordered):
            onset = courses[current].first
            for earlier in ordered[:position]:
                prior = courses[earlier]
                if prior.first >= onset or bounds[earlier] < onset or prior.link == courses[current].link:
                    continue
                if any(row.active(onset) or (row.end == onset and row.status != "stopped")
                       for row in prior.rows):
                    links[current].add(earlier)
    return tuple(frozenset(row) for row in links)


def build_courses(rows, stats=None):
    """Build the timeline for one ICU stay without using derived event tokens."""
    groups, unknown = {}, []
    for row in rows:
        family, agent = row["family"], row["agent"]
        if family not in START_KEYS or not agent:
            raise ValueError("Unmapped treatment row")
        raw_status = str(row["status"] or "").strip().casefold()
        status = STATUS_ALIASES.get(raw_status, raw_status)
        if status in NON_DELIVERY:
            continue
        start, end, recorded = (finite(row[key]) for key in ("start_s", "end_s", "recorded_s"))
        amount, rate = (finite(row[key]) for key in ("amount", "rate"))
        amounts = [value for value in (amount, rate) if value is not None]
        if amounts and not any(value > 0 for value in amounts):
            continue
        order, link = order_key(row["order_id"]), order_key(row["link_order_id"])
        if (not amounts or link is None or status not in VALID_STATUS or start is None or
                end is None or end < start or recorded is None):
            possible_end = end if start is None or end is None or end >= start else None
            unknown.append(Unresolved(family, agent, link, start, possible_end))
            if stats is not None:
                stats["ambiguous_raw_rows_" + family] += 1
            continue
        category = str(row.get("category") or "").strip().casefold()
        continuous = raw_status != "bolus" and category not in {"bolus", "drug push"}
        groups.setdefault((family, agent, link), []).append(Segment(start, end, recorded, status, order, continuous))
    courses = tuple(course for (family, agent, link), segments in groups.items()
                    for course in linked_courses(family, agent, link, segments))
    predecessors = possible_predecessors(courses)
    if stats is not None:
        stats["ambiguous_cross_link_courses"] += sum(bool(links) for links in predecessors)
    return CourseTimeline(courses, tuple(unknown), predecessors)


def union_hours(intervals):
    total, right = 0.0, -math.inf
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, right))
        right = max(end, right)
    return total / SECONDS


@dataclass(frozen=True, slots=True)
class CourseTimeline:
    courses: tuple[Course, ...]
    unknown: tuple[Unresolved, ...]
    predecessors: tuple[frozenset, ...]

    def onset(self, family, clock, horizon, observed, upper):
        ambiguous = any(row.family == family and row.could_start(clock, horizon, observed)
                        for row in self.unknown)
        for index, course in enumerate(self.courses):
            if course.family != family or not inside(course.first, clock, horizon, observed):
                continue
            if course.confirmed_onset and course.onset_recorded <= upper and not self.predecessors[index]:
                return 1.0, None
            ambiguous = True
        if ambiguous:
            return NAN, "ambiguous_" + START_KEYS[family]
        if observed < horizon:
            return NAN, "short_" + START_KEYS[family]
        return 0.0, None

    def continuation(self, clock, horizon, observed, upper):
        pressors = [(i, c) for i, c in enumerate(self.courses) if c.family == "vasopressor"]
        ambiguous = [r for r in self.unknown if r.family == "vasopressor"]
        if any(row.could_be_active(clock) for row in ambiguous):
            return NAN, "ambiguous_active_vasopressor"
        active = []
        for index, course in pressors:
            at_landmark = [r for r in course.rows if r.continuous and r.active(clock)]
            if not at_landmark:
                continue
            if course.first == clock and (not course.confirmed_onset or self.predecessors[index]):
                return NAN, "ambiguous_active_vasopressor"
            if course.first < clock:
                active.append((index, course))
        if not active:
            return NAN, "no_vasopressor_at_landmark"
        # Course eligibility uses the landmark's information set. A visible
        # earlier segment can qualify its course even when a later titration
        # or the segment spanning the landmark was charted afterwards.
        active = [(i, course) for i, course in active if any(
            row.continuous and row.start <= clock and row.recorded <= clock for row in course.rows)]
        if not active:
            return NAN, "original_vasopressor_not_visible_at_landmark"
        agents = {c.agent for _, c in active}
        if any(row.agent in agents and (row.start is None or row.start < upper)
               and (row.end is None or row.end > clock) for row in ambiguous):
            return NAN, "ambiguous_continuing_vasopressor"

        intervals = []
        for _, course in active:
            relevant = [row for row in course.rows if row.continuous and row.start < upper and row.end > clock]
            if any(row.recorded > upper for row in relevant):
                return NAN, "delayed_continuing_vasopressor"
            if observed < horizon:
                end = max(row.end for row in relevant)
                if end > observed or not any(
                        row.end == end and (row.status == "stopped" or
                                            (end < observed and row.status in TERMINAL)) for row in relevant):
                    return NAN, "censored_continuing_vasopressor"
            intervals.extend((max(clock, row.start), min(upper, row.end)) for row in relevant)
        hours = union_hours(intervals)
        active_ids = {index for index, _ in active}
        possible = set(active_ids)
        alternative = []
        for index, course in sorted(pressors, key=lambda r: r[1].first):
            if index not in active_ids and self.predecessors[index] & possible:
                possible.add(index)
                alternative.extend((max(clock, row.start), min(upper, row.end))
                                   for row in course.rows if row.continuous and row.start < upper and row.end > clock)
        if alternative and union_hours(intervals + alternative) > hours:
            return NAN, "ambiguous_cross_link_continuation_vasopressor"
        return hours, None

    def labels(self, hour, observed_s, stats=None):
        clock = hour * SECONDS
        horizon = clock + HORIZON_S
        if not math.isfinite(observed_s) or not 0 <= clock < observed_s or horizon > EXTRACT_S:
            raise ValueError("Ineligible treatment target window")
        upper = min(horizon, observed_s)
        pairs = {key: self.onset(family, clock, horizon, observed_s, upper)
                 for family, key in START_KEYS.items()}
        pairs[DURATION_KEY] = self.continuation(clock, horizon, observed_s, upper)
        if stats is not None:
            for _, reason in pairs.values():
                if reason is not None:
                    stats[reason] += 1
        return {key: value for key, (value, _) in pairs.items()}
