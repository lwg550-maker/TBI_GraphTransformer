from dataclasses import dataclass

def clean(value):
    return (value or "").strip().casefold()

@dataclass(frozen=True)
class Interval:
    row: dict
    role: str
    start: int
    end: int

    def covers(self, time):
        return self.start <= time < self.end

@dataclass(frozen=True)
class HospitalOutcome:
    state: str
    death_proxy: int | None = None
    proxy_source: str | None = None

def merged_episode(monitored, anchor, admission_boundary):
    """Use recorded unit intervals and the confirmed three-hour return rule."""
    members = [anchor]
    gaps = []
    # Preserve the source exit clock for a stay that began before the boundary.
    finish = anchor.end
    eligible = [s for s in monitored if s.start >= anchor.start and s != anchor]
    for current in eligible:
        if admission_boundary is not None and current.start >= admission_boundary:
            break
        if current.start > finish:
            previous_physical_exit = max(s.end for s in members if s.role == "icu_proxy")
            # A short unrecorded interval is bridgeable only if an ICU return is documented.
            next_icu = next((s for s in eligible if s.role == "icu_proxy" and s.start >= current.start), None)
            if (next_icu is None or next_icu.start - previous_physical_exit > 180
                    or admission_boundary is not None and next_icu.start >= admission_boundary):
                break
            gaps.append((finish, current.start))
        members.append(current)
        finish = max(finish, current.end)
        if clean(current.row["unitdischargestatus"]) == "expired":
            break
    return members, finish, gaps

def qualifies(landmark, covered, finish, discharge, outcome, uncertain):
    if discharge is None or discharge == landmark:
        return "not_confirmed_in_hospital", None
    if discharge < landmark:
        if finish <= landmark:
            return "not_confirmed_in_hospital", None
        if outcome.state != "alive":
            return "crosses_landmark_without_surviving_discharge", None
        if landmark - discharge >= finish - landmark:
            return "crosses_landmark_earlier_time_not_closer", None
        clock_rule = "surviving_discharge_conflict"
    else:
        clock_rule = None
    if finish <= landmark:
        return "episode_ended", None
    if outcome.death_proxy is not None and outcome.death_proxy <= landmark:
        return "proxy_death_by_landmark", None
    at_landmark = [x for x in covered if x.covers(landmark)]
    if not at_landmark or any(s.covers(landmark) for s in uncertain):
        return "no_confirmed_monitored_location", None
    if outcome.state == "alive":
        return "included", clock_rule
    if outcome.state == "expired" and outcome.death_proxy is not None and outcome.death_proxy > landmark:
        return "included", "death_proxy_after_landmark"
    # A documented live departure from the unit after the landmark corroborates
    # survival at that landmark. The final hospital outcome may remain unknown.
    if any(clean(s.row["unitdischargestatus"]) == "alive" and s.end <= discharge for s in at_landmark):
        return "included", "documented_live_unit_discharge"
    return "survival_uncertain", None
