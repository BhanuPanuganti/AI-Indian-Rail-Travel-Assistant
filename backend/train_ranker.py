from typing import Any


VALID_PREFERENCES = ("balanced", "fastest", "shortest_distance", "earliest")

_PREFERENCE_ALIASES = {
    "fast": "fastest",
    "quickest": "fastest",
    "shortest": "shortest_distance",
    "distance": "shortest_distance",
    "early": "earliest",
    "earliest_departure": "earliest",
}

_INF = float("inf")

# "Balanced" ranking. With these values, avoiding one boarding or arrival
# between midnight and 5 am is worth a journey about 12% longer.
DURATION_WEIGHT = 0.8
DISTANCE_WEIGHT = 0.2
NIGHT_PENALTY = 0.1


def normalize_preference(preference: str | None) -> str:
    """Map free-form preference text to one of VALID_PREFERENCES."""

    if not preference:
        return "balanced"

    value = preference.strip().lower().replace(" ", "_").replace("-", "_")
    value = _PREFERENCE_ALIASES.get(value, value)

    return value if value in VALID_PREFERENCES else "balanced"


def _num(value) -> float:
    return _INF if value is None else value


def _inconvenient(time_value: str | None) -> bool:
    """True for a departure or arrival between midnight and 5 am."""
    return bool(time_value) and "00:00" <= time_value[:5] < "05:00"


def _balanced_scores(trains: list[dict]) -> list[float]:
    """
    Cost per train for the "balanced" preference (lower is better).

    Duration and distance are measured relative to the best train on the
    route, so 1.0 means "as good as it gets" and 1.2 means 20% worse. Boarding
    or getting off in the middle of the night adds a fixed penalty each.
    """

    def best(key: str) -> float | None:
        return min((t[key] for t in trains if t.get(key)), default=None)

    best_duration, best_distance = best("duration_minutes"), best("distance_km")

    scores = []
    for train in trains:
        duration, distance = train.get("duration_minutes"), train.get("distance_km")
        if duration is None:
            scores.append(_INF)
            continue
        # An unknown distance counts as neutral rather than as a fault.
        distance_ratio = distance / best_distance if distance and best_distance else 1.0
        duration_ratio = duration / best_duration if best_duration else 1.0
        scores.append(
            DURATION_WEIGHT * duration_ratio
            + DISTANCE_WEIGHT * distance_ratio
            + NIGHT_PENALTY * _inconvenient(train.get("departure_time"))
            + NIGHT_PENALTY * _inconvenient(train.get("arrival_time"))
        )
    return scores


def rank_trains(
    trains: list[dict],
    preference: str = "balanced",
) -> dict[str, Any]:

    preference = normalize_preference(preference)

    if not trains:
        return {
            "trains": [],
            "recommended_train": None,
            "reason": "No trains found.",
            "ranking_preference": preference,
        }

    # Trains whose duration could not be computed are kept, but they sort
    # after trains with known values.
    ranked = list(trains)

    if preference == "fastest":
        ranked.sort(key=lambda t: _num(t.get("duration_minutes")))
        reason = "Fastest option."
    elif preference == "shortest_distance":
        ranked.sort(key=lambda t: _num(t.get("distance_km")))
        reason = "Shortest distance option."
    elif preference == "earliest":
        ranked.sort(key=lambda t: t.get("departure_time") or "99:99:99")
        reason = "Earliest departure."
    else:
        scores = _balanced_scores(ranked)
        order = sorted(
            range(len(ranked)),
            key=lambda i: (scores[i], _num(ranked[i].get("duration_minutes"))),
        )
        ranked = [ranked[i] for i in order]
        reason = (
            "Best overall: weighs journey time, distance and avoiding "
            "departures or arrivals between midnight and 5 am."
        )

    return {
        "trains": ranked,
        "recommended_train": ranked[0],
        "reason": reason,
        "ranking_preference": preference,
    }
