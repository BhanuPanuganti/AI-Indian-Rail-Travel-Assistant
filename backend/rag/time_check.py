"""Compare the user's time before departure with the limits in the rules.

The backup LLM sometimes reads "up to four hours before departure" as covering
3 hours before. Doing the comparison here removes that arithmetic from the LLM.
"""

import re

_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "eight": 8, "ten": 10, "twelve": 12, "twenty-four": 24, "forty-eight": 48,
    "seventy-two": 72,
}
# Longest first, so "twenty-four" is not read as "four".
_WORD = "|".join(sorted(_WORDS, key=len, reverse=True))
_NUMBER = rf"(?<![\w.-])(\d+(?:\.\d+)?|{_WORD})"
_UNIT = r"(minute|min|hour|hr|day)s?"
_HOURS_PER_UNIT = {"minute": 1 / 60, "min": 1 / 60, "hour": 1, "hr": 1, "day": 24}

_BEFORE_DEPARTURE = re.compile(rf"{_NUMBER}\s*{_UNIT}\s+(?:before|prior|ahead|early)\b")
_LEAVES_IN = re.compile(rf"\b(?:leaves?|leaving|departs?|departing|departure)\b(?: is)? in {_NUMBER}\s*{_UNIT}\b")
# "more than 48 hours", "between 48 and 12 hours": a range, not one value.
_PART_OF_RANGE = re.compile(r"(?:than|least|most|within|over|under|up to|and|to|-)\s*$")

_HOURS = rf"{_NUMBER}(?:\s*\(\d+\))?\s*hours?\b(?:\s*\(\d+\))?"
_LIMIT = re.compile(_HOURS)
# "between forty-eight hours (48) and up to twelve (12) hours"
_RANGE = re.compile(rf"{_HOURS}\s+and\s+(?:up\s?to\s+)?{_HOURS}")


def _normalise(text: str) -> str:
    text = re.sub(r"\s+", " ", text.lower())
    return re.sub(r"\b(twenty|forty|seventy)\s*-?\s*(two|four|eight)\b", r"\1-\2", text)


def _to_number(value: str) -> float:
    return float(_WORDS.get(value, 0) or value)


def hours_before_departure(question: str) -> float | None:
    """The single time before departure the question states, in hours."""

    text = _normalise(question)
    match = _BEFORE_DEPARTURE.search(text) or _LEAVES_IN.search(text)
    if not match or _PART_OF_RANGE.search(text[: match.start()]):
        return None
    return _to_number(match[1]) * _HOURS_PER_UNIT[match[2]]


def time_check(question: str, passages: list[str]) -> str:
    """Prompt text comparing the question's time with every limit in the passages."""

    hours = hours_before_departure(question)
    if hours is None:
        return ""

    limits = {_to_number(m[1]) for p in passages for m in _LIMIT.finditer(_normalise(p))}
    lines = []
    for limit in sorted((n for n in limits if n > 0), reverse=True):
        if hours < limit:
            lines.append(
                f"- {hours:g} hours is LESS than {limit:g} hours before departure: "
                f'a deadline of "up to {limit:g} hours before" has already passed'
            )
        else:
            relation = "MORE than" if hours > limit else "exactly"
            lines.append(f"- {hours:g} hours is {relation} {limit:g} hours before departure")

    if not lines:
        return ""

    ranges = {
        (_to_number(m[1]), _to_number(m[2])) for p in passages for m in _RANGE.finditer(_normalise(p))
    }
    for start, end in sorted(ranges, reverse=True):
        if start <= end:
            continue
        verdict = "APPLIES" if end <= hours <= start else "does NOT apply"
        lines.append(f"- The range from {start:g} hours up to {end:g} hours before departure {verdict}")

    return "CALCULATED TIME CHECK (correct, use it to pick the range):\n" + "\n".join(lines) + "\n"
