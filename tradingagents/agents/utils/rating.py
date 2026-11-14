"""Shared 5-tier rating vocabulary and a deterministic heuristic parser.

The same five-tier scale (Buy, Overweight, Hold, Underweight, Sell) is used by:
- The Research Manager (investment plan recommendation)
- The Portfolio Manager (final position decision)
- The signal processor (rating extracted for downstream consumers)
- The memory log (rating tag stored alongside each decision entry)

Centralising it here avoids drift between those call sites.
"""

from __future__ import annotations

import re
from typing import Tuple


# Canonical, ordered 5-tier scale (most bullish to most bearish).
RATINGS_5_TIER: Tuple[str, ...] = (
    "Buy", "Overweight", "Hold", "Underweight", "Sell",
)

_RATING_SET = {r.lower() for r in RATINGS_5_TIER}

# Matches "Rating: X" / "rating - X" / "Rating: **X**" — tolerates markdown
# bold wrappers and either a colon or hyphen separator.
_RATING_LABEL_RE = re.compile(r"rating.*?[:\-][\s*]*(\w+)", re.IGNORECASE)


def explicit_decisions(text: str) -> list[tuple[str, str]]:
    """Read labeled decisions, never infer an action from narrative mentions."""
    normalized = re.sub(r'[*`]', '', text)
    return [(label.lower(), action.capitalize()) for label, action in re.findall(
        r'\b(FINAL TRADING DECISION|FINAL DECISION|FINAL TRANSACTION PROPOSAL|'
        r'DECISION RATING|RATING|ACTION|RECOMMENDATION)\s*[:\-]\s*'
        r'(Buy|Hold|Sell|Overweight|Underweight)\b', normalized, re.I)]


def primary_decisions(text: str) -> list[str]:
    """Prefer the final decision over quoted upstream recommendations."""
    decisions = explicit_decisions(text)
    for labels in (
        {'final decision', 'final trading decision', 'decision rating'},
        {'rating'}, {'final transaction proposal'}, {'action'}, {'recommendation'},
    ):
        actions = [action for label, action in decisions if label in labels]
        if actions:
            return actions
    return []


def parse_rating(text: str, default: str = "Hold") -> str:
    """Heuristically extract a 5-tier rating from prose text.

    Two-pass strategy:
    1. Look for an explicit "Rating: X" label (tolerant of markdown bold).
    2. Fall back to the first 5-tier rating word found anywhere in the text.

    Returns a Title-cased rating string, or ``default`` if no rating word appears.
    """
    decisions = primary_decisions(text)
    if decisions:
        return decisions[-1]
    for line in text.splitlines():
        m = _RATING_LABEL_RE.search(line)
        if m and m.group(1).lower() in _RATING_SET:
            return m.group(1).capitalize()

    for line in text.splitlines():
        for word in line.lower().split():
            clean = word.strip("*:.,")
            if clean in _RATING_SET:
                return clean.capitalize()

    return default
