"""Financial claims contain economic terms only. Formula inputs are resolved locally."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import unicodedata

from generation.concepts import ALIASES, GLOSSARY


@dataclass(frozen=True, slots=True)
class Condition:
    concept: str
    horizon: int
    state: str
    effect: str


@dataclass(frozen=True, slots=True)
class Claim:
    concept: str
    behavior: str
    horizon: int
    reference: str
    direction: str
    forecast: int
    condition: Condition | None


@dataclass(frozen=True, slots=True)
class FinancialLogic:
    template_id: str
    family: str
    name: str
    hypothesis: str
    claim: Claim | None = None


BEHAVIORS = ("level", "change", "return", "abnormal_level", "volatility")
REFERENCES = ("cross_section", "industry", "subindustry")
EFFECTS = ("strengthen", "weaken", "require", "reverse")


def _text(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("console_logic_invalid")
    return value.strip()


def _concept(value):
    term = unicodedata.normalize("NFKC", _text(value, 1200))
    return ALIASES.get(term, ALIASES.get(term.upper(), term))


def _days(value, *, optional=False):
    if type(value) is not int or not (0 if optional else 1) <= value <= 2500:
        raise ValueError("console_logic_horizon")
    return value


def parse_logic(data: dict) -> FinancialLogic:
    """The forecast describes the outcome, never an input window."""
    if not isinstance(data, dict) or set(data) != {"name", "hypothesis", "claim"}:
        raise ValueError("console_logic_invalid")
    raw = data["claim"]
    if not isinstance(raw, dict) or set(raw) != set(Claim.__annotations__):
        raise ValueError("console_logic_invalid")
    behavior = raw["behavior"]
    if (behavior not in BEHAVIORS or raw["reference"] not in REFERENCES
            or raw["direction"] not in ("positive", "negative")):
        raise ValueError("console_logic_invalid")
    cond = raw["condition"]
    condition = None
    if cond is not None:
        if (not isinstance(cond, dict) or set(cond) != set(Condition.__annotations__)
                or cond["effect"] not in EFFECTS or cond["state"] not in ("high", "low")):
            raise ValueError("console_logic_invalid")
        condition = Condition(_concept(cond["concept"]), _days(cond["horizon"], optional=True),
                              cond["state"], cond["effect"])
        if condition.horizon == 1:
            raise ValueError("console_logic_horizon")
    concept = _concept(raw["concept"])
    horizon = _days(raw["horizon"], optional=True)
    if ((behavior == "level" and horizon) or (behavior in ("volatility", "abnormal_level") and horizon == 1)):
        raise ValueError("console_logic_horizon")
    claim = Claim(concept, behavior, horizon, raw["reference"], raw["direction"],
                  _days(raw["forecast"], optional=True), condition)
    # Only a normalized economic claim determines identity, not its title or a formula.
    identity = json.dumps(asdict(claim), sort_keys=True, ensure_ascii=False).casefold()
    key = "logic_" + sha256(identity.encode()).hexdigest()[:24]
    family = GLOSSARY[concept][0] if concept in GLOSSARY else "alternative"
    return FinancialLogic(key, family, _text(data["name"], 80), _text(data["hypothesis"], 600), claim)
