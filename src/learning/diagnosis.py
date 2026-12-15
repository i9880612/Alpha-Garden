"""Diagnose the current shortfall and identify a fixed set of candidate transformations."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from generation.combo_enhancement import COMBO_ENHANCEMENT
from generation.decay_ladder import SIGNAL_DECAY_LADDER
from generation.internal_edits import INTERNAL_FIELD_REPLACEMENT, INTERNAL_OPERATOR_REPLACEMENT
from generation.polishing import POLISHING_FAMILIES
from generation.transformations import (
    COMPLEMENTARY_SIGNAL_REFRAME,
    DISTRIBUTION_STABILIZATION,
    GROUP_RELATIVE_REFRAME,
)

HIGH_TURNOVER = "high_turnover"
LOW_TURNOVER = "low_turnover"
LOW_RETURNS = "low_returns"
LOW_SHARPE = "low_sharpe"

# Above this the turnover term caps Fitness; the platform fails alphas above 70%.
HIGH_TURNOVER_LEVEL = 0.30
# Fitness treats any turnover below this as this, so cutting below it gains nothing.
FITNESS_TURNOVER_FLOOR = 0.125
# The platform fails alphas trading under 1% a day.
LOW_TURNOVER_LEVEL = 0.015
STRONG_SHARPE = 1.0
# Smoothing windows that cut turnover without washing out the signal: the first run's
# 22-250 day smoothing cut turnover 45% -> 16% but halved returns.
SHORT_SMOOTHING_WINDOW = 10
# One slot in this many ignores the prescription and keeps the usual rotation.
EXPLORATION_SLOT_EVERY = 5

# Only qualified parents get combo-enhancement leaves, so leading every prescription with
# it changes nothing elsewhere. It aims at the combined Sharpe rather than at one metric:
# every GOOD grade so far came from adding an independent signal, while small edits moved
# a qualified parent's Fitness by about 0.1 either way (10-21 runs: 0 grade gains in 40).
PRESCRIPTIONS = {
    # Lengthen its windows, or add decay a rung at a time. In the 2026-10-20 run the
    # short-term reversal parent lost Fitness to every smoothing (0/9) and decay rung
    # (0/4); the window keeps its place and the ladder stays as a probe for other kinds.
    HIGH_TURNOVER: (COMBO_ENHANCEMENT, *POLISHING_FAMILIES, SIGNAL_DECAY_LADDER),
    # Slow fundamental signals: compare within industries, reshape the ranking, try
    # sibling fields or add a companion. The same run: operator swaps 2/2, group-relative
    # 1/2, companions 3/22; taking the change of the ranking cured 1 of 21.
    LOW_TURNOVER: (COMBO_ENHANCEMENT, GROUP_RELATIVE_REFRAME, INTERNAL_OPERATOR_REPLACEMENT,
                   INTERNAL_FIELD_REPLACEMENT, COMPLEMENTARY_SIGNAL_REFRAME),
    # Good Sharpe, small edge: compare within industries, try sibling fields, add a signal.
    LOW_RETURNS: (COMBO_ENHANCEMENT, GROUP_RELATIVE_REFRAME, INTERNAL_FIELD_REPLACEMENT,
                  COMPLEMENTARY_SIGNAL_REFRAME),
    # Weak or noisy: compare within industries, try sibling fields, tame outliers.
    LOW_SHARPE: (COMBO_ENHANCEMENT, GROUP_RELATIVE_REFRAME, INTERNAL_FIELD_REPLACEMENT, DISTRIBUTION_STABILIZATION,
                 COMPLEMENTARY_SIGNAL_REFRAME),
}

PROBLEM_LABELS = {
    HIGH_TURNOVER: "换手偏高",
    LOW_TURNOVER: "换手过低",
    LOW_RETURNS: "收益偏低",
    LOW_SHARPE: "夏普不足",
}

_PERFORMANCE_CHECKS = frozenset({
    "LOW_SHARPE", "LOW_FITNESS", "HIGH_TURNOVER", "LOW_TURNOVER", "LOW_SUB_UNIVERSE_SHARPE",
    "CONCENTRATED_WEIGHT",
})


@dataclass(frozen=True, slots=True)
class ParentDiagnosis:
    problem: str
    families: tuple[str, ...]

    @property
    def label(self) -> str:
        return PROBLEM_LABELS[self.problem]


def diagnose_parent(
    *,
    sharpe: float | None,
    fitness: float | None,
    turnover: float | None,
    failed_checks: frozenset[str],
) -> ParentDiagnosis | None:
    """The metric holding the parent back; None only without metrics.

    A qualified parent (every performance check passed, as in quality optimization)
    is diagnosed too: its grade rises with the same metrics, so its weakest one is
    the target. For it, Fitness below Sharpe means sqrt(Returns / max(Turnover,
    0.125)) < 1, i.e. returns are the binding term. SC-only work ignores the
    prescription (see selection.allocations).
    """
    if sharpe is None or fitness is None or turnover is None:
        return None
    qualified = not failed_checks & _PERFORMANCE_CHECKS
    fitness_short = (abs(fitness) < abs(sharpe) if qualified
                     else abs(sharpe) >= STRONG_SHARPE and abs(fitness) < 1.0)
    if "HIGH_TURNOVER" in failed_checks or turnover > HIGH_TURNOVER_LEVEL:
        problem = HIGH_TURNOVER
    elif "LOW_TURNOVER" in failed_checks or turnover < LOW_TURNOVER_LEVEL:
        problem = LOW_TURNOVER
    elif fitness_short:
        # Above the 12.5% floor, cutting turnover raises Fitness as surely as raising
        # returns, and decay is the cheaper lever; below it only returns can help.
        problem = HIGH_TURNOVER if turnover > FITNESS_TURNOVER_FLOOR else LOW_RETURNS
    else:
        problem = LOW_SHARPE
    return ParentDiagnosis(problem, PRESCRIPTIONS[problem])


def follows_prescription(rotation_key: str, parent_task_id: str, slot: int) -> bool:
    """Deterministic: most slots follow the prescription, one in EXPLORATION_SLOT_EVERY not."""
    digest = sha256(f"{rotation_key}|{parent_task_id}|{slot}|prescription".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % EXPLORATION_SLOT_EVERY != 0
