from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pytest

from learning.diagnosis import (
    EXPLORATION_SLOT_EVERY,
    HIGH_TURNOVER,
    LOW_RETURNS,
    LOW_SHARPE,
    LOW_TURNOVER,
    PRESCRIPTIONS,
    diagnose_parent,
    follows_prescription,
)


@pytest.mark.parametrize("metrics, failed, problem", [
    # Round-2 parents: vwap reversal S 1.36 F 0.75 T 52%; fnd6_drc/cap S 1.34 F 0.90 T 1%.
    ((1.36, 0.75, 0.52), {"LOW_FITNESS"}, HIGH_TURNOVER),
    ((1.0, 0.5, 0.20), {"HIGH_TURNOVER"}, HIGH_TURNOVER),
    ((1.34, 0.90, 0.01), {"LOW_FITNESS"}, LOW_TURNOVER),
    ((1.40, 0.80, 0.08), {"LOW_FITNESS"}, LOW_RETURNS),
    ((1.40, 0.80, 0.25), {"LOW_FITNESS"}, HIGH_TURNOVER),  # above the 12.5% Fitness floor
    ((-1.40, -0.80, 0.08), {"LOW_FITNESS"}, LOW_RETURNS),  # flipped parents count by size
    ((0.90, 0.60, 0.08), {"LOW_SHARPE", "LOW_FITNESS"}, LOW_SHARPE),
])
def test_parents_are_diagnosed_by_what_holds_fitness_back(metrics, failed, problem):
    sharpe, fitness, turnover = metrics
    diagnosis = diagnose_parent(sharpe=sharpe, fitness=fitness, turnover=turnover,
                                failed_checks=frozenset(failed))
    assert diagnosis.problem == problem
    assert diagnosis.families == PRESCRIPTIONS[problem] and diagnosis.label


def test_qualified_parents_are_diagnosed_by_their_weakest_metric():
    # Quality optimization: every check passed, the grade still rises with the metrics.
    def problem(sharpe, fitness, turnover, failed=()):
        return diagnose_parent(sharpe=sharpe, fitness=fitness, turnover=turnover,
                               failed_checks=frozenset(failed)).problem
    assert problem(1.8, 1.3, 0.45) == HIGH_TURNOVER
    assert problem(1.6, 1.2, 0.20) == HIGH_TURNOVER   # Fitness < Sharpe above the floor
    assert problem(1.6, 1.2, 0.10) == LOW_RETURNS     # below the floor only returns help
    assert problem(1.4, 1.7, 0.03) == LOW_SHARPE      # returns are ample; Sharpe is the edge
    assert problem(1.6, 1.2, 0.10, {"SELF_CORRELATION"}) == LOW_RETURNS
    assert diagnose_parent(sharpe=None, fitness=1.0, turnover=0.2,
                           failed_checks=frozenset({"LOW_SHARPE"})) is None


def test_a_fixed_share_of_slots_explores_beyond_the_prescription():
    follows = [follows_prescription("run|1", f"parent-{p}", slot)
               for p in range(40) for slot in range(10)]
    share = 1 - sum(follows) / len(follows)
    assert abs(share - 1 / EXPLORATION_SLOT_EVERY) < 0.06
    assert follows == [follows_prescription("run|1", f"parent-{p}", slot)
                       for p in range(40) for slot in range(10)]
