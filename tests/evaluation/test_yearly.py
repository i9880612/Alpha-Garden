from __future__ import annotations

import math
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from evaluation.yearly import assess_yearly_stability
from persistence.backtests import BacktestYearlyStatRecord


def _stat(year: int, sharpe: float | None, *, stage: str = "IS") -> BacktestYearlyStatRecord:
    return BacktestYearlyStatRecord(
        task_id="task-1",
        year=year,
        pnl=100_000.0,
        book_size=20_000_000.0,
        long_count=100,
        short_count=100,
        turnover=0.12,
        sharpe=sharpe,
        returns=0.08,
        drawdown=0.04,
        margin=0.001,
        fitness=1.5,
        stage=stage,
    )


def test_missing_or_incomplete_is_years_returns_none():
    assert assess_yearly_stability(None, overall_sharpe=1.5) is None
    assert assess_yearly_stability((), overall_sharpe=1.5) is None
    assert assess_yearly_stability(
        (_stat(2020, 1.2), _stat(2021, 1.3), _stat(2022, 1.4)),
        overall_sharpe=1.3,
    ) is None
    # Non-IS rows and None sharpes do not count toward MIN_STABILITY_YEARS (4).
    assert assess_yearly_stability(
        (
            _stat(2019, 1.1, stage="OS"),
            _stat(2020, 1.2),
            _stat(2021, 1.3),
            _stat(2022, None),
            _stat(2023, 1.4),
        ),
        overall_sharpe=1.3,
    ) is None


def test_unavailable_overall_sharpe_cannot_establish_stability():
    for overall in (None, 0, False, math.nan, math.inf):
        stable_years = tuple(_stat(year, 1.1) for year in range(2020, 2024))
        unknown = assess_yearly_stability(stable_years, overall_sharpe=overall)
        assert unknown is not None
        assert unknown.companion_stable is None and unknown.submission_stable is None
        reversal = assess_yearly_stability((*stable_years, _stat(2024, -0.2)), overall_sharpe=overall)
        assert reversal.companion_stable is False and reversal.submission_stable is False


def test_healthy_five_year_profile_passes_both_companion_and_submission():
    stats = tuple(_stat(year, value) for year, value in (
        (2019, 1.4), (2020, 1.6), (2021, 1.1), (2022, 1.5), (2023, 1.3),
    ))
    stability = assess_yearly_stability(stats, overall_sharpe=1.4)
    assert stability is not None
    assert stability.year_count == 5
    assert stability.non_positive_years == 0
    assert math.isclose(stability.recent_signed_sharpe, 1.4)
    assert math.isclose(stability.recent_sharpe_ratio, 1.0)
    assert stability.companion_stable
    assert stability.submission_stable


def test_negative_overall_sharpe_flips_yearly_direction():
    stats = tuple(_stat(year, value) for year, value in (
        (2019, -1.2), (2020, -1.4), (2021, -0.9), (2022, -1.3), (2023, -1.1),
    ))
    stability = assess_yearly_stability(stats, overall_sharpe=-1.2)
    assert stability is not None
    assert stability.non_positive_years == 0
    assert math.isclose(stability.min_signed_sharpe, 0.9)
    assert stability.companion_stable
    assert stability.submission_stable


def test_positive_recent_average_does_not_mask_one_non_positive_year():
    for pair in ((2.0, -0.4), (0.0, 2.0)):
        stability = assess_yearly_stability(
            tuple(_stat(2019 + i, value) for i, value in enumerate((1.5, 1.5, 1.5, *pair))),
            overall_sharpe=1.5,
        )
        assert stability.recent_sharpe_ratio > 0.30
        assert not stability.companion_stable and not stability.submission_stable


def test_rejects_recent_reversal_majority_non_positive_and_decay_thresholds():
    # Recent two years average <= 0.
    recent_dead = assess_yearly_stability(
        (_stat(2019, 2.2), _stat(2020, 2.0), _stat(2021, 1.5), _stat(2022, -0.2), _stat(2023, 0.1)),
        overall_sharpe=1.1,
    )
    assert recent_dead is not None and not recent_dead.companion_stable and not recent_dead.submission_stable

    # Half or more of IS years non-positive (3/5), even if recent 2 years recovered slightly.
    mostly_flat = assess_yearly_stability(
        (_stat(2019, 2.8), _stat(2020, -0.1), _stat(2021, -0.2), _stat(2022, 0.0), _stat(2023, 1.0)),
        overall_sharpe=0.9,
    )
    assert mostly_flat is not None and not mostly_flat.companion_stable and not mostly_flat.submission_stable

    # Ratio between 0.25 and 0.30: companion allows (0.275 >= 0.25), submission flags (0.275 < 0.30).
    borderline = assess_yearly_stability(
        (_stat(2019, 2.0), _stat(2020, 2.0), _stat(2021, 1.8), _stat(2022, 0.5), _stat(2023, 0.6)),
        overall_sharpe=2.0,
    )
    assert borderline is not None
    assert math.isclose(borderline.recent_sharpe_ratio, 0.275)
    assert borderline.companion_stable
    assert not borderline.submission_stable

    # Severe decay below 0.25 fails both.
    severe = assess_yearly_stability(
        (_stat(2019, 2.5), _stat(2020, 2.4), _stat(2021, 2.2), _stat(2022, 0.2), _stat(2023, 0.4)),
        overall_sharpe=2.0,
    )
    assert severe is not None and not severe.companion_stable and not severe.submission_stable
