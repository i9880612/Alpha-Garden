"""Yearly IS backtest stability checks for companion screening and submission ordering."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from persistence.backtests import BacktestYearlyStatRecord


MIN_STABILITY_YEARS = 4
RECENT_WINDOW_YEARS = 2
MIN_COMPANION_RECENT_SHARPE_RATIO = 0.25
MIN_SUBMISSION_RECENT_SHARPE_RATIO = 0.30


@dataclass(frozen=True, slots=True)
class YearlyStability:
    year_count: int
    non_positive_years: int
    min_signed_sharpe: float
    recent_years_positive: bool
    recent_signed_sharpe: float
    recent_sharpe_ratio: float | None

    @property
    def companion_stable(self) -> bool:
        return (
            self.recent_years_positive
            and self.non_positive_years * 2 < self.year_count
            and (
                self.recent_sharpe_ratio is None
                or self.recent_sharpe_ratio >= MIN_COMPANION_RECENT_SHARPE_RATIO
            )
        )

    @property
    def submission_stable(self) -> bool:
        return (
            self.recent_years_positive
            and self.non_positive_years * 2 < self.year_count
            and (
                self.recent_sharpe_ratio is None
                or self.recent_sharpe_ratio >= MIN_SUBMISSION_RECENT_SHARPE_RATIO
            )
        )


def assess_yearly_stability(
    yearly_stats: Iterable[BacktestYearlyStatRecord] | None,
    *,
    overall_sharpe: float | None,
) -> YearlyStability | None:
    """Summarize IS yearly Sharpe stability; returns None when fewer than 4 valid years exist."""
    if yearly_stats is None:
        return None
    by_year: dict[int, float] = {}
    for record in yearly_stats:
        if (
            record.stage.strip().upper() == "IS"
            and not isinstance(record.sharpe, bool)
            and isinstance(record.sharpe, (int, float))
            and math.isfinite(record.sharpe)
        ):
            by_year[record.year] = float(record.sharpe)
    if len(by_year) < MIN_STABILITY_YEARS:
        return None

    ordered = [by_year[year] for year in sorted(by_year)]
    sign = (
        -1.0
        if (
            not isinstance(overall_sharpe, bool)
            and isinstance(overall_sharpe, (int, float))
            and math.isfinite(overall_sharpe)
            and overall_sharpe < 0
        )
        else 1.0
    )
    signed = [sign * value for value in ordered]
    non_positive = sum(1 for value in signed if value <= 0)
    min_signed = min(signed)
    recent_signed = sum(signed[-RECENT_WINDOW_YEARS:]) / RECENT_WINDOW_YEARS
    ratio = (
        recent_signed / abs(overall_sharpe)
        if (
            not isinstance(overall_sharpe, bool)
            and isinstance(overall_sharpe, (int, float))
            and math.isfinite(overall_sharpe)
            and overall_sharpe != 0
        )
        else None
    )
    return YearlyStability(
        year_count=len(signed),
        non_positive_years=non_positive,
        min_signed_sharpe=min_signed,
        recent_years_positive=all(value > 0 for value in signed[-RECENT_WINDOW_YEARS:]),
        recent_signed_sharpe=recent_signed,
        recent_sharpe_ratio=ratio,
    )
