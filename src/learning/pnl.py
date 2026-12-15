from __future__ import annotations

import bisect
import math
import statistics

try:
    from math import sumprod
except ImportError:  # Python 3.11
    def sumprod(first, second):
        return math.fsum(x * y for x, y in zip(first, second, strict=True))


# A pair's correlation depends only on the two stored curves, which never change once
# collected. Results for curves whose stored content is identified (content_hash) are
# kept for the life of the process, so a console view or planning cycle only computes
# pairs involving new curves. Bounded: cleared whole when it grows past the limit.
_PAIR_MEMO: dict = {}
_STANDARDIZED_MEMO: dict = {}
_MEMO_LIMIT = 2_000_000


def _remember(memo, key, value):
    if len(memo) >= _MEMO_LIMIT:
        memo.clear()
    memo[key] = value
    return value


class PnlCorrelations:
    """Prepare each curve once; reuse pair results of identified curves across decisions."""

    def __init__(self, series):
        self._points = {(row.account_scope, row.platform_alpha_id): row.points
                        for row in series if row.points is not None}
        self._identity = {
            (row.account_scope, row.platform_alpha_id):
                (row.account_scope, row.platform_alpha_id, row.content_hash, len(row.points))
            for row in series
            if row.points is not None and getattr(row, "content_hash", None) is not None}
        self._prepared = {}
        self._intervals = {}
        self._results = {}
        self._standardized = {}

    def _prepare(self, key):
        if key not in self._prepared:
            increments = pnl_increments(self._points[key])
            intervals = tuple(sorted(increments))
            # Equal calendars share an identity, avoiding repeated alignment work.
            intervals = self._intervals.setdefault(intervals, intervals)
            self._prepared[key] = (intervals, tuple(increments[k] for k in intervals), increments)
        return self._prepared[key]

    def correlation(self, first, second, *, minimum_intervals, calendar_years=None):
        if first not in self._points or second not in self._points:
            return None
        pair = (*sorted((first, second)), minimum_intervals, calendar_years)
        if pair in self._results:
            return self._results[pair]
        identities = (self._identity.get(first), self._identity.get(second))
        shared = None
        if None not in identities:
            shared = (*sorted(identities), minimum_intervals, calendar_years)
            if shared in _PAIR_MEMO:
                self._results[pair] = _PAIR_MEMO[shared]
                return self._results[pair]
        value = self._compute(first, second, pair, minimum_intervals, calendar_years)
        if shared is not None:
            _remember(_PAIR_MEMO, shared, value)
        return value

    def _compute(self, first, second, pair, minimum_intervals, calendar_years):
        if pair not in self._results:
            a, b = self._prepare(first), self._prepare(second)
            if a[0] is b[0]:
                # Shared calendar (most curves): standardize each curve once, then a
                # pair is one dot product instead of a full statistics.correlation.
                za = self._standardize(first, a, calendar_years)
                zb = self._standardize(second, b, calendar_years)
                if za is None or zb is None or len(za) < minimum_intervals:
                    self._results[pair] = None
                else:
                    dot = sumprod(za, zb)
                    value = max(-1.0, min(1.0, dot))
                    self._results[pair] = value if math.isfinite(value) else None
                return self._results[pair]
            intervals = tuple(sorted(a[2].keys() & b[2].keys()))
            x, y = tuple(a[2][k] for k in intervals), tuple(b[2][k] for k in intervals)
            if calendar_years is not None:
                start = _recent_calendar_start(intervals, calendar_years)
                x, y = x[start:], y[start:]
            self._results[pair] = _correlation(x, y, minimum_intervals)
        return self._results[pair]


    def _standardize(self, key, prepared, calendar_years):
        """Centered values scaled to unit length on the curve's own (shared) calendar."""
        identity = self._identity.get(key)
        if identity is not None and (identity, calendar_years) in _STANDARDIZED_MEMO:
            return _STANDARDIZED_MEMO[(identity, calendar_years)]
        cache_key = (key, calendar_years)
        if cache_key not in self._standardized:
            intervals, values = prepared[0], prepared[1]
            if calendar_years is not None:
                values = values[_recent_calendar_start(intervals, calendar_years):]
            standardized = None
            if len(values) >= 2:
                mean = math.fsum(values) / len(values)
                centered = tuple(value - mean for value in values)
                norm = math.sqrt(math.fsum(value * value for value in centered))
                if norm > 0 and math.isfinite(norm):
                    standardized = tuple(value / norm for value in centered)
            self._standardized[cache_key] = standardized
            if identity is not None:
                _remember(_STANDARDIZED_MEMO, (identity, calendar_years), standardized)
        return self._standardized[cache_key]


def daily_pnl_correlation(first, second, *, minimum_intervals: int) -> float | None:
    """Compare increments covering identical intervals in the overlapping history.

    Both endpoints must match. A missing date cannot turn a two-session return
    into a one-session return, and cumulative levels are never correlated.
    """
    increments = [pnl_increments(points) for points in (first, second)]
    intervals = sorted(increments[0].keys() & increments[1].keys())
    return _correlation(*(tuple(values[key] for key in intervals) for values in increments), minimum_intervals)


def common_pnl_correlations(parent, child, reference, *, minimum_intervals: int):
    """Compare both pairs on the same original intervals, including both endpoints."""
    increments = tuple(pnl_increments(points) for points in (parent, child, reference))
    intervals = sorted(increments[0].keys() & increments[1].keys() & increments[2].keys())
    values = tuple(tuple(item[key] for key in intervals) for item in increments)
    before = _correlation(values[0], values[2], minimum_intervals)
    after = _correlation(values[1], values[2], minimum_intervals)
    return (before, after) if before is not None and after is not None else None


def pnl_increments(points) -> dict[tuple[str, str], float]:
    """Match a cumulative change only when both observation dates agree."""
    return {(a[0], b[0]): b[1] - a[1] for a, b in zip(points, points[1:])}


def _recent_calendar_start(intervals, years):
    if not intervals:
        return 0
    first_year = int(intervals[-1][1][:4]) - years + 1
    # Intervals are sorted and consecutive, so their end dates ascend too: the first
    # end in first_year or later is a binary search, not a scan per pair.
    return bisect.bisect_left(intervals, f"{first_year:04d}", key=lambda interval: interval[1])


def _correlation(first, second, minimum_intervals):
    if len(first) < minimum_intervals:
        return None
    try:
        value = statistics.correlation(first, second)
    except statistics.StatisticsError:
        return None
    return value if math.isfinite(value) else None
