import math
import statistics
from dataclasses import replace

import pytest

from learning.pnl import PnlCorrelations, daily_pnl_correlation
from tests.learning.test_seed_correlation import multi_year_series, series


@pytest.mark.parametrize("shifted", [False, True])
def test_calendar_window_keeps_increments_ending_in_recent_years(shifted):
    first, second = multi_year_series("first"), multi_year_series("second", flip_before_year=2020)
    if shifted:
        second = replace(second, points=second.points[30:])
    batch = PnlCorrelations((first, second))
    a, b = ("account", "first"), ("account", "second")
    assert batch.correlation(a, b, minimum_intervals=252, calendar_years=4) == pytest.approx(1.0)
    assert batch.correlation(a, b, minimum_intervals=252) < 0.9
    assert batch.correlation(a, b, minimum_intervals=252, calendar_years=5) < 0.9
    # The interval floor applies after the window: four years hold fewer than 1500 days.
    assert batch.correlation(a, b, minimum_intervals=1500) is not None
    assert batch.correlation(a, b, minimum_intervals=1500, calendar_years=4) is None


def test_appended_dates_and_changed_start_do_not_make_cached_history_unusable():
    x = [math.sin(i) for i in range(400)]
    first = series("first", x).points
    second = series("second", x[:350]).points[20:]
    assert daily_pnl_correlation(first, second, minimum_intervals=252) > 0.999


def test_gap_does_not_mix_a_multi_interval_increment_with_a_daily_increment():
    x, y = [math.sin(i) for i in range(300)], [math.cos(i) for i in range(300)]
    first, second = series("first", x).points, series("second", y).points
    second = second[:100] + second[101:]
    observed = daily_pnl_correlation(first, second, minimum_intervals=252)
    # Missing cumulative point 100 removes intervals ending at 100 and 101.
    keep = [i for i in range(300) if i not in (99, 100)]
    expected = statistics.correlation([x[i] for i in keep], [y[i] for i in keep])
    assert abs(observed - expected) < 1e-12
    assert daily_pnl_correlation(first, second[100:], minimum_intervals=252) is None


@pytest.mark.parametrize("kind", ["aligned", "gap", "overlap", "negative", "flat", "short"])
def test_batch_correlations_preserve_daily_interval_results(kind):
    x, y = [math.sin(i) for i in range(400)], [math.cos(i) for i in range(400)]
    first, second = series("first", x), series("second", y)
    if kind == "gap":
        second = replace(second, points=second.points[:100] + second.points[101:])
    elif kind == "overlap":
        second = replace(second, points=second.points[20:350])
    elif kind == "negative":
        second = series("second", [-v for v in x])
    elif kind == "flat":
        second = series("second", [0.0] * 400)
    elif kind == "short":
        second = replace(second, points=second.points[:100])
    batch = PnlCorrelations((first, second))
    a, b = ("account", "first"), ("account", "second")
    for minimum in (252, 50, 500):
        expected = daily_pnl_correlation(first.points, second.points, minimum_intervals=minimum)
        for left, right in ((a, b), (b, a), (a, b)):
            observed = batch.correlation(left, right, minimum_intervals=minimum)
            if expected is None:
                assert observed is None
            else:
                assert observed == pytest.approx(expected, abs=1e-12)


def test_batch_correlations_isolate_accounts_and_decisions():
    x = [math.sin(i) for i in range(300)]
    records = (series("first", x), series("second", x),
               series("first", x, "other"), series("second", [-v for v in x], "other"))
    batch = PnlCorrelations(records)
    assert batch.correlation(("account", "first"), ("account", "second"), minimum_intervals=252) > 0.999
    assert batch.correlation(("other", "first"), ("other", "second"), minimum_intervals=252) < -0.999
    assert batch.correlation(("missing", "first"), ("account", "second"), minimum_intervals=252) is None
    fresh = PnlCorrelations((records[0], series("second", [-v for v in x])))
    assert fresh.correlation(("account", "first"), ("account", "second"), minimum_intervals=252) < -0.999


def test_recent_calendar_start_finds_the_first_interval_ending_in_the_window():
    from learning.pnl import _recent_calendar_start
    intervals = tuple((f"{y}-{m:02d}-01", f"{y}-{m + 1:02d}-01") for y in range(2018, 2024) for m in (1, 6))
    for years in (1, 2, 4, 6, 9):
        first_year = int(intervals[-1][1][:4]) - years + 1
        expected = next((i for i, (_, end) in enumerate(intervals) if int(end[:4]) >= first_year), len(intervals))
        assert _recent_calendar_start(intervals, years) == expected
    assert _recent_calendar_start((), 4) == 0


def test_shared_pnl_reads_decode_each_stored_curve_once_and_only_inside_the_read(tmp_path):
    import sqlite3
    from persistence.pnl import (PnlSeriesRecord, initialize_pnl_schema, list_pnl_series,
                                 save_pnl_series, shared_pnl_reads)
    connection = sqlite3.connect(tmp_path / "pnl.sqlite3")
    initialize_pnl_schema(connection)
    save_pnl_series(connection, PnlSeriesRecord("a", "x", "2026-10-25T00:00:00+00:00",
                                                (("2026-01-01", 0.0), ("2026-01-02", 1.5))))
    with shared_pnl_reads():
        first, second = list_pnl_series(connection)[0].points, list_pnl_series(connection)[0].points
        assert first is second and first == (("2026-01-01", 0.0), ("2026-01-02", 1.5))
    assert list_pnl_series(connection)[0].points is not first


def test_shared_calendar_pairs_match_the_reference_correlation():
    import random
    from types import SimpleNamespace
    from learning.pnl import _correlation, _recent_calendar_start
    random.seed(7)
    from datetime import date, timedelta
    days = [(date(2019, 1, 1) + timedelta(days=i)).isoformat() for i in range(1400)]
    curves = {}
    for name in ("a", "b", "c"):
        level, points = 0.0, []
        for day in days:
            level += random.gauss(0, 1)
            points.append((day, level))
        curves[name] = tuple(points)
    curves["flat"] = tuple((day, 5.0) for day in days)
    series = [SimpleNamespace(account_scope="s", platform_alpha_id=k, points=v) for k, v in curves.items()]
    correlations = PnlCorrelations(series)
    intervals = tuple(zip(days, days[1:]))
    for first, second in (("a", "b"), ("b", "c"), ("a", "flat")):
        for years in (None, 4):
            x = tuple(b[1] - a[1] for a, b in zip(curves[first], curves[first][1:]))
            y = tuple(b[1] - a[1] for a, b in zip(curves[second], curves[second][1:]))
            start = 0 if years is None else _recent_calendar_start(intervals, years)
            expected = _correlation(x[start:], y[start:], 252)
            got = correlations.correlation(("s", first), ("s", second), minimum_intervals=252, calendar_years=years)
            assert (expected is None) == (got is None)
            if expected is not None:
                assert abs(expected - got) < 1e-12
    assert correlations.correlation(("s", "a"), ("s", "b"), minimum_intervals=5000) is None
