import math
from types import SimpleNamespace

from persistence.backtests import BacktestYearlyStatRecord
from submission.opportunities import select_submission_opportunities
from tests.learning.test_seed_correlation import candidate, reference, series


def formula(name, sharpe, grade="GOOD"):
    snapshot = candidate(name, sharpe=sharpe)
    snapshot.task.task_id = name
    snapshot.task.finished_at = "2026-09-01T00:00:00+00:00"
    snapshot.result = SimpleNamespace(sharpe=sharpe, fitness=1.5, grade=grade)
    return snapshot


def curves(*names):
    return tuple(series(name, [math.sin(i) for i in range(300)]) for name in names)


def test_preserves_a_stronger_active_successor_but_offers_the_best_first():
    a, b, c = formula("a", 1.5), formula("b", 1.6), formula("c", 1.7)
    data = curves("a", "b", "c")
    # b would block the stronger c that is still being optimized; a stays 10% below it.
    assert select_submission_opportunities((a, b), (c,), (), data) == ("a",)
    # Among candidates the strongest goes first; its weaker near-copies wait.
    assert select_submission_opportunities((a, b, c), (), (), data) == ("c",)
    assert select_submission_opportunities((b, c), (c,), (reference("a"),), data) == ("c",)


def test_a_weaker_protected_formula_does_not_hold_back_a_stronger_candidate():
    strong, weak = formula("strong", 1.6, grade="EXCELLENT"), formula("weak", 1.55, grade="GOOD")
    assert select_submission_opportunities((strong,), (weak,), (), curves("strong", "weak")) == ("strong",)
    assert select_submission_opportunities((weak,), (strong,), (), curves("strong", "weak")) == ()


def test_higher_grade_goes_first_even_when_it_blocks_more():
    excellent = formula("excellent", 1.6, grade="EXCELLENT")
    average_one, average_two = formula("average_one", 1.7, grade="AVERAGE"), formula("average_two", 1.7, grade="AVERAGE")
    data = curves("excellent", "average_one", "average_two")
    assert select_submission_opportunities((average_one, average_two, excellent), (), (), data)[0] == "excellent"


def test_equal_quality_or_less_than_ten_percent_does_not_create_a_ladder():
    a, b = formula("a", 1.5), formula("b", 1.6)
    assert select_submission_opportunities((a, b), (), (), curves("a", "b")) == ("b",)
    b.result.sharpe = 1.5
    assert select_submission_opportunities((b, a), (), (), curves("a", "b")) == ("a",)


def test_independent_candidate_survives_while_high_correlation_peers_are_sequenced():
    a, b, independent = formula("a", 1.5), formula("b", 1.7), formula("independent", 1.8)
    data = (*curves("a", "b"), series("independent", [math.cos(i) for i in range(300)]))
    assert set(select_submission_opportunities((a, b, independent), (), (), data)) == {"b", "independent"}


def test_missing_pair_explains_only_affected_candidates_without_changing_order():
    from dataclasses import replace

    a, b, c = (formula(name, 1.5) for name in "abc")
    x, y, z = (series(name, [math.sin(i + n) for i in range(650)]) for n, name in enumerate("abc"))
    data = replace(x, points=x.points[:301]), replace(y, points=y.points[-301:]), z
    excluded = {}
    assert select_submission_opportunities((a, b, c), (), (), data, exclusions=excluded) == ("c",)
    assert excluded == {"a": "pending", "b": "pending"}
    excluded = {}
    assert select_submission_opportunities((), (), (), (), exclusions=excluded) == ()
    assert not excluded


def test_missing_pair_and_missing_reference_sharpe_do_not_imply_permission():
    a, b = formula("a", 1.5), formula("b", 1.7)
    assert select_submission_opportunities((a,), (b,), (), curves("a")) == ()
    assert select_submission_opportunities((a, b), (), (), curves("a")) == ("a",)
    assert select_submission_opportunities((a, b), (), (), curves("a"),
        lineage_roots={"a": "root", "b": "root"}) == ()
    assert select_submission_opportunities((b,), (), (reference("a", sharpe=None),), curves("a", "b")) == ()


def test_does_not_protect_an_opportunity_already_blocked_by_submissions():
    a, old = formula("a", 1.7), formula("old", 1.6)
    assert select_submission_opportunities((a,), (old,), (reference("submitted", sharpe=1.5),),
                                          curves("a", "old", "submitted")) == ("a",)


def test_blocked_higher_grade_does_not_hide_a_passing_lineage_peak_but_unknown_stays_protected():
    good, blocked = formula("good", 1.7), formula("blocked", 1.6, "EXCELLENT")
    roots = {"good": "root", "blocked": "root"}
    refs = (reference("ref", sharpe=1.5),)
    assert select_submission_opportunities((good,), (blocked,), refs,
        curves("good", "blocked", "ref"), lineage_roots=roots) == ("good",)
    assert select_submission_opportunities((good,), (blocked,), refs,
        curves("good", "ref"), lineage_roots=roots) == ()


def test_two_references_must_both_allow_the_candidate():
    a = formula("a", 1.65)
    assert select_submission_opportunities((a,), (),
        (reference("r1", sharpe=1.5), reference("r2", sharpe=1.6)), curves("a", "r1", "r2")) == ()


def test_peak_only_submission_within_a_lineage():
    a, b, c = formula("a", 1.5), formula("b", 1.6), formula("c", 1.7)
    data = curves("a", "b", "c")
    roots = {"a": "seed", "b": "seed", "c": "seed"}
    # Research keeps the ladder, but submission banks only the peak: weaker
    # rungs stay in the qualified archive instead of diluting quality-weighted
    # scores or consuming self-correlation headroom for future peaks.
    assert select_submission_opportunities((a, b, c), (), (), data, lineage_roots=roots) == ("c",)
    assert select_submission_opportunities((a, b), (), (), data, lineage_roots=roots) == ("b",)


def test_independent_lineages_each_offer_their_peak():
    a, b = formula("a", 1.5), formula("b", 1.7)
    data = (*curves("a"), series("b", [math.cos(i) for i in range(300)]))
    roots = {"a": "seed-a", "b": "seed-b"}
    assert set(select_submission_opportunities((a, b), (), (), data, lineage_roots=roots)) == {"a", "b"}


def test_peak_prefers_grade_over_sharpe():
    good = formula("good", 1.9, grade="GOOD")
    excellent = formula("excellent", 1.4, grade="EXCELLENT")
    data = curves("good", "excellent")
    roots = {"good": "seed", "excellent": "seed"}
    assert select_submission_opportunities(
        (good, excellent), (), (), data, lineage_roots=roots) == ("excellent",)


def test_tasks_without_recorded_lineage_are_their_own_root():
    a, b = formula("a", 1.5), formula("b", 1.7)
    data = (*curves("a"), series("b", [math.cos(i) for i in range(300)]))
    assert set(select_submission_opportunities((a, b), (), (), data, lineage_roots={})) == {"a", "b"}


def test_weaker_rung_waits_while_lineage_peak_is_still_optimizing():
    a, b = formula("a", 1.5), formula("b", 1.7)
    data = curves("a", "b")
    roots = {"a": "seed", "b": "seed"}
    # b is qualified but still being optimized (protected): a stays in the
    # archive instead of being banked first through the ten-percent rule.
    assert select_submission_opportunities((a,), (b,), (), data, lineage_roots=roots) == ()


def test_blocked_peak_does_not_promote_a_weaker_rung():
    weak, peak = formula("weak", 1.5), formula("peak", 1.6)
    protected = formula("protected", 1.7, "EXCELLENT")
    assert select_submission_opportunities(
        (weak, peak), (protected,), (), curves("weak", "peak", "protected"),
        lineage_roots={"weak": "R", "peak": "R", "protected": "S"},
    ) == ()


def test_lineage_peak_is_the_highest_fitness_like_the_submission_order():
    steady, sharp = formula("steady", 2.48, grade="EXCELLENT"), formula("sharp", 2.73, grade="EXCELLENT")
    steady.result.fitness, sharp.result.fitness = 2.44, 2.20
    roots = {"steady": "seed", "sharp": "seed"}
    assert select_submission_opportunities((steady, sharp), (), (), curves("steady", "sharp"),
                                          lineage_roots=roots) == ("steady",)


def test_a_sibling_still_being_optimized_never_hides_its_lineage():
    # The peak is a candidate that is still being optimized (also protected); a
    # sibling must not be held back by it, nor hold it back: one of them is offered.
    steady, sharp = formula("steady", 2.48, grade="EXCELLENT"), formula("sharp", 2.73, grade="EXCELLENT")
    steady.result.fitness, sharp.result.fitness = 2.44, 2.20
    roots = {"steady": "seed", "sharp": "seed"}
    data = curves("steady", "sharp")
    assert select_submission_opportunities((steady, sharp), (steady, sharp), (), data,
                                          lineage_roots=roots) == ("steady",)
    # Across lineages a stronger protected formula still holds a correlated candidate back.
    assert select_submission_opportunities((sharp,), (steady,), (), data,
                                          lineage_roots={"steady": "one", "sharp": "two"}) == ()


def test_only_a_lineage_contender_is_protected_across_lineages():
    # "rung" is a lower rung of lineage one (its peak "top" is independent of the
    # candidate): it is never submitted, so the candidate need not make way for it.
    rung, candidate = formula("rung", 2.31, grade="EXCELLENT"), formula("cand", 2.18, grade="EXCELLENT")
    top = formula("top", 2.48, grade="EXCELLENT")
    rung.result.fitness, candidate.result.fitness, top.result.fitness = 2.23, 2.13, 2.44
    data = (*curves("rung", "cand"), series("top", [math.cos(i) for i in range(300)]))
    roots = {"rung": "one", "top": "one", "cand": "two"}
    assert set(select_submission_opportunities((candidate,), (rung, top), (), data, lineage_roots=roots)) == {"cand"}
    # When the correlated formula is its lineage's best, it is still protected.
    assert select_submission_opportunities((candidate,), (rung,), (), data,
                                          lineage_roots={"rung": "one", "cand": "two"}) == ()


def _is_years(task_id, sharpes):
    return tuple(
        BacktestYearlyStatRecord(
            task_id=task_id, year=2019 + idx, pnl=100_000.0, book_size=20_000_000.0,
            long_count=100, short_count=100, turnover=0.12, sharpe=val,
            returns=0.08, drawdown=0.04, margin=0.001, fitness=1.5, stage="IS",
        )
        for idx, val in enumerate(sharpes)
    )


def test_yearly_stability_prefers_steady_alpha_within_same_grade_and_lineage_peak():
    decaying = formula("decaying", 2.0, grade="GOOD")
    decaying.result.fitness = 1.95
    decaying.yearly_stats = _is_years("decaying", (3.2, 2.8, 1.9, -0.1, 0.0))

    steady = formula("steady", 1.85, grade="GOOD")
    steady.result.fitness = 1.80
    steady.yearly_stats = _is_years("steady", (1.7, 1.9, 1.8, 1.9, 1.9))

    data = curves("decaying", "steady")
    # Same lineage: healthy formula becomes the submitted peak ahead of the decayed higher-Fitness rung.
    assert select_submission_opportunities(
        (decaying, steady), (), (), data,
        lineage_roots={"decaying": "seed", "steady": "seed"},
    ) == ("steady",)
    # Across lineages: an unstable protected formula no longer holds back a steady peer of the same grade.
    assert select_submission_opportunities(
        (steady,), (decaying,), (), data,
        lineage_roots={"decaying": "one", "steady": "two"},
    ) == ("steady",)
    # Higher grade still wins over lower grade regardless of stability tier.
    higher_grade = formula("higher_grade", 2.0, grade="EXCELLENT")
    higher_grade.result.fitness = 2.05
    higher_grade.yearly_stats = _is_years("higher_grade", (3.5, 3.0, 2.0, -0.1, 0.0))
    assert select_submission_opportunities(
        (steady, higher_grade), (), (), (*curves("steady"), series("higher_grade", [math.cos(i) for i in range(300)])),
    ) == ("higher_grade", "steady")


def _risk_order(sharpe=2.45, fitness=2.08, grade="GOOD", *, known_years=False, missing=False):
    a = formula("a", 2.50)
    a.result.fitness = 2.10
    b = formula("b", sharpe, grade)
    b.result.fitness = fitness
    if known_years:
        a.yearly_stats = _is_years("a", (2.0, 2.0, 2.0, 2.0))
    x = [math.sin(2 * math.pi * i / 300) for i in range(300)]
    y = [math.cos(2 * math.pi * i / 300) for i in range(300)]
    data = (series("a", x), series("b", y))
    refs = (reference("ref"),)
    if not missing:
        data += (series("ref", [0.6 * i + 0.2 * j + 0.77 * math.sin(4 * math.pi * k / 300)
                                for k, (i, j) in enumerate(zip(x, y))]),)
    return select_submission_opportunities((a, b), (), refs, data)


def test_lower_reference_correlation_breaks_close_quality_ties_only():
    assert _risk_order() == ("b", "a")  # Exact 2% Sharpe boundary.
    assert _risk_order(sharpe=2.449) == ("a", "b")
    assert _risk_order(fitness=2.05) == ("a", "b")
    assert _risk_order(grade="AVERAGE") == ("a", "b")
    assert _risk_order(known_years=True) == ("a", "b")
    assert _risk_order(missing=True) == ()


def test_mean_reference_correlation_precedes_peak_and_does_not_chain_near_ties():
    a, b, c = formula("a", 2.5), formula("b", 2.46), formula("c", 2.42)
    waves = [[math.sin(2 * math.pi * n * i / 300) for i in range(300)] for n in range(1, 6)]
    x, y, z, u, v = waves
    data = (series("a", x), series("b", y), series("c", z),
            series("r", [0.4 * i + 0.5 * j + math.sqrt(0.59) * k for i, j, k in zip(x, y, u)]),
            series("s", [0.4 * i + math.sqrt(0.84) * j for i, j in zip(x, v)]))
    # b has a higher maximum but a lower mean than a. c is outside a's band.
    assert select_submission_opportunities((c, b, a), (), (reference("r"), reference("s")), data) == ("b", "a", "c")
