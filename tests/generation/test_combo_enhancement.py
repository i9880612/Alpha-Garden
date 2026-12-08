from __future__ import annotations

import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from generation.catalog import (
    CatalogContext,
    FieldDefinition,
    GenerationCatalog,
    OperatorDefinition,
    OperatorParameter,
    WindowDefinition,
)
from generation.combo_enhancement import (
    COMBO_ENHANCEMENT,
    MIN_EXPECTED_GAIN,
    EnhancementSignal,
    iter_combo_enhancement_leaves,
    plan_enhancement,
)
from generation.parser import parse_formula
from generation.validation import validate_formula


def _catalog():
    x, d = OperatorParameter("x", "expr"), OperatorParameter("d", "window")
    operators = (
        OperatorDefinition("rank", "t", ("REGULAR",), (x,), ("cross_sectional_normalization",), "signal"),
        OperatorDefinition("zscore", "t", ("REGULAR",), (x,), ("cross_sectional_normalization",), "signal"),
        OperatorDefinition("ts_delta", "t", ("REGULAR",), (x, d), ("time_series_change",), "signal"),
    )
    fields = tuple(FieldDefinition(name, "pv1", "Price Volume", None, "MATRIX", 1.0)
                   for name in ("close", "open", "volume"))
    return GenerationCatalog(CatalogContext("EQUITY", "USA", "TOP3000", 1), fields, operators,
                             (WindowDefinition(5, "week"),))


def _daily(edge, noise, scale=1.0):
    start = date(2020, 1, 1)
    return {(start + timedelta(days=i)).isoformat(): scale * (edge + n) for i, n in enumerate(noise)}


def _signal(alpha, formula, edge, noise, scale=1.0):
    return EnhancementSignal(alpha, parse_formula(formula).expression, _daily(edge, noise, scale))


def _noise(seed, days=500):
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(days)]


def test_independent_companion_gets_sharpe_weights_and_expected_gain():
    parent = _signal("p", "rank(close)", 0.12, _noise(1))
    companion = _signal("c", "rank(open)", 0.09, _noise(7), scale=3.0)
    plan = plan_enhancement(parent, companion)
    assert plan is not None and plan.sign == 1
    # Nearly independent: gain close to sqrt(1 + (s2/s1)^2), weight about (s2/s1) * (sd1/sd2).
    assert abs(plan.correlation) < 0.15
    assert 1.05 < plan.expected_gain < 1.25
    assert 0.1 < plan.weight < 0.4


def test_losing_companion_is_flipped_and_correlated_or_weak_ones_skipped():
    parent = _signal("p", "rank(close)", 0.12, _noise(1))
    loser = _signal("c", "rank(open)", -0.08, _noise(3))
    assert plan_enhancement(parent, loser).sign == -1
    twin = EnhancementSignal("t", parse_formula("rank(open)").expression,
                             {day: value * 0.9 + 0.01 for day, value in parent.daily_pnl.items()})
    assert plan_enhancement(parent, twin) is None
    weak = _signal("w", "rank(open)", 0.001, _noise(4))
    assert plan_enhancement(parent, weak) is None
    short = EnhancementSignal("s", parse_formula("rank(open)").expression,
                              dict(list(_daily(0.1, _noise(5)).items())[:100]))
    assert plan_enhancement(parent, short) is None


def test_leaves_are_valid_ordered_and_keep_both_sides_on_one_scale():
    catalog = _catalog()
    parent_expression = parse_formula("rank(close)+1.3*rank(volume)").expression
    parent = EnhancementSignal("p", parent_expression, _daily(0.12, _noise(1)))
    companions = (
        _signal("a", "rank(open)", 0.03, _noise(6)),
        _signal("b", "rank(-ts_delta(open,5))", 0.09, _noise(7)),
        _signal("p", "rank(close)", 0.2, _noise(8)),  # the parent itself is never its companion
    )
    leaves = list(iter_combo_enhancement_leaves(parent_expression, parent, companions, catalog))
    assert [leaf.companion_alpha_id for leaf in leaves][0] == "b"
    assert all(leaf.family == COMBO_ENHANCEMENT for leaf in leaves)
    assert all(leaf.expected_gain >= MIN_EXPECTED_GAIN for leaf in leaves)
    first = leaves[0].change.after
    # A sum keeps its zscore; a single rank term is written with the sqrt(12) weight instead.
    assert first.startswith("zscore(rank(close)+1.3*rank(volume))+")
    assert first.endswith("*rank(-ts_delta(open,5))") and "zscore(rank(-ts_delta" not in first
    assert all(validate_formula(leaf.expression, catalog).is_valid for leaf in leaves)
    assert len({leaf.leaf_id for leaf in leaves}) == len(leaves)
    assert list(iter_combo_enhancement_leaves(parent_expression, parent, companions, catalog, limit=1))[0] \
        .leaf_id == leaves[0].leaf_id


def test_a_fast_companion_that_costs_fitness_through_turnover_is_skipped():
    from generation.combo_enhancement import BacktestMetrics
    parent = EnhancementSignal("p", parse_formula("rank(close)").expression, _daily(0.12, _noise(1)),
                               BacktestMetrics(sharpe=1.8, fitness=1.5, returns=0.12, turnover=0.18))
    slow = EnhancementSignal("s", parse_formula("rank(open)").expression, _daily(0.09, _noise(7)),
                             BacktestMetrics(sharpe=1.1, fitness=0.9, returns=0.08, turnover=0.10))
    fast = EnhancementSignal("f", parse_formula("rank(open)").expression, _daily(0.09, _noise(7)),
                             BacktestMetrics(sharpe=1.1, fitness=0.5, returns=0.08, turnover=0.80))
    kept = plan_enhancement(parent, slow)
    assert kept is not None and kept.expected_gain >= MIN_EXPECTED_GAIN
    # Same PnL curve, so the same Sharpe gain; only the turnover differs.
    assert plan_enhancement(parent, fast) is None


def test_a_vetoed_pair_hands_its_place_to_the_next_best():
    catalog = _catalog()
    parent_expression = parse_formula("rank(close)").expression
    parent = EnhancementSignal("p", parent_expression, _daily(0.12, _noise(1)))
    companions = (_signal("a", "rank(open)", 0.06, _noise(6)), _signal("b", "rank(-ts_delta(open,5))", 0.09, _noise(7)))
    best = list(iter_combo_enhancement_leaves(parent_expression, parent, companions, catalog, limit=1))
    assert [leaf.companion_alpha_id for leaf in best] == ["b"]
    vetoed = list(iter_combo_enhancement_leaves(parent_expression, parent, companions, catalog, limit=1,
                                                accept=lambda plan, companion: companion.alpha_id != "b"))
    assert [leaf.companion_alpha_id for leaf in vetoed] == ["a"]


def test_a_rank_parent_and_rank_companion_drop_the_zscore_layer_with_matching_weights():
    from generation.combo_enhancement import RANK_ZSCORE_SCALE
    catalog = _catalog()
    parent_expression = parse_formula("rank(close)").expression
    parent = EnhancementSignal("p", parent_expression, _daily(0.12, _noise(1)))
    zscore_companion = _signal("z", "ts_delta(open,5)", 0.09, _noise(7))
    rank_companion = _signal("r", "rank(-ts_delta(open,5))", 0.09, _noise(7))
    (plain,) = iter_combo_enhancement_leaves(parent_expression, parent, (rank_companion,), catalog)
    (scaled,) = iter_combo_enhancement_leaves(parent_expression, parent, (zscore_companion,), catalog)
    weight = plan_enhancement(parent, rank_companion).weight
    # Both rank sides share the sqrt(12) factor, so the companion keeps its weight.
    assert plain.change.after == f"rank(close)+{weight:g}*rank(-ts_delta(open,5))"
    # A zscore companion against a rank parent divides by it.
    assert scaled.change.after == f"rank(close)+{float(f'{weight / RANK_ZSCORE_SCALE:.2g}'):g}*zscore(ts_delta(open,5))"


def test_subperiod_sign_reversal_is_rejected():
    start = date(2020, 1, 1)
    rng = random.Random(11)
    p_noise = [rng.gauss(0, 1) for _ in range(300)]
    c_noise = random.Random(29)
    parent = EnhancementSignal(
        "p",
        parse_formula("rank(close)").expression,
        {(start + timedelta(days=i)).isoformat(): 0.15 + p_noise[i] for i in range(300)},
    )
    # Positive overall mean (+0.15), but loses money in the second half (-0.10).
    h2_losing = EnhancementSignal(
        "c2",
        parse_formula("rank(open)").expression,
        {
            (start + timedelta(days=i)).isoformat(): (0.40 if i < 150 else -0.10) + c_noise.gauss(0, 1)
            for i in range(300)
        },
    )
    assert plan_enhancement(parent, h2_losing) is None
    # Positive overall mean, but loses money in the first half.
    c_noise_2 = random.Random(31)
    h1_losing = EnhancementSignal(
        "c1",
        parse_formula("rank(open)").expression,
        {
            (start + timedelta(days=i)).isoformat(): (-0.10 if i < 150 else 0.40) + c_noise_2.gauss(0, 1)
            for i in range(300)
        },
    )
    assert plan_enhancement(parent, h1_losing) is None


def test_subperiod_correlation_drift_is_rejected():
    start = date(2020, 1, 1)
    r1, r2 = random.Random(41), random.Random(43)
    p_vals = [0.18 + r1.gauss(0, 1) for _ in range(400)]
    indep = [r2.gauss(0, 1) for _ in range(400)]
    parent = EnhancementSignal(
        "p",
        parse_formula("rank(close)").expression,
        {(start + timedelta(days=i)).isoformat(): p_vals[i] for i in range(400)},
    )
    # First half negatively correlated, second half strongly correlated (> 0.65),
    # while overall correlation stays well below MAX_COMPANION_CORRELATION (0.5).
    drifting = EnhancementSignal(
        "d",
        parse_formula("rank(open)").expression,
        {
            (start + timedelta(days=i)).isoformat(): (
                0.20 - 0.5 * p_vals[i] + indep[i]
                if i < 200
                else 0.05 + 1.5 * p_vals[i] + 0.5 * indep[i]
            )
            for i in range(400)
        },
    )
    assert plan_enhancement(parent, drifting) is None


def test_weights_shrink_toward_equal_volatility_cap_and_match_sharpe_gain():
    from generation.combo_enhancement import MAX_WEIGHT
    parent = _signal("p", "rank(close)", 0.12, _noise(1))
    calm_strong = _signal("c", "rank(open)", 0.25, _noise(7), scale=0.05)
    plan = plan_enhancement(parent, calm_strong)
    assert plan is not None
    assert plan.weight == MAX_WEIGHT == 2.5

    days = sorted(set(parent.daily_pnl) & set(calm_strong.daily_pnl))
    x = [parent.daily_pnl[d] for d in days]
    y = [calm_strong.daily_pnl[d] for d in days]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sd_x = math.sqrt(sum((v - mx) ** 2 for v in x) / len(x))
    sd_y = math.sqrt(sum((v - my) ** 2 for v in y) / len(y))
    s1, s2 = mx / sd_x, (plan.sign * my) / sd_y
    v1, v2 = sd_x, plan.weight * sd_y
    expected_sharpe_gain = ((v1 * s1 + v2 * s2) / math.sqrt(v1 * v1 + v2 * v2 + 2.0 * plan.correlation * v1 * v2)) / s1
    assert math.isclose(plan.sharpe_gain, expected_sharpe_gain, rel_tol=1e-9)

    # Same scale, strong companion: shrunk weight sits strictly between equal-vol (1.0) and pure Markowitz.
    same_vol = _signal("s", "rank(open)", 0.24, _noise(7), scale=1.0)
    shrunk_plan = plan_enhancement(parent, same_vol)
    assert shrunk_plan is not None
    assert 1.0 < shrunk_plan.weight < 2.5


def test_iter_leaves_enforces_max_combo_terms():
    from generation.combo_enhancement import MAX_COMBO_TERMS
    assert MAX_COMBO_TERMS == 4
    catalog = _catalog()
    four_term_expr = parse_formula("rank(close)+1.1*rank(open)+1.2*rank(volume)+1.3*rank(ts_delta(close,5))").expression
    parent = EnhancementSignal("p4", four_term_expr, _daily(0.12, _noise(1)))
    companion = _signal("c", "rank(open)", 0.14, _noise(7))
    assert list(iter_combo_enhancement_leaves(four_term_expr, parent, (companion,), catalog)) == []

    three_term_expr = parse_formula("rank(close)+1.1*rank(open)+1.2*rank(volume)").expression
    parent3 = EnhancementSignal("p3", three_term_expr, _daily(0.12, _noise(1)))
    leaves = list(iter_combo_enhancement_leaves(three_term_expr, parent3, (companion,), catalog))
    assert len(leaves) == 1


def test_has_signal_diversity_enforces_new_fields_and_cross_category_for_single_terms():
    from generation.combo_enhancement import has_signal_diversity
    x, d = OperatorParameter("x", "expr"), OperatorParameter("d", "window")
    g = OperatorParameter("g", "group")
    operators = (
        OperatorDefinition("rank", "t", ("REGULAR",), (x,), ("cross_sectional_normalization",), "signal"),
        OperatorDefinition("ts_delta", "t", ("REGULAR",), (x, d), ("time_series_change",), "signal"),
        OperatorDefinition("group_rank", "t", ("REGULAR",), (x, g), ("cross_sectional_normalization",), "signal"),
    )
    fields = (
        FieldDefinition("close", "pv1", "Price Volume", None, "MATRIX", 1.0),
        FieldDefinition("open", "pv1", "Price Volume", None, "MATRIX", 1.0),
        FieldDefinition("sales", "fnd6", "Fundamental", None, "MATRIX", 0.5),
        FieldDefinition("sector", "pv1", "Price Volume", None, "GROUP", 1.0),
    )
    catalog = GenerationCatalog(CatalogContext("EQUITY", "USA", "TOP3000", 1), fields, operators,
                                (WindowDefinition(5, "week"),))

    p_close = parse_formula("rank(close)").expression
    c_same_field = parse_formula("group_rank(ts_delta(close,5),sector)").expression
    c_same_cat = parse_formula("rank(open)").expression
    c_diff_cat = parse_formula("rank(sales)").expression
    p_two_terms = parse_formula("rank(close)+rank(sales)").expression

    # Reusing only the parent's signal field (even with a new GROUP field) is rejected.
    assert not has_signal_diversity(p_close, c_same_field, catalog)
    # 1-term + 1-term from the same category is rejected.
    assert not has_signal_diversity(p_close, c_same_cat, catalog)
    # 1-term + 1-term across categories is accepted.
    assert has_signal_diversity(p_close, c_diff_cat, catalog)
    # Multi-term parent (>1 term) accepts a new signal field even from an existing category.
    assert has_signal_diversity(p_two_terms, c_same_cat, catalog)
