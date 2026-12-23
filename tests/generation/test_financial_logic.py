"""Semantic mapping never accepts a formula from a report or picks by performance."""
from dataclasses import replace

import pytest

from generation.catalog import FieldDefinition
from generation.concepts import ConceptIndex
from generation.field_profiles import CatalogFieldInfo, FieldProfileSet, reconcile_field_profiles
from generation.ideas import build_idea_variant_pool, plan_idea_batch
from generation.financial_logic import parse_logic
from tests.generation.test_ideas import _catalog, _operator, _p, _PROFILES


def rule(**values):
    return parse_logic({"name": "示例", "hypothesis": "比较同业过去一周的涨幅",
        "claim": {"concept": "股价", "behavior": "return", "reference": "industry",
                  "direction": "negative", "horizon": 5, "forecast": 22, "condition": None, **values}})


def pool(*rules, profiles=_PROFILES, grouped=True, drop=()):
    fields = tuple(FieldDefinition(p.field_id, p.dataset, None, None, p.field_type, 1.) for p in profiles)
    if grouped:
        fields += (FieldDefinition("industry", "industry", None, None, "GROUP", 1.),)
    catalog = _catalog(fields, drop_operators=drop)
    x, y, z = "x", "y", "z"
    condition = _operator("if_else", ("input1", "expr", False), ("input2", "expr", False), ("input3", "expr", False))
    catalog = replace(catalog, operators=(*catalog.operators, condition,
        _operator("max", (x, "expr", False), (y, "expr", False)),
        _operator("group_rank", (x, "expr", False), (z, "group", False)),
        _operator("group_zscore", (x, "expr", False), (z, "group", False)),
        _operator("ts_zscore", (x, "expr", False), ("d", "window", False), roles=("time_series_normalization",))))
    return build_idea_variant_pool(catalog, FieldProfileSet.from_profiles(profiles),
        enabled_field_ids=frozenset(p.field_id for p in profiles), templates=rules)


def test_industry_cannot_fall_back_to_market_and_forecast_is_not_used():
    assert not pool(rule(), grouped=False).variants
    first = pool(rule())
    assert first.variants and all("industry" in v.formula and ",5)" in v.formula for v in first.variants)
    assert {v.fingerprint for v in first.variants} == {v.fingerprint for v in pool(rule(forecast=66)).variants}


def test_same_unit_different_economic_meaning_and_wrong_units_are_not_substitutes():
    signal = _p("cash_a", "fundamental", "quarterly", "amount", metric="operating activities net cash flow")
    fields = (signal, replace(signal, field_id="cash_b"), replace(signal, field_id="wrong", scale="count"),
              replace(signal, field_id="other", metric="net income"))
    claim = rule(concept="经营现金流", behavior="level", horizon=0)
    assert {v.field_ids for v in pool(claim, profiles=fields).variants} == {("cash_a",), ("cash_b",)}


def test_conditions_are_distinct_and_only_draw_fields_from_the_claim():
    rules = [rule(condition={"concept": "成交量", "state": "high", "horizon": 22, "effect": effect})
             for effect in ("strengthen", "weaken", "require", "reverse")]
    candidates = pool(*rules)
    assert len(candidates.by_template()) == 4
    assert all(v.field_ids == ("close", "volume") and "industry" in v.formula for v in candidates.variants)
    previous = replace(candidates, uses=((rules[0].template_id, 100),))
    batch = plan_idea_batch(previous, target_count=4, seed=13)
    picked = [r.variant.template_id for r in batch.candidates]
    assert len(set(picked)) == 4 and picked[-1] == rules[0].template_id


@pytest.mark.parametrize("days", [-1, 2501, 2.5, "5"])
def test_invalid_windows_are_never_replaced_with_defaults(days):
    with pytest.raises(ValueError):
        rule(horizon=days)


def test_metric_index_uses_new_fields_and_preserves_measurement_basis():
    a = _p("stock_a", "fundamental", "quarterly", "ratio", metric="inventory turnover")
    b = replace(a, field_id="stock_b", tier="rule")
    wrong = replace(a, field_id="wrong", scale="amount")
    custom = replace(a, field_id="new", metric="a new liquidity measure", tier="rule")
    fields = (a, b, wrong, custom, replace(a, field_id="excluded", excluded="disabled"))
    index = ConceptIndex(fields)
    assert not index.resolve("Inventory turnover")  # unit is ambiguous without a qualified name
    assert index.resolve("库存周转率") == "存货周转率"
    assert index.matches("存货周转率") == (a, b)
    assert index.matches("A NEW   LIQUIDITY measure") == (custom,)
    assert not index.matches("liquidity")
    for name, ids in (("存货周转率", {"stock_a", "stock_b"}), ("a new liquidity measure", {"new"})):
        item = rule(concept=name, behavior="level", horizon=0)
        assert {v.field_ids[0] for v in pool(item, profiles=fields).variants} == ids


def test_period_is_distinct_from_update_frequency_and_estimate_role():
    a = _p("one", "analyst_estimate", "event", "per_share", role="mean", metric="earnings per share")
    profiles = FieldProfileSet.from_profiles((a, replace(a, field_id="two"), replace(a, field_id="three", role="std")))
    catalog = [CatalogFieldInfo(key, a.dataset, a.field_type, .9, text) for key, text in (
        ("one", "Earnings per share - mean of estimations for annual frequency"),
        ("two", "Earnings per share - mean of estimations"),
        ("three", "Earnings per share - standard deviation"))]
    fields = reconcile_field_profiles(profiles, catalog).profiles.template_fields()
    index = ConceptIndex(fields)
    assert not index.matches("预期每股收益均值")
    assert not index.matches("earnings per share")
    annual = next(name for name in index.names if "年度" in name)
    assert {p.field_id for p in index.matches(annual)} == {"one"}
    assert {p.field_id for p in index.matches("EPS预测标准差")} == {"three"}
    assert not pool(rule(concept="预期每股收益均值", behavior="level", horizon=0), profiles=fields).variants


@pytest.mark.parametrize("condition", [None, {"concept":"成交量","horizon":22,"state":"high","effect":"require"}])
def test_change_fallback_is_an_alternative_not_an_extra_attempt(condition):
    logic = rule(behavior="change", condition=condition)
    native = pool(logic)
    fallback = pool(logic, drop=("ts_delta",))
    assert native.variants and len(native.variants) == len(fallback.variants)
    assert all("ts_delta(" in v.formula for v in native.variants)
    assert all("close-ts_delay(close,5)" in v.formula for v in fallback.variants)
    assert not pool(logic, drop=("ts_delay", "ts_delta")).variants
    for previous, current in ((native, fallback), (fallback, native)):
        spent = frozenset(v.fingerprint for v in previous.variants)
        assert not plan_idea_batch(current, target_count=2, seed=15, excluded_fingerprints=spent).candidates


def test_custom_coverage_reaches_unreviewed_fields_before_second_operator_on_first():
    one = _p("income1","fundamental","quarterly","amount",metric="net income")
    inputs = (one, replace(one, field_id="income2",tier="rule"))
    candidates = pool(rule(concept="净利润", behavior="level", horizon=0), profiles=inputs)
    assert len(candidates.variants) == 4
    batch = plan_idea_batch(candidates, target_count=2, seed=47)
    assert {i.variant.field_ids for i in batch.candidates} == {("income1",), ("income2",)}
