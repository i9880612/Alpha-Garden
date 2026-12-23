"""Financial claims contain economic terms only. Formula inputs are resolved locally."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
import unicodedata

from generation.concepts import ALIASES, GLOSSARY, ConceptIndex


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

# Existing identities are also the source keys of historical backtests.
PRESETS = (
    FinancialLogic("reversal", "price_action", "短期反转", "短期涨多的股票会回落"),
    FinancialLogic("mean_deviation", "price_action", "价格偏离", "价格偏离近期均值过多会回归"),
    FinancialLogic("momentum", "price_action", "趋势动量", "中期趋势会延续（跳过最近一个月）"),
    FinancialLogic("price_volume", "price_action", "量价背离", "量价同向的上涨不可持续"),
    FinancialLogic("low_vol", "price_action", "低波动", "低波动、低贝塔的股票长期表现更好"),
    FinancialLogic("intraday_position", "price_action", "日内位置", "收盘离当日高点越远，之后越容易反弹"),
    FinancialLogic("abnormal_volume", "price_action", "异常放量", "成交量异常放大的股票之后表现更好"),
    FinancialLogic("overnight_gap", "price_action", "隔夜跳空", "开盘相对前收跳得太多，之后会回落"),
    FinancialLogic("intraday_return", "price_action", "日内回吐", "开盘到收盘的涨跌会部分回吐"),
    FinancialLogic("close_vs_vwap", "price_action", "收盘偏离均价", "收盘偏离当日均价，之后会回归"),
    FinancialLogic("daily_range", "price_action", "日内振幅", "日内振幅小的股票之后表现更好"),
    FinancialLogic("share_turnover", "price_action", "股份换手", "换手率低的股票有流动性溢价"),
    FinancialLogic("year_high", "price_action", "贴近年内高点", "价格接近一段时间的高点，之后更容易继续涨"),
    FinancialLogic("value", "valuation", "基本面估值", "同样的基本面，价格越低越好"),
    FinancialLogic("forward_value", "valuation", "预期估值", "预期盈利相对价格越高越好"),
    FinancialLogic("dividend_yield", "valuation", "股息率", "股息率高的股票长期表现更好"),
    FinancialLogic("quality", "quality", "资产盈利能力", "资产回报率高的公司更好"),
    FinancialLogic("accruals", "quality", "应计利润", "利润主要来自账面而非现金的公司更差"),
    FinancialLogic("fundamental_growth", "growth_financing", "基本面增长", "基本面改善的公司更好"),
    FinancialLogic("issuance", "growth_financing", "股本扩张", "增发越多越差，回购越多越好"),
    FinancialLogic("revision", "analyst", "盈利预测修正", "分析师上调预期的股票会涨"),
    FinancialLogic("dispersion", "analyst", "预测分歧", "分析师分歧大意味着风险高"),
    FinancialLogic("earnings_surprise", "analyst", "业绩超预期", "业绩超预期的股票之后继续上涨"),
    FinancialLogic("sentiment_shift", "alternative", "情绪变化", "情绪相对自身常态的变化有信息"),
    FinancialLogic("option_signal", "alternative", "期权信号", "期权市场的看法领先股价"),
    FinancialLogic("linked_momentum", "linked", "关联动量", "客户、供应商、竞争对手的涨跌会延迟传到股价"),
    FinancialLogic("linked_gap", "linked", "关联收益差", "关联公司涨了而自身没跟上，之后会补涨"),
)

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


def bind_logic(data, concepts: ConceptIndex):
    """Canonicalize new input once. Reading an existing claim never rewrites its ID."""
    rule = parse_logic(data)
    normalized = asdict(rule.claim)
    for observation in (normalized, normalized["condition"]):
        if observation:
            word = observation["concept"]
            observation["concept"] = concepts.resolve(word) or word
    payload = {"name": rule.name, "hypothesis": rule.hypothesis, "claim": normalized}
    return parse_logic(payload), payload


def _windows(days, field):
    if days:
        return (days,)
    return (66, 125, 250) if field.cadence == "quarterly" else (5, 22, 66)


# Only operations with known semantics qualify. A common role alone is insufficient.
def _supports(pool, name, role=None):
    op = pool.catalog.operator(name)
    return bool(op and op.output_kind == "signal" and (not role or not op.roles or role in op.roles))


def _historical_positions(pool, x, n):
    for op in ("ts_rank", "ts_zscore", "ts_quantile"):
        if _supports(pool, op, "time_series_normalization"):
            yield op, f"{op}({x},{n})"


def _signals(pool, index, claim):
    for p in index.matches(claim.concept):
        x = pool.atom(p)
        if claim.behavior == "level":
            yield p.field_id, None, (x,)
            continue
        for n in _windows(claim.horizon, p):
            if claim.behavior == "return" and _supports(pool, "ts_delay", "time_series_lag"):
                yield p.field_id, n, (f"({x}/ts_delay({x},{n})-1)",)
            elif claim.behavior == "change":
                # The two expressions are one economic measurement, including when
                # the catalog no longer offers one of the operators.
                yield p.field_id, n, (f"ts_delta({x},{n})", f"({x}-ts_delay({x},{n}))")
            elif claim.behavior == "abnormal_level":
                for _, position in _historical_positions(pool, x, n):
                    yield p.field_id, n, (position,)
            elif claim.behavior == "volatility" and _supports(pool, "ts_std_dev", "time_series_dispersion"):
                yield p.field_id, n, (f"ts_std_dev({x},{n})",)


def _conditions(pool, index, cond):
    if not cond:
        yield (), None
        return
    for p in index.matches(cond.concept):
        for n in _windows(cond.horizon, p):
            for op, deviation in _historical_positions(pool, pool.atom(p), n):
                if op == "ts_rank":
                    deviation = f"({deviation}-0.5)"
                yield (p.field_id,), deviation if cond.state == "high" else "-" + deviation


def _comparison(claim, deviation, group, op, x):
    base = f"{op}({x},{group})" if group else f"{op}({x})"
    if op in ("rank", "group_rank"):
        base = f"({base}-0.5)"
    signed = base if claim.direction == "positive" else "-" + base
    if not deviation:
        return signed
    effect = claim.condition.effect
    if effect == "strengthen":
        return f"{signed}*(1+max({deviation},0))"
    on, off = {"weaken": ("0.5", "1"), "require": ("1", "0"), "reverse": ("-1", "1")}[effect]
    return f"{signed}*if_else({deviation}>0,{on},{off})"


def semantic_bodies(pool, index, claim):
    """Emit families of interchangeable spellings, never mix comparison scopes."""
    if not index.supports(claim):
        return
    group = claim.reference if claim.reference != "cross_section" else None
    if group and not pool.catalog.field(group):
        return
    if group:
        comparisons = [op for op in ("group_rank", "group_zscore", "group_neutralize") if _supports(pool, op)]
    else:
        comparisons = [op for op in ("rank", "zscore", "normalize", "quantile")
                       if _supports(pool, op, "cross_sectional_normalization")]
    allowed = (True,)
    if claim.behavior == "change":
        allowed = (_supports(pool, "ts_delta", "time_series_change"),
                   _supports(pool, "ts_delay", "time_series_lag"))
    for (field, n, forms), (extra, deviation) in product(
            _signals(pool, index, claim), _conditions(pool, index, claim.condition)):
        for op in comparisons:
            options = tuple((_comparison(claim, deviation, group, op, x), valid)
                            for x, valid in zip(forms, allowed, strict=True))
            yield tuple(dict.fromkeys((field, *extra))), n, options
