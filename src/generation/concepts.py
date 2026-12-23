"""Resolve economic names against the enabled field profiles, never model-supplied code."""
from __future__ import annotations

from collections import defaultdict
import unicodedata
import re

# A concept names one measurement. Dataset aliases may be alternatives, but
# estimates of a metric must keep their role (mean vs dispersion, for example).
GLOSSARY = {
    "股价": ("price_action", "price", "close", None, "price", "daily"),
    "成交量": ("price_action", "volume", "volume", None, "count", "daily"),
    "总市值": ("valuation", "price", "cap", None, "amount", "daily"),
    "存货周转率": ("quality", "fundamental", "inventory turnover", None, "ratio", "quarterly"),
    "总资产": ("quality", "fundamental", "assets total", None, "amount", "quarterly"),
    "总负债": ("quality", "fundamental", "liabilities total", None, "amount", "quarterly"),
    "研发支出": ("growth_financing", "fundamental", "research and development", None, "amount", "quarterly"),
    "资本开支": ("growth_financing", "fundamental", "capital expenditures", None, "amount", "quarterly"),
    "净利润": ("quality", "fundamental", "net income", None, "amount", "quarterly"),
    "营业收入": ("growth_financing", "fundamental", "revenue total", None, "amount", "quarterly"),
    "经营现金流": ("quality", "fundamental", "operating activities net cash flow", None, "amount", "quarterly"),
    "资产收益率": ("quality", "fundamental", "return on assets", None, "ratio", "quarterly"),
    "净资产收益率": ("quality", "fundamental", "return on equity", None, "ratio", "quarterly"),
    "流动比率": ("quality", "fundamental", "current ratio", None, "ratio", "quarterly"),
    "预期每股收益均值": ("analyst", "analyst_estimate", "earnings per share", "mean", "per_share", "event"),
    "预期每股收益中位数": ("analyst", "analyst_estimate", "earnings per share", "median", "per_share", "event"),
    "每股收益预测分歧": ("analyst", "analyst_estimate", "earnings per share", "std", "per_share", "event"),
}
ALIASES = {
    "收盘价": "股价", "股票价格": "股价", "股票成交量": "成交量", "交易量": "成交量",
    "ROA": "资产收益率", "ROE": "净资产收益率", "经营活动现金流量净额": "经营现金流",
    "EPS预测均值": "预期每股收益均值", "EPS预测标准差": "每股收益预测分歧",
}

_FAMILIES = {
    "price": "price_action", "volume": "price_action", "fundamental": "quality",
    "relationship": "linked", "risk": "price_action",
}
_KINDS = {"fundamental": "基本面", "price": "价格", "volume": "成交", "analyst_estimate": "分析师预期",
          "analyst_actual": "实际值", "analyst_guidance": "业绩指引", "analyst_count": "分析师覆盖"}
_ROLES = {"mean": "均值", "median": "中位数", "high": "最高值", "low": "最低值", "std": "标准差"}
_PERIODS = {"annual": "年度", "quarterly": "单季", "TTM": "滚动十二月", "YTD": "年初至今"}
_GENERIC = re.compile(
    r"(?:estimation value|the previous estimation of financial item|announced financial data|"
    r"(?:max|min|maximum|minimum) guidance value|the (?:highest|lowest) estimation|"
    r"(?:mean|median|number|number of lower|number of upper) of estimations|number of (?:lower|upper) estimations)"
)


def _key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


class ConceptIndex:
    """Qualified names retain meaning across catalog reloads. Bare aliases must be unambiguous."""

    def __init__(self, profiles):
        groups = defaultdict(list)
        for p in profiles:
            if not p.usable_by_templates or not p.metric:
                continue
            metric = _key(p.metric)
            # A vendor's generic description identifies neither the financial
            # quantity nor a group of interchangeable measurements.
            if not metric or _GENERIC.fullmatch(metric):
                continue
            groups[(p.kind, metric, p.role, p.scale, p.cadence, p.period)].append(p)
        names = {sig[1:]: title for title, sig in GLOSSARY.items()}
        dated = {sig[:-1] for sig in groups if sig[-1]}
        aliases = defaultdict(set)
        self._fields = {}
        self._families = {}
        labels = []
        for signature, fields in groups.items():
            kind, metric, role, scale, cadence, period = signature
            title = names.get(signature[:-1])
            # An explicitly dated series must never silently merge with one of unknown basis.
            if title and signature[:-1] not in dated:
                label = title
            else:
                basis = _PERIODS.get(period, period) or ("未标报告期" if signature[:-1] in dated else None)
                parts = [_KINDS.get(kind, kind), _ROLES.get(role, role), scale, cadence, basis]
                label = f"{title or metric} · " + " / ".join(p for p in parts if p)
            key = _key(label)
            labels.append(label)
            self._fields[label] = tuple(fields)
            self._families[label] = (GLOSSARY[title][0] if title else
                                     "analyst" if kind.startswith("analyst_") else _FAMILIES.get(kind, "alternative"))
            for term in (metric, key, title):
                if term:
                    aliases[_key(term)].add(label)
        self.names = sorted(labels, key=lambda s: (s.split(" · ")[0] not in GLOSSARY, s))
        for alias, target in {**ALIASES, "库存周转率": "存货周转率"}.items():
            if _key(target) in aliases:
                aliases[_key(alias)].update(aliases[_key(target)])
        self._aliases = aliases
        self.search_aliases = {word: sorted(options) for word, options in aliases.items()
                               if any(not _key(label).startswith(word) for label in options)}

    def resolve(self, text):
        choices = self._aliases.get(_key(text), ())
        return next(iter(choices)) if len(choices) == 1 else None

    def matches(self, text):
        return self._fields.get(self.resolve(text), ())

    def family(self, text):
        return self._families.get(self.resolve(text), "alternative")

    def supports(self, claim):
        if not claim:
            return True
        signal = self.resolve(claim.concept)
        return bool(signal and (claim.behavior != "return" or signal == "股价")
                    and (not claim.condition or self.resolve(claim.condition.concept)))
