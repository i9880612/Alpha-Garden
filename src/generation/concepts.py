"""Resolve economic names against the enabled field profiles, never model-supplied code."""
from __future__ import annotations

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
