from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from generation.formula import render_formula
from generation.logic import prepare_formula_logic
from generation.parser import parse_formula


class FormulaLogicTests(unittest.TestCase):
    def test_rejects_direct_and_simplified_zero_denominators(self) -> None:
        cases = (
            ("close/0", "formula.right"),
            ("close/(1-1)", "formula.right"),
            ("divide(close,0)", "formula.arguments[1]"),
            ("divide(x=close,y=0)", "formula.arguments[1]"),
            ("inverse(0)", "formula.arguments[0]"),
        )

        for formula, location in cases:
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertEqual(result.issue.code, "division_by_zero")
                self.assertEqual(result.issue.location, location)

    def test_rejects_self_division_before_platform_backtest(self) -> None:
        for formula in ("close/close", "divide(close,close)"):
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertEqual(result.issue.code, "self_division")

    def test_rejects_complete_cancellation_at_any_depth(self) -> None:
        formulas = (
            "close-close",
            "close+(-close)",
            "subtract(close,close)",
            "subtract(y=close,x=close)",
            "rank(volume+(close-close))",
            # Fill lookbacks differ only on missing days: zero capital on 10-23.
            "rank(-(ts_backfill(iv,lookback=22)-ts_backfill(iv,lookback=5)))",
            "subtract(ts_backfill(iv,22),ts_backfill(iv,5))",
        )

        for formula in formulas:
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertEqual(result.issue.code, "complete_cancellation")

    def test_fill_lookback_is_ignored_only_for_cancellation(self) -> None:
        self.assertEqual(self._prepare("ts_backfill(iv,22)/ts_backfill(iv,5)").issue.code, "self_division")
        for formula in ("ts_backfill(iv,5)-ts_mean(ts_backfill(iv,5),22)",
                        "ts_backfill(iv,5)-ts_backfill(hv,5)"):
            with self.subTest(formula=formula):
                self.assertIsNone(self._prepare(formula).issue)

    def test_rejects_formula_that_simplifies_to_constant(self) -> None:
        for formula in ("1+2", "close*0", "multiply(close,0)"):
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertEqual(result.issue.code, "constant_expression")

    def test_applies_only_safe_identity_simplifications(self) -> None:
        cases = {
            "(close+0)*1": "close",
            "divide(close,1)": "close",
            "reverse(reverse(close))": "close",
            "-(-close)": "close",
        }

        for formula, expected in cases.items():
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertTrue(result.is_valid)
                self.assertEqual(render_formula(result.expression), expected)

    def test_keeps_platform_calls_opaque_when_time_behavior_is_unknown(self) -> None:
        for formula in ("ts_step()", "ts_mean(close,22)"):
            with self.subTest(formula=formula):
                result = self._prepare(formula)
                self.assertTrue(result.is_valid)
                self.assertEqual(render_formula(result.expression), formula)

    @staticmethod
    def _prepare(formula: str):
        return prepare_formula_logic(parse_formula(formula).expression)


if __name__ == "__main__":
    unittest.main()
