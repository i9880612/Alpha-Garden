from __future__ import annotations

import sys
import unittest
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
from generation.formula import render_formula
from generation.parser import parse_formula
from generation.polishing import (
    SINGLE_WINDOW_MUTATION,
    iter_window_mutation_leaves,
)


class SingleWindowMutationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = GenerationCatalog(
            context=CatalogContext("EQUITY", "USA", "TOP3000", 1),
            fields=(
                FieldDefinition(
                    field_id="close",
                    dataset_id="prices",
                    category="Price Volume",
                    subcategory="Price",
                    field_type="MATRIX",
                    coverage=1.0,
                ),
            ),
            operators=(
                self._operator(
                    "rank",
                    OperatorParameter("x", "expr"),
                ),
                self._operator(
                    "ts_mean",
                    OperatorParameter("x", "expr"),
                    OperatorParameter("d", "window"),
                ),
                self._operator(
                    "sample_int",
                    OperatorParameter("x", "expr"),
                    OperatorParameter("k", "int"),
                ),
                self._operator(
                    "ts_backfill",
                    OperatorParameter("x", "expr"),
                    OperatorParameter("lookback", "window"),
                ),
                self._operator(
                    "multiply",
                    OperatorParameter("x", "expr"),
                    OperatorParameter("y", "expr"),
                ),
            ),
            windows=tuple(
                WindowDefinition(value, f"window-{value}") for value in (5, 22, 66, 120)
            ),
        )

    def test_enumerates_each_single_window_change_once_and_stably(self) -> None:
        expression = parse_formula("rank(ts_mean(ts_mean(close,22),66))").expression

        first = tuple(iter_window_mutation_leaves(expression, self.catalog))
        second = tuple(iter_window_mutation_leaves(expression, self.catalog))

        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(len({leaf.leaf_id for leaf in first}), 6)
        self.assertTrue(all(leaf.family == SINGLE_WINDOW_MUTATION for leaf in first))
        self.assertEqual(
            {(leaf.change.before, leaf.change.after) for leaf in first},
            {
                ("22", "5"),
                ("22", "66"),
                ("22", "120"),
                ("66", "5"),
                ("66", "22"),
                ("66", "120"),
            },
        )
        self.assertEqual(
            {leaf.change.location for leaf in first},
            {
                "formula.arguments[0].arguments[1]",
                "formula.arguments[0].arguments[0].arguments[1]",
            },
        )
        self.assertEqual(
            {render_formula(leaf.expression) for leaf in first},
            {
                "rank(ts_mean(ts_mean(close,5),66))",
                "rank(ts_mean(ts_mean(close,66),66))",
                "rank(ts_mean(ts_mean(close,120),66))",
                "rank(ts_mean(ts_mean(close,22),5))",
                "rank(ts_mean(ts_mean(close,22),22))",
                "rank(ts_mean(ts_mean(close,22),120))",
            },
        )

    def test_named_window_argument_keeps_its_name(self) -> None:
        expression = parse_formula("rank(ts_mean(close,d=22))").expression

        leaves = tuple(iter_window_mutation_leaves(expression, self.catalog))

        self.assertEqual(len(leaves), 3)
        self.assertEqual(
            {leaf.change.after for leaf in leaves},
            {"5", "66", "120"},
        )
        self.assertEqual(
            {leaf.expression.arguments[0].value.arguments[1].name for leaf in leaves},
            {"d"},
        )
        self.assertEqual(
            {leaf.change.location for leaf in leaves},
            {"formula.arguments[0].arguments[1]"},
        )

    def test_neighbors_keep_original_options_and_avoid_fill_zero_and_duplicate_edits(self):
        for days, expected in ((1, {2}), (5, {4, 6}), (6, {7}), (15, {13, 17}),
                               (22, {20, 24}), (66, {59, 73}), (250, {225, 275})):
            with self.subTest(days=days):
                expr = parse_formula(f"rank(ts_mean(ts_backfill(close,22),d={days}))").expression
                original = tuple(iter_window_mutation_leaves(expr, self.catalog))
                options = tuple(iter_window_mutation_leaves(expr, self.catalog, include_nearby=True))
                self.assertEqual(options[:len(original)], original)
                self.assertEqual(len({v.leaf_id for v in options}), len(options))
                self.assertEqual({render_formula(v.expression) for v in options if v.nearby},
                                 {f"rank(ts_mean(ts_backfill(close,22),d={n}))" for n in expected})
        fill = parse_formula("rank(ts_backfill(close,22))").expression
        self.assertFalse(list(iter_window_mutation_leaves(fill, self.catalog, include_nearby=True)))

    def test_neighbors_preserve_the_economic_period_inside_compound_formulas(self):
        from tests.generation.test_ideas import _catalog

        cases = [
            ("ts_delay(close,5)/ts_delay(close,65)-1",
             ["ts_delay(close,5)/ts_delay(close,59)-1", "ts_delay(close,5)/ts_delay(close,71)-1"]),
            ("-(close-ts_mean(close,66))/ts_std_dev(close,66)",
             [f"-(close-ts_mean(close,{d}))/ts_std_dev(close,{d})" for d in (59, 73)]),
            ("ts_delta(ts_backfill(close,lookback=22),120)/ts_mean(abs(ts_backfill(close,lookback=22)),121)",
             [f"ts_delta(ts_backfill(close,lookback=22),{d})/ts_mean(abs(ts_backfill(close,lookback=22)),{d+1})"
              for d in (108, 132)]),
        ]
        for body, expected in cases:
            with self.subTest(body=body):
                parent = parse_formula(f"rank({body})+rank(open)").expression
                options = tuple(iter_window_mutation_leaves(parent, _catalog(), include_nearby=True))
                self.assertEqual({render_formula(v.expression) for v in options if v.nearby},
                                 {f"rank({term})+rank(open)" for term in expected})
                self.assertTrue(any(not v.nearby for v in options))

    def test_identical_periods_for_unrelated_inputs_are_not_linked(self):
        from tests.generation.test_ideas import _catalog

        expr = parse_formula("rank((close-ts_mean(close,66))/ts_std_dev(open,66))").expression
        neighbors = {render_formula(v.expression) for v in iter_window_mutation_leaves(
            expr, _catalog(), include_nearby=True) if v.nearby}
        self.assertEqual(len(neighbors), 4)
        self.assertTrue(all(text.count(",66)") == 1 for text in neighbors))

    def test_integer_parameter_equal_to_window_value_is_not_modified(self) -> None:
        expression = parse_formula("rank(sample_int(close,22))").expression

        leaves = tuple(iter_window_mutation_leaves(expression, self.catalog))

        self.assertEqual(leaves, ())

    def test_nonstandard_window_can_mutate_to_each_standard_window(self) -> None:
        leaves = tuple(
            iter_window_mutation_leaves(
                parse_formula("rank(ts_mean(close,10))").expression,
                self.catalog,
            )
        )

        self.assertEqual(len(leaves), 4)
        self.assertEqual({leaf.change.before for leaf in leaves}, {"10"})
        self.assertEqual(
            {leaf.change.after for leaf in leaves},
            {"5", "22", "66", "120"},
        )

    def test_formula_without_window_has_no_mutation_leaf(self) -> None:
        leaves = tuple(
            iter_window_mutation_leaves(
                parse_formula("rank(close)").expression,
                self.catalog,
            )
        )

        self.assertEqual(leaves, ())

    def test_parent_requiring_other_logic_rewrite_has_no_polishing_leaves(
        self,
    ) -> None:
        expression = parse_formula("rank(multiply(ts_mean(close,22),1))").expression

        leaves = tuple(iter_window_mutation_leaves(expression, self.catalog))

        self.assertEqual(leaves, ())

    def test_fill_lookback_is_not_a_mutation_site(self) -> None:
        # ts_backfill(x,5) and ts_backfill(x,22) backtested alike (r 0.996-1.000).
        leaves = tuple(iter_window_mutation_leaves(
            parse_formula("rank(ts_mean(ts_backfill(close,5),22))").expression, self.catalog))

        self.assertEqual({leaf.change.location for leaf in leaves}, {"formula.arguments[0].arguments[1]"})
        self.assertTrue(all("ts_backfill(close,5)" in render_formula(leaf.expression) for leaf in leaves))
        self.assertEqual(tuple(iter_window_mutation_leaves(
            parse_formula("rank(ts_backfill(close,5))").expression, self.catalog)), ())

    def test_parent_with_leading_negative_weight_still_mutates(self) -> None:
        leaves = tuple(iter_window_mutation_leaves(
            parse_formula("-1.7*rank(ts_mean(close,5))+rank(close)").expression, self.catalog))

        self.assertEqual({leaf.change.after for leaf in leaves}, {"22", "66", "120"})

    @staticmethod
    def _operator(
        name: str,
        *parameters: OperatorParameter,
    ) -> OperatorDefinition:
        return OperatorDefinition(
            name=name,
            category="sample",
            scope=("REGULAR",),
            parameters=tuple(parameters),
            roles=(),
            output_kind="signal",
        )


if __name__ == "__main__":
    unittest.main()
