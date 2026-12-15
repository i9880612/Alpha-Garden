from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from execution.backtests import (
    apply_backtest_detail,
    prepare_backtest_task,
    record_backtest_yearly_stats,
    record_submission_accepted,
)
from execution.combo_enhancement import MAX_LINEAGES_PER_COMPANION, load_combo_enhancement_leaves
from generation.catalog import (
    CatalogContext,
    FieldDefinition,
    GenerationCatalog,
    OperatorDefinition,
    OperatorParameter,
    WindowDefinition,
)
from generation.combo_enhancement import COMBO_ENHANCEMENT
from generation.parser import parse_formula
from persistence.backtests import (
    BacktestMutationRecord,
    create_backtest_mutation,
    list_backtest_mutations,
)
from persistence.database import open_database
from persistence.formula_ideas import FormulaIdeaRecord, record_formula_idea
from persistence.pnl import save_pnl_series
from persistence.schema import initialize_database_schema
from persistence.submission_checks import SubmissionCheckRecord, save_submission_check
from tests.execution.test_qualified_archive import CREATED, FINISHED, STARTED, complete_candidate, prepare_candidate
from tests.learning.test_seed_correlation import independent_series, series
from worldquant.backtests import BacktestCheck, BacktestDetail, BacktestYearlyStat


class ComboEnhancementCompanionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "enhance.sqlite3"
        with open_database(self.database_path) as connection:
            initialize_database_schema(connection)

    def _companion(self, connection, sharpe=1.0):
        snapshot = complete_candidate(connection, prepare_candidate(connection), sharpe=sharpe, qualified=False)
        record_formula_idea(connection, FormulaIdeaRecord(snapshot.task.task_id, "reversal", "price_action",
                                                          ("close",), "test"))
        return snapshot

    def _offered(self, connection, parents):
        seen = {}

        def capture(expression, parent, companions, catalog, **_):
            seen[parent.alpha_id] = [companion.alpha_id for companion in companions]
            return iter(())

        with patch("execution.combo_enhancement.iter_combo_enhancement_leaves", side_effect=capture):
            load_combo_enhancement_leaves(connection, None, account_scope="group-account",
                                          parents=parents, mutations=list_backtest_mutations(connection))
        return seen

    def test_frozen_children_reserve_a_companion_only_until_cancelled(self):
        from execution.backtests import cancel_unsubmitted_backtest_task

        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            for _ in range(MAX_LINEAGES_PER_COMPANION):
                user = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
                child = prepare_candidate(connection, start=False)
                create_backtest_mutation(connection, BacktestMutationRecord(
                    child.task.task_id, user.task.task_id, COMBO_ENHANCEMENT, "formula",
                    user.task.formula, f"zscore({user.task.formula})+zscore({companion.task.formula})"))
            self.assertFalse(self._offered(connection, (parent,)).get(parent.task.platform_alpha_id))
            cancel_unsubmitted_backtest_task(connection, child.task.task_id, observed_at=FINISHED)
            self.assertEqual(self._offered(connection, (parent,))[parent.task.platform_alpha_id],
                             [companion.task.platform_alpha_id])

    def test_a_companion_used_by_enough_lineages_is_no_longer_offered(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            other = self._companion(connection, sharpe=0.9)
            twin = self._companion(connection, sharpe=0.95)
            self._replace_curve(connection, twin, self._increments(connection, companion))
            marker = f"zscore({companion.task.formula})"
            for _ in range(MAX_LINEAGES_PER_COMPANION):
                user = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
                child = prepare_candidate(connection)
                create_backtest_mutation(connection, BacktestMutationRecord(
                    child.task.task_id, user.task.task_id, COMBO_ENHANCEMENT, "formula",
                    user.task.formula, f"zscore({user.task.formula})+{marker}"))
            with patch("execution.combo_enhancement.MAX_COMPANIONS", 1):
                offered = self._offered(connection, (parent,))
        self.assertEqual(offered[parent.task.platform_alpha_id], [other.task.platform_alpha_id])

    def test_only_the_added_term_counts_once_per_parent(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            term = f"zscore({companion.task.formula})"
            user = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            for weight in (1, 2, 3):
                child = prepare_candidate(connection)
                create_backtest_mutation(connection, BacktestMutationRecord(
                    child.task.task_id, user.task.task_id, COMBO_ENHANCEMENT, "formula",
                    user.task.formula, f"zscore({user.task.formula}) - {weight} * {term}"))
            for _ in range(MAX_LINEAGES_PER_COMPANION):
                another = prepare_candidate(connection)
                child = prepare_candidate(connection)
                create_backtest_mutation(connection, BacktestMutationRecord(
                    child.task.task_id, another.task.task_id, COMBO_ENHANCEMENT, "formula",
                    another.task.formula, f"zscore({another.task.formula})+zscore(rank(open)+{term})"))
            offered = self._offered(connection, (parent, user))
        self.assertEqual(offered[parent.task.platform_alpha_id], [companion.task.platform_alpha_id])
        self.assertFalse(offered[user.task.platform_alpha_id])

    def test_near_copies_of_one_companion_idea_count_once(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            strong = self._companion(connection, sharpe=1.2)
            copy = self._companion(connection, sharpe=1.1)
            # Overwrite the copy's curve with the strong companion's.
            connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?",
                               (copy.task.platform_alpha_id,))
            points = connection.execute("SELECT points_json FROM platform_pnl_series WHERE platform_alpha_id=?",
                                        (strong.task.platform_alpha_id,)).fetchone()[0]
            increments = [b - a for (_, a), (_, b) in zip(json.loads(points), json.loads(points)[1:])]
            save_pnl_series(connection, series(copy.task.platform_alpha_id, increments, "group-account"))
            offered = self._offered(connection, (parent,))
        self.assertEqual(offered[parent.task.platform_alpha_id], [strong.task.platform_alpha_id])

    def test_a_concentrated_signal_is_never_a_companion(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            concentrated = self._companion(connection, sharpe=1.3)
            clean = self._companion(connection, sharpe=0.9)
            connection.execute("UPDATE backtest_checks SET status='FAIL' WHERE task_id=? "
                               "AND check_name='CONCENTRATED_WEIGHT'", (concentrated.task.task_id,))
            offered = self._offered(connection, (parent,))
        self.assertEqual(offered[parent.task.platform_alpha_id], [clean.task.platform_alpha_id])

    def _accept(self, connection, parent):
        captured = {}

        def capture(expression, parent_signal, companions, catalog, **kwargs):
            captured["accept"] = kwargs["accept"]
            captured["companions"] = {c.alpha_id: c for c in companions}
            return iter(())

        with patch("execution.combo_enhancement.iter_combo_enhancement_leaves", side_effect=capture):
            load_combo_enhancement_leaves(connection, None, account_scope="group-account",
                                          parents=(parent,), mutations=list_backtest_mutations(connection))
        return captured

    def _replace_curve(self, connection, snapshot, increments):
        connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?",
                           (snapshot.task.platform_alpha_id,))
        save_pnl_series(connection, series(snapshot.task.platform_alpha_id, increments, "group-account"))

    def _increments(self, connection, snapshot):
        points = json.loads(connection.execute(
            "SELECT points_json FROM platform_pnl_series WHERE platform_alpha_id=?",
            (snapshot.task.platform_alpha_id,)).fetchone()[0])
        return [b - a for (_, a), (_, b) in zip(points, points[1:])]

    def test_missing_point_does_not_make_a_duplicate_companion_independent(self):
        from dataclasses import replace

        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            first = self._companion(connection)
            copy = self._companion(connection, sharpe=0.9)
            changes = [1.0, -1.0] * 300
            changes[299] = 100.0
            self._replace_curve(connection, first, changes)
            alpha = copy.task.platform_alpha_id
            curve = series(alpha, changes, "group-account")
            connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?", (alpha,))
            save_pnl_series(connection, replace(curve, points=curve.points[:300] + curve.points[301:]))
            self.assertEqual(self._offered(connection, (parent,))[parent.task.platform_alpha_id],
                             [first.task.platform_alpha_id])

    def test_a_child_predicted_to_copy_another_lineage_is_skipped_before_backtest(self):
        from generation.combo_enhancement import EnhancementPlan
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            other = complete_candidate(connection, prepare_candidate(connection), grade="GOOD")
            # The other lineage already holds parent + companion.
            mixed = [p + c for p, c in zip(self._increments(connection, parent), self._increments(connection, companion))]
            self._replace_curve(connection, other, mixed)
            captured = self._accept(connection, parent)
            plan = EnhancementPlan(sign=1, weight=1.0, expected_gain=1.2, correlation=0.0, sharpe_gain=1.2)
            self.assertFalse(captured["accept"](plan, captured["companions"][companion.task.platform_alpha_id]))
            # A different mix of the same two signals is still a different alpha.
            far = EnhancementPlan(sign=-1, weight=1.0, expected_gain=1.2, correlation=0.0, sharpe_gain=1.2)
            self.assertTrue(captured["accept"](far, captured["companions"][companion.task.platform_alpha_id]))

    def test_resembling_its_own_lineage_is_allowed(self):
        from generation.combo_enhancement import EnhancementPlan
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            sibling = complete_candidate(connection, prepare_candidate(connection, parent=parent), grade="GOOD")
            mixed = [p + c for p, c in zip(self._increments(connection, parent), self._increments(connection, companion))]
            self._replace_curve(connection, sibling, mixed)
            captured = self._accept(connection, parent)
            plan = EnhancementPlan(sign=1, weight=1.0, expected_gain=1.2, correlation=0.0, sharpe_gain=1.2)
            self.assertTrue(captured["accept"](plan, captured["companions"][companion.task.platform_alpha_id]))

    def test_companion_use_is_counted_in_the_shorter_rank_form_too(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            companion = self._companion(connection)
            other = self._companion(connection, sharpe=0.9)
            for _ in range(MAX_LINEAGES_PER_COMPANION):
                user = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
                child = prepare_candidate(connection)
                create_backtest_mutation(connection, BacktestMutationRecord(
                    child.task.task_id, user.task.task_id, COMBO_ENHANCEMENT, "formula",
                    user.task.formula, f"{user.task.formula}+1.2*{companion.task.formula}"))
            offered = self._offered(connection, (parent,))
        self.assertEqual(offered[parent.task.platform_alpha_id], [other.task.platform_alpha_id])

    def _merge_calls(self, connection, parent):
        calls = []

        def capture(expression, parent_signal, companions, catalog, **kwargs):
            calls.append((kwargs.get("limit"), {c.alpha_id: c for c in companions}, kwargs["accept"]))
            return iter(())

        with patch("execution.combo_enhancement.iter_combo_enhancement_leaves", side_effect=capture):
            load_combo_enhancement_leaves(connection, None, account_scope="group-account",
                                          parents=(parent,), mutations=list_backtest_mutations(connection))
        return [call for call in calls if call[0] == 1]

    def test_a_good_parent_may_merge_with_a_weaker_good_alpha_of_another_lineage(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), sharpe=1.8)
            weaker = complete_candidate(connection, prepare_candidate(connection), sharpe=1.5)
            stronger = complete_candidate(connection, prepare_candidate(connection), sharpe=2.0)
            own = complete_candidate(connection, prepare_candidate(connection, parent=parent), sharpe=1.4)
            average = complete_candidate(connection, prepare_candidate(connection), sharpe=1.4,
                                         grade="AVERAGE")
            [(_, partners, _)] = self._merge_calls(connection, parent)
        # The stronger alpha leads its own merge; the parent's own lineage and an
        # AVERAGE alpha are not partners.
        self.assertIn(weaker.task.platform_alpha_id, partners)
        for excluded in (stronger, own, average):
            self.assertNotIn(excluded.task.platform_alpha_id, partners)

    def test_an_average_parent_does_not_merge(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="AVERAGE")
            complete_candidate(connection, prepare_candidate(connection), sharpe=1.2)
            self.assertEqual(self._merge_calls(connection, parent), [])

    def test_a_merge_must_reach_excellent_and_may_resemble_stored_lineages(self):
        from generation.combo_enhancement import EnhancementPlan
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), sharpe=1.8)
            partner = complete_candidate(connection, prepare_candidate(connection), sharpe=1.5)
            stored = complete_candidate(connection, prepare_candidate(connection), sharpe=1.2,
                                        grade="AVERAGE")
            mixed = [p + c for p, c in zip(self._increments(connection, parent),
                                           self._increments(connection, partner))]
            self._replace_curve(connection, stored, mixed)
            [(_, partners, accept)] = self._merge_calls(connection, parent)
            source = partners[partner.task.platform_alpha_id]
            # Fitness 1.6 * 1.3 >= 2.0: a stored lookalike of another lineage does not veto it.
            self.assertTrue(accept(EnhancementPlan(1, 1.0, 1.3, 0.0, 1.3), source))
            # Fitness 1.6 * 1.2 < 2.0: not worth a merge.
            self.assertFalse(accept(EnhancementPlan(1, 1.0, 1.2, 0.0, 1.2), source))

    def test_only_the_best_alpha_of_a_lineage_leads_a_merge(self):
        with open_database(self.database_path) as connection:
            peak = complete_candidate(connection, prepare_candidate(connection), sharpe=1.9)
            sibling = complete_candidate(connection, prepare_candidate(connection, parent=peak), sharpe=1.8)
            connection.execute("UPDATE backtest_results SET fitness=1.5 WHERE task_id=?",
                               (sibling.task.task_id,))
            complete_candidate(connection, prepare_candidate(connection), sharpe=1.5)
            sibling = next(s for s in __import__("persistence.backtests", fromlist=["x"])
                           .list_completed_backtests(connection) if s.task.task_id == sibling.task.task_id)
            self.assertEqual(self._merge_calls(connection, sibling), [])
            self.assertEqual(len(self._merge_calls(connection, peak)), 1)

    def _complete_formula(self, connection, formula, *, sharpe=1.5, grade="GOOD", qualified=True,
                          idea_family=None, yearly_sharpes=None):
        count = connection.execute("SELECT COUNT(*) FROM backtest_tasks").fetchone()[0] + 1
        snap = prepare_backtest_task(
            connection, account_scope="group-account", formula=formula,
            settings={"delay": 1}, created_at=CREATED,
        )
        snap = record_submission_accepted(
            connection, snap.task.task_id, remote_id=f"simulation-custom-{count}", observed_at=STARTED,
        )
        if yearly_sharpes is None:
            completed = complete_candidate(connection, snap, sharpe=sharpe, grade=grade, qualified=qualified)
        else:
            checks = tuple(BacktestCheck(
                name, "PASS" if qualified or name not in {"LOW_SHARPE", "LOW_FITNESS"} else "FAIL",
                None, None, None,
            ) for name in (
                "LOW_SHARPE", "LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE", "CONCENTRATED_WEIGHT",
                "LOW_TURNOVER", "HIGH_TURNOVER", "MATCHES_COMPETITION", "SELF_CORRELATION",
            ))
            apply_backtest_detail(connection, snap.task.task_id, BacktestDetail(
                platform_alpha_id=f"alpha-{snap.task.task_id}", sharpe=sharpe, fitness=1.6,
                turnover=0.12, returns=0.08, drawdown=0.04, margin=0.001,
                book_size=20_000_000, pnl=100_000, checks=checks, grade=grade,
            ), observed_at=FINISHED)
            stats = tuple(
                BacktestYearlyStat(2019 + idx, 100_000, 20_000_000, 0.12, val, 0.08, 0.04, 0.001, 1.5, 100, 100, "IS")
                for idx, val in enumerate(yearly_sharpes)
            )
            completed = record_backtest_yearly_stats(connection, snap.task.task_id, stats, observed_at=FINISHED)
            save_submission_check(connection, SubmissionCheckRecord(
                snap.task.task_id, FINISHED,
                json.dumps({"is": {"checks": [{"name": c.name, "result": c.status} for c in checks]}}),
                None,
            ))
            save_pnl_series(connection, independent_series(completed.task.platform_alpha_id))
        if idea_family is not None:
            record_formula_idea(connection, FormulaIdeaRecord(
                completed.task.task_id, f"idea_{count}", idea_family, ("x",), "test"))
        return completed

    def _diverse_catalog(self):
        x, d = OperatorParameter("x", "expr"), OperatorParameter("d", "window")
        operators = (
            OperatorDefinition("rank", "t", ("REGULAR",), (x,), ("cross_sectional_normalization",), "signal"),
            OperatorDefinition("zscore", "t", ("REGULAR",), (x,), ("cross_sectional_normalization",), "signal"),
            OperatorDefinition("ts_mean", "t", ("REGULAR",), (x, d), ("time_series_smoothing",), "signal"),
            OperatorDefinition("ts_delta", "t", ("REGULAR",), (x, d), ("time_series_change",), "signal"),
        )
        fields = (
            FieldDefinition("close", "pv1", "Price Volume", None, "MATRIX", 1.0),
            FieldDefinition("open", "pv1", "Price Volume", None, "MATRIX", 1.0),
            FieldDefinition("volume", "pv1", "Price Volume", None, "MATRIX", 1.0),
            FieldDefinition("vwap", "pv1", "Price Volume", None, "MATRIX", 1.0),
            FieldDefinition("sales", "fnd6", "Fundamental", None, "MATRIX", 0.5),
            FieldDefinition("assets", "fnd6", "Fundamental", None, "MATRIX", 0.5),
        )
        return GenerationCatalog(CatalogContext("EQUITY", "USA", "TOP3000", 1), fields, operators,
                                 (WindowDefinition(5, "week"),))

    def test_four_term_parent_gets_no_ordinary_combo_while_three_term_parent_does(self):
        with open_database(self.database_path) as connection:
            parent4 = self._complete_formula(
                connection, "rank(close)+1.1*rank(open)+1.2*rank(volume)+1.3*rank(vwap)", grade="AVERAGE")
            parent3 = self._complete_formula(
                connection, "rank(close)+1.1*rank(open)+1.2*rank(volume)", grade="AVERAGE")
            companion = self._companion(connection)
            offered = self._offered(connection, (parent4, parent3))
        self.assertNotIn(parent4.task.platform_alpha_id, offered)
        self.assertEqual(offered[parent3.task.platform_alpha_id], [companion.task.platform_alpha_id])

    def test_catalog_diversity_filters_ordinary_companions_and_lineage_merges(self):
        catalog = self._diverse_catalog()
        with open_database(self.database_path) as connection:
            parent = self._complete_formula(connection, "rank(close)", sharpe=1.9, grade="GOOD")
            same_field_comp = self._complete_formula(
                connection, "ts_delta(close,5)", sharpe=1.2, qualified=False, idea_family="price_action")
            same_cat_comp = self._complete_formula(
                connection, "rank(open)", sharpe=1.1, qualified=False, idea_family="price_action")
            diff_cat_comp = self._complete_formula(
                connection, "rank(sales)", sharpe=1.0, qualified=False, idea_family="valuation")

            same_cat_merge = self._complete_formula(connection, "rank(vwap)", sharpe=1.6, grade="GOOD")
            reuse_field_merge = self._complete_formula(connection, "ts_mean(close,5)", sharpe=1.5, grade="GOOD")
            diff_cat_merge = self._complete_formula(connection, "rank(assets)", sharpe=1.4, grade="GOOD")

            ordinary_seen = {}
            merge_seen = []

            def capture(expression, parent_signal, companions, cat, **kwargs):
                if kwargs.get("limit") == 1:
                    merge_seen.extend(c.alpha_id for c in companions)
                else:
                    ordinary_seen[parent_signal.alpha_id] = [c.alpha_id for c in companions]
                return iter(())

            with patch("execution.combo_enhancement.iter_combo_enhancement_leaves", side_effect=capture):
                load_combo_enhancement_leaves(
                    connection, catalog, account_scope="group-account",
                    parents=(parent,), mutations=list_backtest_mutations(connection))

        self.assertEqual(ordinary_seen[parent.task.platform_alpha_id], [diff_cat_comp.task.platform_alpha_id])
        for blocked in (same_field_comp, same_cat_comp):
            self.assertNotIn(blocked.task.platform_alpha_id, ordinary_seen[parent.task.platform_alpha_id])
        self.assertEqual(merge_seen, [diff_cat_merge.task.platform_alpha_id])
        for blocked in (same_cat_merge, reuse_field_merge):
            self.assertNotIn(blocked.task.platform_alpha_id, merge_seen)

    def test_yearly_decaying_companions_and_merge_sources_are_filtered(self):
        with open_database(self.database_path) as connection:
            parent = self._complete_formula(
                connection, "rank(close)", sharpe=1.9, grade="GOOD",
                yearly_sharpes=(1.8, 1.9, 1.8, 2.0, 1.9),
            )
            decayed_comp = self._complete_formula(
                connection, "rank(open)", sharpe=1.4, qualified=False, idea_family="valuation",
                yearly_sharpes=(2.4, 2.2, 1.8, -0.1, 0.0),
            )
            steady_comp = self._complete_formula(
                connection, "rank(sales)", sharpe=1.0, qualified=False, idea_family="valuation",
                yearly_sharpes=(1.0, 1.1, 0.9, 1.0, 1.1),
            )
            decayed_merge = self._complete_formula(
                connection, "rank(vwap)", sharpe=1.6, grade="GOOD",
                yearly_sharpes=(2.5, 2.3, 2.1, -0.2, 0.1),
            )
            steady_merge = self._complete_formula(
                connection, "rank(assets)", sharpe=1.4, grade="GOOD",
                yearly_sharpes=(1.3, 1.4, 1.5, 1.4, 1.5),
            )

            ordinary_seen = {}
            merge_seen = []

            def capture(expression, parent_signal, companions, cat, **kwargs):
                if kwargs.get("limit") == 1:
                    merge_seen.extend(c.alpha_id for c in companions)
                else:
                    ordinary_seen[parent_signal.alpha_id] = [c.alpha_id for c in companions]
                return iter(())

            with patch("execution.combo_enhancement.iter_combo_enhancement_leaves", side_effect=capture):
                load_combo_enhancement_leaves(
                    connection, None, account_scope="group-account",
                    parents=(parent,), mutations=list_backtest_mutations(connection))

        self.assertEqual(ordinary_seen[parent.task.platform_alpha_id], [steady_comp.task.platform_alpha_id])
        self.assertEqual(merge_seen, [steady_merge.task.platform_alpha_id])


def test_additive_terms_look_through_reshapers_and_weights():
    from execution.combo_enhancement import additive_terms
    def terms(formula):
        return additive_terms(parse_formula(formula).expression)
    assert terms("rank(close)") == 1
    assert terms("rank(close)+3.3*rank(open)") == 2
    assert terms("zscore(zscore(rank(close)+3.3*rank(open))+0.18*zscore(volume))+0.1*zscore(vwap)") == 4
    assert terms("ts_mean(close+open,5)") == 1  # inside an operator the sum is one signal
