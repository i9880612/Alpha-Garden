from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from execution.backtests import cancel_unsubmitted_backtest_task
from execution.qualified_candidates import load_submittable_qualified_candidates, load_submission_opportunity_ids, load_qualified_evolution
from execution.qualified_archive import synchronize_qualified_alpha_archive
from execution.seeds import load_signal_frontiers, synchronize_signal_seeds
from persistence.database import open_database
from persistence.qualified_archive import archive_qualified_alpha
from persistence.pnl import list_pnl_series, save_pnl_series
from persistence.schema import initialize_database_schema
from persistence.submission_checks import SubmissionCheckRecord, save_submission_check
from persistence.submissions import PlatformSubmittedAlphaRecord, record_platform_submitted_alphas
from tests.execution.test_qualified_archive import (
    ARCHIVED, FINISHED, complete_candidate, exhausted_parent, prepare_candidate,
)
from worldquant.backtests import STANDARD_REGULAR_CHECK_NAMES
from tests.learning.test_seed_correlation import series


class SharedSubmissionPlanTests(unittest.TestCase):
    def test_one_listing_plans_each_variant_once_and_never_outside_it(self):
        from unittest.mock import patch
        import execution.qualified_candidates as qc
        calls = []
        def plan(connection, **arguments):
            calls.append(arguments["include_optimization"])
            return ("task",)
        connection = object()
        with patch.object(qc, "_plan_submission_opportunities", plan):
            with qc.shared_submission_plans():
                for include in (False, False, True, True):
                    self.assertEqual(qc.load_submission_opportunity_ids(
                        connection, account_scope="a", include_optimization=include), ("task",))
            self.assertEqual(calls, [False, True])
            qc.load_submission_opportunity_ids(connection, account_scope="a")
            qc.load_submission_opportunity_ids(connection, account_scope="a")
            self.assertEqual(calls, [False, True, False, False])


class ExhaustedQualifiedCandidatesTests(unittest.TestCase):
    def test_replaced_history_offers_lineage_peak_and_replans_after_submission(self):
        with open_database(self.database_path) as connection:
            a = complete_candidate(connection, prepare_candidate(connection), sharpe=1.5)
            b = complete_candidate(connection, prepare_candidate(connection, parent=a), sharpe=1.6)
            c = complete_candidate(connection, prepare_candidate(connection, parent=b), sharpe=1.7)
            for snapshot in (a, b, c):
                connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?", (snapshot.task.platform_alpha_id,))
                save_pnl_series(connection, series(snapshot.task.platform_alpha_id,
                    [math.sin(i) for i in range(300)], account="group-account"))
            synchronize_qualified_alpha_archive(connection, observed_at=ARCHIVED)
            before = connection.total_changes
            # c is still being optimized, so the weaker rungs wait in the archive
            # instead of being banked one after another through the ten-percent
            # rule; only the lineage peak is ever submitted.
            self.assertEqual([s.task.task_id for s in load_submittable_qualified_candidates(
                connection, account_scope="group-account")], [])
            self.assertEqual(connection.total_changes, before)
            self.assertEqual({r.task_id: r.remaining_attempts for r in load_qualified_evolution(connection)},
                             {a.task.task_id: 19, b.task.task_id: 19, c.task.task_id: 20})
            self.assertEqual(connection.total_changes, before)
            self.assertEqual({r.task_id: r.remaining_attempts for r in load_qualified_evolution(connection)},
                             {a.task.task_id: 19, b.task.task_id: 19, c.task.task_id: 20})
            record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
                "group-account", a.task.platform_alpha_id, a.task.formula, "ACTIVE", ARCHIVED, False,
                {"id": a.task.platform_alpha_id, "status": "ACTIVE", "dateSubmitted": ARCHIVED,
                 "hidden": False, "regular": {"code": a.task.formula}, "is": {"sharpe": 1.5}}, ARCHIVED),))
            self.assertEqual(load_submittable_qualified_candidates(connection, account_scope="group-account"), ())
            self.assertEqual(load_submission_opportunity_ids(connection, account_scope="group-account",
                                                            include_optimization=True), (c.task.task_id,))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "database.sqlite3"
        with open_database(self.database_path) as connection:
            initialize_database_schema(connection)

    def test_seed_optimization_rechecks_old_pass_without_spending_or_archiving(self):
        with open_database(self.database_path) as connection:
            first = complete_candidate(connection, prepare_candidate(connection), sharpe=1.5)
            exempt = complete_candidate(connection, prepare_candidate(connection), sharpe=1.65)
            synchronize_signal_seeds(connection)
            first_id, exempt_id = first.task.task_id, exempt.task.task_id
            def active():
                return set(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids)
            self.assertEqual(active(), {first_id, exempt_id})
            record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
                "group-account", "ref", "rank(open)", "ACTIVE", ARCHIVED, False,
                {"id": "ref", "status": "ACTIVE", "dateSubmitted": ARCHIVED, "hidden": False,
                 "regular": {"code": "rank(open)"}, "is": {"sharpe": 1.5}}, ARCHIVED),))
            before = connection.total_changes
            self.assertFalse(active())
            self.assertEqual({r.correlation_state for r in load_qualified_evolution(connection)}, {"pending"})
            self.assertEqual(connection.total_changes, before)
            x = [math.sin(i) for i in range(300)]
            for item in (first, exempt):
                connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?",
                                   (item.task.platform_alpha_id,))
                save_pnl_series(connection, series(item.task.platform_alpha_id, x, "group-account"))
            save_pnl_series(connection, series("ref", x, "group-account"))
            before = connection.total_changes
            self.assertEqual(active(), {exempt_id})
            self.assertEqual({r.task_id: (r.remaining_attempts, r.correlation_state)
                              for r in load_qualified_evolution(connection)},
                             {first_id: (20, "failed"), exempt_id: (20, "passed")})
            self.assertEqual(synchronize_qualified_alpha_archive(connection, observed_at=ARCHIVED), ())
            self.assertEqual(connection.total_changes, before)
            self.assertIn(first_id, load_signal_frontiers(connection).active_branch_task_ids)

    def test_qualified_branch_and_archive_agree_on_grade_and_current_sc(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), sharpe=1.7)
            synchronize_signal_seeds(connection)
            child = complete_candidate(connection, prepare_candidate(connection, parent=parent),
                                       grade="EXCELLENT", sharpe=1.5)
            self.assertEqual(load_signal_frontiers(connection).active_branch_task_ids, (child.task.task_id,))
            self.assertEqual(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids,
                             (child.task.task_id,))
            record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
                "group-account", "ref", "rank(open)", "ACTIVE", ARCHIVED, False,
                {"id": "ref", "status": "ACTIVE", "dateSubmitted": ARCHIVED, "hidden": False,
                 "regular": {"code": "rank(open)"}, "is": {"sharpe": 1.5}}, ARCHIVED),))
            x = [math.sin(i) for i in range(300)]
            connection.execute("DELETE FROM platform_pnl_series WHERE platform_alpha_id=?",
                               (child.task.platform_alpha_id,))
            save_pnl_series(connection, series(child.task.platform_alpha_id, x, "group-account"))
            save_pnl_series(connection, series("ref", x, "group-account"))
            self.assertEqual(load_signal_frontiers(connection).active_branch_task_ids, (parent.task.task_id,))
            self.assertEqual(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids,
                             (parent.task.task_id,))
            self.assertEqual(synchronize_qualified_alpha_archive(connection, observed_at=ARCHIVED), ())
            archive_qualified_alpha(connection, task_id=parent.task.task_id, archived_at=ARCHIVED)
            self.assertFalse(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids)
            self.assertNotIn(parent.task.task_id, load_signal_frontiers(connection).active_branch_task_ids)

    def test_optimization_and_archive_share_measured_duplicate_retirement_without_rewriting_results(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection))
            synchronize_signal_seeds(connection)
            child = complete_candidate(connection, prepare_candidate(connection, parent=parent))
            # A later observation prevents UUID ordering from deciding equal-quality ties.
            connection.execute("UPDATE backtest_tasks SET finished_at=? WHERE task_id=?",
                               (ARCHIVED, child.task.task_id))
            different = complete_candidate(connection, prepare_candidate(connection, parent=parent))
            for snapshot, phase in ((parent, 0), (child, 0.001), (different, 1)):
                connection.execute("DELETE FROM platform_pnl_series WHERE account_scope=? AND platform_alpha_id=?",
                                   ("group-account", snapshot.task.platform_alpha_id))
                save_pnl_series(connection, series(snapshot.task.platform_alpha_id,
                    [math.sin(i + phase) for i in range(300)], account="group-account"))
            before = connection.total_changes
            decisions = {r.task_id: r for r in load_qualified_evolution(connection)}
            self.assertEqual(decisions[child.task.task_id].replacement_task_id, parent.task.task_id)
            self.assertEqual(decisions[parent.task.task_id].remaining_attempts, 18)
            self.assertEqual(set(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids),
                             {parent.task.task_id, different.task.task_id})
            self.assertEqual(connection.total_changes, before)
            self.assertEqual(len(list_pnl_series(connection,
                platform_alpha_ids=frozenset({parent.task.platform_alpha_id}))), 1)
            self.assertEqual(list_pnl_series(connection, platform_alpha_ids=frozenset()), ())
            original_results = connection.execute("SELECT * FROM backtest_results ORDER BY task_id").fetchall()
            self.assertEqual({r.task_id for r in synchronize_qualified_alpha_archive(
                connection, observed_at=ARCHIVED)}, {child.task.task_id})
            self.assertEqual(connection.execute("SELECT * FROM backtest_results ORDER BY task_id").fetchall(), original_results)
            self.assertEqual(load_submittable_qualified_candidates(connection, account_scope="group-account"), ())

    def test_historical_archive_keeps_its_source_after_quality_order_changes(self):
        with open_database(self.database_path) as connection:
            parent = complete_candidate(connection, prepare_candidate(connection), grade="EXCELLENT")
            synchronize_signal_seeds(connection)
            child = complete_candidate(connection, prepare_candidate(connection, parent=parent),
                                       sharpe=1.8, grade="GOOD")
            self.assertEqual(synchronize_qualified_alpha_archive(connection, observed_at=ARCHIVED), ())
            # This archive was created when a higher-Sharpe child alone sufficed.
            archive_qualified_alpha(connection, task_id=parent.task.task_id, archived_at=ARCHIVED)
            before = connection.total_changes
            decisions = {r.task_id: r for r in load_qualified_evolution(connection)}
            previous = decisions[parent.task.task_id]
            self.assertTrue(previous.retired)
            self.assertIsNone(previous.replacement_task_id)
            self.assertEqual(previous.remaining_attempts, 19)
            self.assertEqual(load_signal_frontiers(connection, optimization_only=True).active_branch_task_ids,
                             (child.task.task_id,))
            for include in (True, False):
                self.assertEqual(load_submission_opportunity_ids(connection, account_scope="group-account",
                    include_optimization=include), (parent.task.task_id,))
            self.assertEqual(connection.total_changes, before)
            # A late check cannot retroactively explain an existing archive.
            connection.execute("UPDATE submission_checks SET observed_at=? WHERE task_id=?",
                               ("2026-09-03T00:00:00+00:00", child.task.task_id))
            for include in (True, False):
                self.assertNotIn(parent.task.task_id, load_submission_opportunity_ids(
                    connection, account_scope="group-account", include_optimization=include))

    def test_archived_retired_lineage_peaks_are_eligible_across_grades(self):
        with open_database(self.database_path) as connection:
            eligible = set()
            for grade in ("INFERIOR", "AVERAGE", "GOOD", "EXCELLENT", "SPECTACULAR", None):
                parent = exhausted_parent(connection, grade=grade)
                archive_qualified_alpha(connection, task_id=parent.task.task_id, archived_at=ARCHIVED)
                # INFERIOR/AVERAGE parents are superseded by their GOOD-graded
                # children: a lineage submits only its peak, ranked by the
                # standing grade, annual stability, Fitness and Sharpe order.
                if grade in {"GOOD", "EXCELLENT"}:
                    eligible.add(parent.task.task_id)
            nineteen = exhausted_parent(connection, attempts=19)
            cancelled = prepare_candidate(connection, parent=nineteen, start=False)
            cancel_unsubmitted_backtest_task(connection, cancelled.task.task_id, observed_at=FINISHED)
            pending = exhausted_parent(connection, attempts=19)
            prepare_candidate(connection, parent=pending)
            replaced = exhausted_parent(connection, attempts=0)
            complete_candidate(connection, prepare_candidate(connection, parent=replaced), sharpe=1.8)
            # The retired parent waits while its better child is still being optimized:
            # a lineage submits only its peak, so the weaker rung stays archived.
            for parent in (nineteen, pending, replaced):
                archive_qualified_alpha(connection, task_id=parent.task.task_id, archived_at=ARCHIVED)
            exhausted_parent(connection)  # Full budget and checks alone do not bypass archive membership.
            before = connection.total_changes
            selected = load_submittable_qualified_candidates(connection, account_scope="group-account")
            self.assertEqual({s.task.task_id for s in selected}, eligible)
            self.assertEqual(load_submittable_qualified_candidates(connection, account_scope="another-account"), ())
            self.assertEqual(connection.total_changes, before)

    def test_stale_archive_cannot_bypass_sc_checks_or_submitted_identity(self):
        with open_database(self.database_path) as connection:
            parent = exhausted_parent(connection)
            synchronize_qualified_alpha_archive(connection, observed_at=ARCHIVED)
            task_id = parent.task.task_id
            for state in ("FAIL", "PENDING", "MISSING", "PASS"):
                payload = {"is": {"checks": [
                    {"name": name, "result": state if name == "SELF_CORRELATION" else "PASS"}
                    for name in STANDARD_REGULAR_CHECK_NAMES
                    if not (name == "SELF_CORRELATION" and state == "MISSING")
                ]}}
                # Replace the independent platform observation, retaining original backtest evidence.
                connection.execute("DELETE FROM submission_checks WHERE task_id=?", (task_id,))
                save_submission_check(connection, SubmissionCheckRecord(task_id, ARCHIVED, json.dumps(payload), None))
                selected = load_submittable_qualified_candidates(connection, account_scope="group-account")
                self.assertEqual(len(selected), 1 if state == "PASS" else 0)
            record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
                account_scope="group-account", platform_alpha_id=parent.task.platform_alpha_id,
                formula=parent.task.formula, status="ACTIVE", date_submitted=ARCHIVED, hidden=False,
                raw_payload={"id": parent.task.platform_alpha_id, "status": "ACTIVE", "dateSubmitted": ARCHIVED,
                             "hidden": False, "regular": {"code": parent.task.formula}},
                observed_at=ARCHIVED,
            ),))
            self.assertEqual(load_submittable_qualified_candidates(connection, account_scope="group-account"), ())
