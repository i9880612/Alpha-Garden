import json
import unittest
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from execution.self_correlation import load_self_correlation_references
from persistence.backtests import get_backtest_task
from persistence.database import open_database
from persistence.submission_checks import SubmissionCheckRecord, save_submission_check
from persistence.submissions import PlatformSubmittedAlphaRecord, list_formal_submission_attempts
from tests.execution import test_submission_runner as fixture
from worldquant.backtests import STANDARD_REGULAR_CHECK_NAMES


class SelfCorrelationReferenceTests(unittest.TestCase):
    def test_local_repair_requires_every_peer_and_respects_the_evidence_cutoff(self):
        from persistence.pnl import save_pnl_series
        from tests.learning.test_seed_correlation import independent_series

        setup = fixture.SubmissionQueueRunnerTests()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        tasks, _ = setup._completed_run(("rank(close)",))
        observed = "2026-09-04T00:08:00+00:00"
        later = "2026-09-04T00:09:00+00:00"
        payload = {"source": "local", "is": {"checks": [
            {"name": name, "result": "FAIL" if name == "SELF_CORRELATION" else "PASS"}
            for name in STANDARD_REGULAR_CHECK_NAMES]}}
        with open_database(setup.database_path) as connection:
            connection.execute("DELETE FROM submission_checks")
            connection.execute("DELETE FROM platform_pnl_series")
            save_submission_check(connection, SubmissionCheckRecord(tasks[0], observed, json.dumps(payload), None))
            parent = get_backtest_task(connection, tasks[0])
            refs = tuple(PlatformSubmittedAlphaRecord("group-account", key, expr, "ACTIVE", observed, False,
                {"settings": json.loads(parent.task.settings_json), "is": {"sharpe": sharpe}}, observed)
                for key, expr, sharpe in (("a", "rank(open)", 1.6), ("b", "rank(high)", 2)))
            curve = replace(independent_series(parent.task.platform_alpha_id), observed_at=observed)
            save_pnl_series(connection, curve)
            save_pnl_series(connection, replace(curve, platform_alpha_id="a"))

            def selected(at):
                return load_self_correlation_references(connection, parents=(parent,), submitted_alphas=refs,
                    account_scope="group-account", observed_at=datetime.fromisoformat(at))

            self.assertEqual(selected(observed), ())
            save_pnl_series(connection, replace(curve, platform_alpha_id="b", observed_at=later))
            self.assertEqual(selected(observed), ())
            [repair] = selected(later)
            self.assertEqual([b.reference_id for b in repair.blockers], ["b", "a"])
            self.assertEqual(repair.required_sharpe, 2.2)
            self.assertEqual(list_formal_submission_attempts(connection), ())

    def test_prequeue_sc_failure_supplies_repair_evidence_without_a_submission_attempt(self):
        setup = fixture.SubmissionQueueRunnerTests()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        tasks, _ = setup._completed_run(("rank(close)",))
        observed = "2026-09-04T00:08:00+00:00"
        payload = {"is": {
            "checks": [{"name": name, "result": "FAIL" if name == "SELF_CORRELATION" else "PASS",
                        "value": .9, "limit": .7} for name in STANDARD_REGULAR_CHECK_NAMES],
            "selfCorrelated": {"max": .9, "schema": {"properties": [{"name": "id"}, {"name": "correlation"}]},
                               "records": [["conflict-alpha", .9]]},
        }}
        with open_database(setup.database_path) as connection:
            connection.execute("DELETE FROM submission_checks")
            save_submission_check(connection, SubmissionCheckRecord(tasks[0], observed, json.dumps(payload), None))
            parent = get_backtest_task(connection, tasks[0])
            reference = PlatformSubmittedAlphaRecord("group-account", "conflict-alpha", "rank(open)",
                "ACTIVE", "2026-09-01T00:00:00+00:00", False,
                {"settings": json.loads(parent.task.settings_json), "is": {"sharpe": 2.0}}, observed)
            original_settings = parent.task.settings_json
            for settings in (json.loads(original_settings),
                             {**json.loads(original_settings), "neutralization": "SUBINDUSTRY", "truncation": .05}):
                with self.subTest(settings=settings):
                    selected = load_self_correlation_references(connection, parents=(parent,),
                        submitted_alphas=(replace(reference, raw_payload={"settings": settings, "is": {"sharpe": 2.0}}),),
                        account_scope="group-account", observed_at=datetime.fromisoformat(observed))
                    self.assertEqual(len(selected), 1)
                    self.assertEqual((selected[0].parent_task_id, selected[0].formula, selected[0].correlation),
                                     (tasks[0], "rank(open)", .9))
                    self.assertEqual(get_backtest_task(connection, tasks[0]).task.settings_json, original_settings)
            self.assertEqual(list_formal_submission_attempts(connection), ())
            # A newer transport error must invalidate current repair permission in both readers.
            from execution.self_correlation import load_action_check_evidence
            attempt = SimpleNamespace(task_id=tasks[0], check_observed_at=observed,
                                      check_payload_json=json.dumps(payload), status="ineligible")
            latest = "2026-09-04T00:09:00+00:00"
            save_submission_check(connection, SubmissionCheckRecord(tasks[0], latest, None, "read_error", 2))
            with patch("execution.self_correlation.list_formal_submission_attempts", return_value=(attempt,)):
                self.assertEqual(load_self_correlation_references(connection, parents=(parent,),
                    submitted_alphas=(reference,), account_scope="group-account",
                    observed_at=datetime.fromisoformat(latest)), ())
                facts = load_action_check_evidence(connection, account_scope="group-account",
                    evidence_cutoff=datetime.fromisoformat(latest))
                self.assertEqual(facts[0].status, "PENDING")
            self.assertEqual(load_self_correlation_references(connection, parents=(parent,),
                submitted_alphas=(reference,), account_scope="other-account", observed_at=datetime.fromisoformat(observed)), ())
