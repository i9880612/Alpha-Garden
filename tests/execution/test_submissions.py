import unittest
from datetime import datetime, timedelta

from execution.driver import advance_automated_run
from execution.runner import run_automated_run
from persistence.database import open_database
from persistence.submissions import list_formal_submission_attempts
from tests.execution import test_driver as fixture
from tests.execution.test_runner import FakeTime
from worldquant.client import WorldQuantRequestError
from worldquant.submissions import AlphaDetailObservation, FormalCheckObservation


class AutomatedSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.AutomatedRunDriverTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.db = self.fixture.database_path

    def test_unavailable_pre_submission_detail_does_not_hold_the_queue(self):
        self._assert_pre_submission_wait_is_bounded("detail")

    def test_automatic_confirmation_keeps_throttle_across_reconciliation(self):
        run_id = self.fixture._prepare_run(automatic_submissions_enabled=True, max_pending_seconds=60)
        clock = FakeTime("2026-08-30T00:01:31+08:00")
        errors = []

        class Limited(fixture.DriverClient):
            def authenticate(self):
                self.calls.append("authenticate")
                self.authenticated = True

            def fetch_alpha_detail(self, *, platform_alpha_id):
                if self.formal_submission_ids and not errors:
                    errors.append(clock.now())
                    raise WorldQuantRequestError("detail", status_code=429, retryable=True,
                                                 outcome_unknown=False, retry_after_seconds=600)
                return super().fetch_alpha_detail(platform_alpha_id=platform_alpha_id)

        client = Limited(self.fixture._accepted())
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(run_id, ("rank(close)",), created_at="2026-08-30T00:01:30+08:00")

        def run():
            return run_automated_run(self.db, client, run_id, clock=clock.now, waiter=clock.wait)

        self.assertEqual(run().run.stop_reason, "submission_reconciliation_required")
        self.assertEqual(clock.now(), errors[0])
        client.authenticated = False
        clock.advance(599)
        before = list(client.calls)
        run()
        self.assertEqual(client.calls, before)
        clock.advance(1)
        run()
        self.assertEqual(len(client.formal_submission_ids), 1)
        with open_database(self.db) as connection:
            self.assertEqual(list_formal_submission_attempts(connection)[0].status, "submitted")

    def test_automatic_confirmation_throttle_stops_on_request_budget(self):
        run_id = self.fixture._prepare_run(automatic_submissions_enabled=True, max_pending_seconds=600)
        clock = FakeTime("2026-08-30T00:01:31+08:00")
        reads = []

        class Limited(fixture.DriverClient):
            def fetch_alpha_detail(self, *, platform_alpha_id):
                if self.formal_submission_ids:
                    reads.append(clock.now())
                    raise WorldQuantRequestError("detail", status_code=429, retryable=True, outcome_unknown=False)
                return super().fetch_alpha_detail(platform_alpha_id=platform_alpha_id)

        client = Limited(self.fixture._accepted())
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(run_id, ("rank(close)",), created_at="2026-08-30T00:01:30+08:00")
        result = run_automated_run(self.db, client, run_id, clock=clock.now, waiter=clock.wait)
        self.assertEqual(result.run.stop_reason, "submission_reconciliation_required")
        self.assertEqual(len(client.formal_submission_ids), 1)
        self.assertEqual(len(reads), 3)
        self.assertTrue(all((b - a).total_seconds() >= 60 for a, b in zip(reads, reads[1:])))

    def test_repeated_refusals_consume_automatic_post_retry_budget(self):
        run_id = self.fixture._prepare_run(automatic_submissions_enabled=True, max_pending_seconds=600)
        clock = FakeTime("2026-08-30T00:01:31+08:00")
        client = fixture.DriverClient(self.fixture._accepted())
        client.formal_submit_error = WorldQuantRequestError(
            "worldquant_formal_submission_http_error", status_code=429, retryable=True, outcome_unknown=False)
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(run_id, ("rank(close)",), created_at="2026-08-30T00:01:30+08:00")
        result = run_automated_run(self.db, client, run_id, clock=clock.now, waiter=clock.wait)
        self.assertEqual(result.run.stop_reason, "request_failure_limit_reached")
        self.assertEqual(len(client.formal_submission_ids), 3)

    def test_automatic_post_throttle_defers_fresh_check_until_retry_after(self):
        run_id = self.fixture._prepare_run(automatic_submissions_enabled=True, max_pending_seconds=300)
        time = FakeTime("2026-08-30T00:01:31+08:00")
        events = []

        class Throttled(fixture.DriverClient):
            def fetch_formal_submission_check(self, *, platform_alpha_id):
                events.append(("check", time.now()))
                return super().fetch_formal_submission_check(platform_alpha_id=platform_alpha_id)

            def submit_formal_alpha(self, *, platform_alpha_id):
                events.append(("post", time.now()))
                if len(events) == 2:
                    raise WorldQuantRequestError("worldquant_formal_submission_http_error",
                        status_code=429, retryable=True, outcome_unknown=False, retry_after_seconds=120)
                return super().submit_formal_alpha(platform_alpha_id=platform_alpha_id)

        client = Throttled(self.fixture._accepted())
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(run_id, ("rank(close)",), created_at="2026-08-30T00:01:30+08:00")
        result = run_automated_run(self.db, client, run_id, clock=time.now, waiter=time.wait)
        self.assertEqual(result.run.status, "completed")
        self.assertEqual([kind for kind, _ in events], ["check", "post", "check", "post"])
        self.assertGreaterEqual((events[2][1] - events[1][1]).total_seconds(), 120)

    def test_pending_check_releases_queue_without_breaking_retry_after(self):
        self._assert_pre_submission_wait_is_bounded("check")

    def test_missing_alpha_does_not_block_independent_automatic_submission(self):
        self._assert_pre_submission_wait_is_bounded("missing_detail")

    def test_lower_grade_does_not_block_independent_automatic_submission(self):
        self._assert_pre_submission_wait_is_bounded("grade")

    def test_rejected_login_releases_post_claim_then_renews_before_sending(self):
        run_id = self.fixture._prepare_run(max_pending_seconds=60,
                                          automatic_submissions_enabled=True)
        class ExpiringClient(fixture.DriverClient):
            authenticated = False
            rejected_once = False

            def authenticate(self):
                self.calls.append("authenticate")
                self.authenticated = True

            def submit_formal_alpha(self, *, platform_alpha_id):
                if not self.rejected_once:
                    self.rejected_once = True
                    self.authenticated = False
                    self.calls.append("rejected_login")
                    raise WorldQuantRequestError("worldquant_authentication_expired",
                        status_code=401, retryable=True, outcome_unknown=False)
                return super().submit_formal_alpha(platform_alpha_id=platform_alpha_id)
        client = ExpiringClient(self.fixture._accepted())
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(run_id, ("rank(close)",),
                                       created_at="2026-08-30T00:01:30+08:00")
        time = FakeTime("2026-08-30T00:01:31+08:00")
        result = run_automated_run(self.db, client, run_id, clock=time.now, waiter=time.wait)
        self.assertEqual(result.run.status, "completed")
        self.assertEqual(client.calls.count("authenticate"), 2)
        self.assertEqual(client.calls.count("rejected_login"), 1)
        self.assertEqual(len(client.formal_submission_ids), 1)
        with open_database(self.db) as connection:
            attempts = list_formal_submission_attempts(connection, run_id=run_id)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0].status, "submitted")
        report = self.db.with_name("submitted-formulas.md").read_text(encoding="utf-8")
        self.assertIn("共 **1** 条", report)
        self.assertIn(f"| {client.formal_submission_ids[0]} |", report)

    def _assert_pre_submission_wait_is_bounded(self, blocked_phase):
        run_id = self.fixture._prepare_run(
            max_cycles=-1, max_backtests=0, backtest_count=2,
            max_pending_seconds=20, automatic_submissions_enabled=True,
        )
        class BlockingClient(fixture.DriverClient):
            blocked_alpha = None
            blocked_check_reads = 0

            def fetch_alpha_detail(self, *, platform_alpha_id):
                if platform_alpha_id == self.blocked_alpha and blocked_phase == "missing_detail":
                    raise WorldQuantRequestError(
                        "worldquant_alpha_detail_http_error", status_code=404,
                        retryable=False, outcome_unknown=False,
                    )
                if platform_alpha_id == self.blocked_alpha and blocked_phase == "detail":
                    raise WorldQuantRequestError(
                        "worldquant_alpha_detail_http_error", status_code=503,
                        retryable=True, outcome_unknown=False,
                    )
                if platform_alpha_id == self.blocked_alpha and blocked_phase == "grade":
                    observation = super().fetch_alpha_detail(platform_alpha_id=platform_alpha_id)
                    return AlphaDetailObservation(dict(observation.payload, grade="EXCELLENT"))
                return super().fetch_alpha_detail(platform_alpha_id=platform_alpha_id)

            def fetch_formal_submission_check(self, *, platform_alpha_id):
                if platform_alpha_id == self.blocked_alpha and blocked_phase == "check":
                    self.blocked_check_reads += 1
                    return FormalCheckObservation({}, 600)
                return super().fetch_formal_submission_check(platform_alpha_id=platform_alpha_id)

        client = BlockingClient(self.fixture._accepted("one"), self.fixture._accepted("two"))
        self.fixture._advance(client, minute=1)
        self.fixture._prepare_backtests(
            run_id, ("rank(close)", "rank(open)"), created_at="2026-08-30T00:01:30+08:00",
        )
        observed = datetime.fromisoformat("2026-08-30T00:01:31+08:00")
        blocked_at = None
        for _ in range(120):
            advanced = advance_automated_run(self.db, client, run_id, observed_at=observed.isoformat())
            self.assertEqual(advanced.run.status, "running")
            with open_database(self.db) as connection:
                attempts = list_formal_submission_attempts(connection, run_id=run_id)
                if attempts and client.blocked_alpha is None:
                    first = attempts[0]
                    client.blocked_alpha = connection.execute(
                        "SELECT platform_alpha_id FROM backtest_tasks WHERE task_id=?", (first.task_id,),
                    ).fetchone()[0]
                    blocked_at = observed
            if len(attempts) == 2 and any(item.status == "submitted" for item in attempts):
                break
            if blocked_at is not None:
                self.assertLess((observed - blocked_at).total_seconds(), 50,
                                "one candidate blocked the independent submission queue")
            observed += timedelta(seconds=max(1, advanced.retry_after_seconds or 0))
        self.assertEqual(len(attempts), 2)
        expired = next(item for item in attempts if item.task_id == first.task_id)
        self.assertEqual(expired.status, "ineligible" if blocked_phase == "grade" else "failed")
        self.assertEqual(expired.failure_code,
                         "formal_submission_grade_below_target:EXCELLENT" if blocked_phase == "grade" else
                         "formal_submission_read_failed:worldquant_alpha_detail_http_error"
                         if blocked_phase == "missing_detail" else "formal_submission_check_timeout")
        self.assertIsNone(expired.submission_claimed_at)
        self.assertEqual(len(client.formal_submission_ids), 1)
        self.assertNotIn(client.blocked_alpha, client.formal_submission_ids)
        if blocked_phase == "check":
            self.assertEqual(client.blocked_check_reads, 1)


class SelfCorrelationDriftTests(unittest.TestCase):
    def _report(self, payload, local):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from execution.submissions import report_self_correlation_drift
        from persistence.database import open_database
        from persistence.schema import initialize_database_schema
        with tempfile.TemporaryDirectory() as directory:
            path = __import__("pathlib").Path(directory) / "drift.sqlite3"
            with open_database(path) as connection:
                initialize_database_schema(connection)
            snapshot = SimpleNamespace(task=SimpleNamespace(account_scope="a", platform_alpha_id="alpha-x"))
            with patch("execution.submissions.assess_seed_correlation",
                       return_value=SimpleNamespace(maximum=local)), \
                 self.assertLogs("execution.progress", level="INFO") as logs:
                gap = report_self_correlation_drift(path, snapshot, payload)
                import logging
                logging.getLogger("execution.progress").info("end")
        return gap, logs.output

    @staticmethod
    def _payload(value):
        return {"is": {"checks": [{"name": "SELF_CORRELATION", "result": "PASS", "limit": 0.7,
                                   "value": value}]}}

    def test_a_gap_above_five_hundredths_is_flagged(self):
        gap, output = self._report(self._payload(0.62), 0.50)
        self.assertAlmostEqual(gap, 0.12)
        self.assertTrue(any("WARNING" in line and "SC 对账" in line for line in output))

    def test_a_small_gap_is_only_noted(self):
        gap, output = self._report(self._payload(0.52), 0.50)
        self.assertAlmostEqual(gap, 0.02)
        self.assertFalse(any("WARNING" in line for line in output))
        self.assertTrue(any("SC 对账" in line for line in output))

    def test_nothing_to_compare_is_silent(self):
        self.assertIsNone(self._report({"is": {"checks": []}}, 0.5)[0])
        self.assertIsNone(self._report(self._payload(0.5), None)[0])
