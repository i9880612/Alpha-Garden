import math
from unittest.mock import Mock

import pytest

from execution.backtests import (
    apply_backtest_detail, prepare_backtest_task, record_backtest_yearly_stats, record_submission_accepted,
)
from execution.seed_evidence import capture_next_seed_series
from execution.seeds import load_signal_frontiers, synchronize_signal_seeds
from persistence.backtests import BacktestMutationRecord, create_backtest_mutation
from persistence.database import open_database
from persistence.formula_ideas import FormulaIdeaRecord, initialize_formula_idea_schema, record_formula_idea
from persistence.pnl import list_pnl_series, save_pnl_series
from persistence.seeds import list_signal_seeds
from persistence.submissions import PlatformSubmittedAlphaRecord, record_platform_submitted_alphas
from tests.execution import test_seeds as seed_tests
from tests.learning.test_seed_correlation import series
from worldquant.client import WorldQuantRequestError
from worldquant.backtests import (
    BacktestCheck, BacktestDetail, BacktestYearlyStat, STANDARD_REGULAR_CHECK_NAMES, WorldQuantProtocolError,
)
from worldquant.pnl import PnlObservation


@pytest.fixture
def pending_seed():
    case = seed_tests.SignalSeedExecutionTests()
    case.setUp()
    with open_database(case.database_path) as connection:
        snapshot = case._completed(connection, "rank(close)", "1", 1.2, 0.8, capture_pnl=False)
        payload = {"id": "reference", "status": "ACTIVE", "hidden": False,
                   "dateSubmitted": "2026-09-01T00:00:00+00:00", "regular": {"code": "rank(reference)"}}
        record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
            "group-account", "reference", "rank(reference)", "ACTIVE", payload["dateSubmitted"],
            False, payload, "2026-09-09T00:00:00+00:00"),))
    yield case, snapshot
    case.doCleanups()


def advance(case, snapshot, client, observed="2026-09-09T00:00:00+00:00"):
    return capture_next_seed_series(case.database_path, client, account_scope="group-account",
                                   observed_at=observed, candidate_task_ids=(snapshot.task.task_id,))


def test_pnl_collection_admits_only_after_all_pairs_and_reuses_captured_data(pending_seed, caplog):
    case, snapshot = pending_seed
    caplog.set_level("INFO", logger="execution.progress")
    client = Mock()
    observations = iter([
        PnlObservation(series("reference", [math.sin(i) for i in range(300)]).points),
        PnlObservation(series("child", [math.cos(i) for i in range(300)]).points),
    ])
    def fetch_pnl(*, platform_alpha_id):
        record = caplog.records[-1]
        assert f"[PnL采集] {platform_alpha_id} 开始获取每日曲线" in record.getMessage()
        assert not getattr(record, "transient", False)  # Must reach the web log handler before the request finishes.
        return next(observations)
    client.fetch_pnl.side_effect = fetch_pnl
    assert advance(case, snapshot, client) == 0
    assert "每日曲线已保存" in caplog.messages[-1]
    with open_database(case.database_path) as connection:
        assert list_signal_seeds(connection) == ()
    assert advance(case, snapshot, client) == 0
    assert "每日曲线已保存" in caplog.messages[-1]
    with open_database(case.database_path) as connection:
        assert tuple(s.root_task_id for s in list_signal_seeds(connection)) == (snapshot.task.task_id,)
        assert load_signal_frontiers(connection).active_branch_task_ids == (snapshot.task.task_id,)
    count = len(caplog.records)
    assert advance(case, snapshot, client) is None
    assert len(caplog.records) == count
    assert client.fetch_pnl.call_count == 2
    client.submit_backtest.assert_not_called()
    client.submit_formal_alpha.assert_not_called()


def test_pending_pnl_does_not_spin_or_admit_and_can_resume_after_cooldown(pending_seed, caplog):
    case, snapshot = pending_seed
    client = Mock()
    client.fetch_pnl.return_value = PnlObservation(None, 30.0)
    assert advance(case, snapshot, client) == 30
    assert "暂未就绪，证据待定，600 秒后可重试" in caplog.messages[-1]
    assert "获取完成" not in caplog.text
    assert advance(case, snapshot, client, "2026-09-09T00:00:30+00:00") == 30
    assert advance(case, snapshot, client, "2026-09-09T00:01:00+00:00") is None
    with open_database(case.database_path) as connection:
        assert not list_signal_seeds(connection)
        assert all(p.points is None for p in list_pnl_series(connection))
    assert advance(case, snapshot, client, "2026-09-09T00:10:01+00:00") == 30


def test_failed_request_does_not_fail_seed_or_research_batch(pending_seed, caplog):
    case, snapshot = pending_seed
    client = Mock()
    client.fetch_pnl.side_effect = WorldQuantRequestError("pnl_network_error", retryable=True,
                                                       outcome_unknown=False, retry_after_seconds=45)
    assert advance(case, snapshot, client) == 45
    assert "读取失败（pnl_network_error），证据待定，600 秒后可重试" in caplog.messages[-1]
    with open_database(case.database_path) as connection:
        assert not list_signal_seeds(connection)
        record = list_pnl_series(connection)[0]
        assert record.points is None and record.retry_not_before is not None


@pytest.mark.parametrize("status", (401, 403, 429))
def test_account_errors_escape_without_recording_an_object_retry(pending_seed, status):
    case, snapshot = pending_seed
    client = Mock()
    client.fetch_pnl.side_effect = WorldQuantRequestError("pnl_account_error", status_code=status,
        retryable=status == 429, outcome_unknown=False, retry_after_seconds=120)
    with pytest.raises(WorldQuantRequestError) as raised:
        advance(case, snapshot, client)
    assert raised.value.status_code == status
    with open_database(case.database_path) as connection:
        assert list_pnl_series(connection) == ()


def checked_result(
    connection,
    identity,
    *,
    failed_check=None,
    failed_checks=None,
    sharpe=1.5,
    fitness=1.2,
    returns=0.08,
    finished=None,
    formula=None,
):
    minute = int(identity) if str(identity).isdigit() else 0
    if finished is None:
        created_at = f"2026-09-01T00:{minute:02d}:00+00:00"
        accepted_at = f"2026-09-01T00:{minute:02d}:10+00:00"
        observed_at = f"2026-09-01T00:{minute:02d}:20+00:00"
    else:
        created_at = accepted_at = observed_at = finished
    failed = set(failed_checks) if failed_checks is not None else ({failed_check} if failed_check else set())
    task = prepare_backtest_task(connection, account_scope="group-account", formula=formula or f"ts_mean(close,{identity})",
                                 settings={"delay": 1}, created_at=created_at)
    record_submission_accepted(connection, task.task.task_id, remote_id=f"simulation_{identity}",
                               observed_at=accepted_at)
    checks = tuple(BacktestCheck(name, "PENDING" if name == "SELF_CORRELATION" else
                                 "FAIL" if name in failed else "PASS", None, None, None)
                   for name in sorted(STANDARD_REGULAR_CHECK_NAMES))
    apply_backtest_detail(connection, task.task.task_id, BacktestDetail(
        platform_alpha_id=f"alpha_{identity}", sharpe=sharpe, fitness=fitness, turnover=0.12, returns=returns,
        drawdown=0.04, margin=0.001, book_size=20_000_000, pnl=100_000, checks=checks, grade="GOOD",
    ), observed_at=observed_at)
    return record_backtest_yearly_stats(connection, task.task.task_id, (
        BacktestYearlyStat(2023, 100_000, 20_000_000, 0.12, sharpe, returns, 0.04, 0.001, fitness, 100, 100, "IS"),
    ), observed_at=observed_at)


def test_every_completed_result_collects_pnl_including_failed_quality(pending_seed):
    case, root = pending_seed
    with open_database(case.database_path) as connection:
        initialize_formula_idea_schema(connection)
        eligible = checked_result(connection, "7")
        seed_failed = checked_result(connection, "8", failed_check="LOW_FITNESS")
        companion = checked_result(
            connection, "9", failed_checks={"LOW_SHARPE", "LOW_FITNESS"}, sharpe=0.8, fitness=0.5,
        )
        record_formula_idea(connection, FormulaIdeaRecord(
            companion.task.task_id, "reversal", "price_action", ("close",), "h",
        ))
        cured_child = checked_result(
            connection, "10", failed_checks={"LOW_SHARPE", "LOW_FITNESS"}, sharpe=0.95, fitness=0.7, returns=0.09,
        )
        create_backtest_mutation(connection, BacktestMutationRecord(
            cured_child.task.task_id, companion.task.task_id, "field_swap", "formula",
            companion.task.formula, cured_child.task.formula,
        ))
        checked_result(
            connection, "11", failed_checks={"LOW_SHARPE", "LOW_FITNESS"}, sharpe=0.4, fitness=0.2,
        )
        checked_result(
            connection, "12", failed_check="LOW_FITNESS", sharpe=1.5, fitness=1.2,
            finished="2026-07-01T00:00:00+00:00",
        )
    client = Mock()
    client.fetch_pnl.side_effect = lambda *, platform_alpha_id: PnlObservation(
        series(platform_alpha_id, [math.sin(i) for i in range(300)]).points)
    results = [capture_next_seed_series(case.database_path, client, account_scope="group-account",
                                        observed_at="2026-09-09T00:00:00+00:00", candidate_task_ids=())
               for _ in range(7)]
    assert results == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None]
    assert [call.kwargs["platform_alpha_id"] for call in client.fetch_pnl.call_args_list] == [
        "reference",
        root.task.platform_alpha_id,
        eligible.task.platform_alpha_id,
        seed_failed.task.platform_alpha_id,
        companion.task.platform_alpha_id,
        cured_child.task.platform_alpha_id,
    ]
    client.fetch_formal_submission_check.assert_not_called()
    client.submit_formal_alpha.assert_not_called()


def test_backfill_selection_does_not_decode_unrelated_curves(pending_seed, monkeypatch):
    case, _ = pending_seed
    with open_database(case.database_path) as connection:
        candidate = checked_result(connection, "7")
        save_pnl_series(connection, series("unrelated", [math.sin(i) for i in range(300)]))
    def forbid_curve_load(*args, **kwargs):
        pytest.fail("choosing the next missing curve only requires capture states")
    monkeypatch.setattr("execution.seeds.list_pnl_series", forbid_curve_load)
    client = Mock()
    client.fetch_pnl.return_value = PnlObservation(None, 0)
    assert capture_next_seed_series(case.database_path, client, account_scope="group-account",
        observed_at="2026-09-09T00:00:00+00:00", candidate_task_ids=(candidate.task.task_id,)) == 0
    client.fetch_pnl.assert_called_once_with(platform_alpha_id="reference")


def test_sc_research_collects_failed_candidate_evidence_without_historical_backfill(pending_seed):
    case, _ = pending_seed
    with open_database(case.database_path) as connection:
        checked_result(connection, "7")
        candidate = checked_result(connection, "8", failed_check="LOW_FITNESS")
    client = Mock()
    client.fetch_pnl.side_effect = lambda *, platform_alpha_id: PnlObservation(
        series(platform_alpha_id, [math.cos(i) for i in range(300)]).points)
    ids = (candidate.task.task_id,)
    outcomes = [capture_next_seed_series(case.database_path, client, account_scope="group-account",
        observed_at="2026-09-09T00:00:00+00:00", candidate_task_ids=ids, research_task_ids=ids)
        for _ in range(3)]
    assert outcomes == [0.0, 0.0, None]
    assert [call.kwargs["platform_alpha_id"] for call in client.fetch_pnl.call_args_list] == [
        "reference", candidate.task.platform_alpha_id]
    with open_database(case.database_path) as connection:
        assert {s.platform_alpha_id for s in list_pnl_series(connection)} == {"reference", "alpha_8"}
        assert not list_signal_seeds(connection)
    client.submit_formal_alpha.assert_not_called()


@pytest.mark.parametrize("admit_seeds", [True, False])
def test_backfill_resumes_after_cooldown_without_blocking_other_candidates(pending_seed, admit_seeds):
    case, _ = pending_seed
    with open_database(case.database_path) as connection:
        first, second = (checked_result(connection, identity) for identity in ("7", "8"))
    attempts = {}

    def fetch_pnl(*, platform_alpha_id):
        attempts[platform_alpha_id] = attempts.get(platform_alpha_id, 0) + 1
        if platform_alpha_id == first.task.platform_alpha_id and attempts[platform_alpha_id] == 1:
            raise WorldQuantRequestError("pnl_network_error", retryable=True, outcome_unknown=False)
        if platform_alpha_id == "reference":
            increments = [math.sin(i) for i in range(300)]
        elif platform_alpha_id == first.task.platform_alpha_id:
            increments = [math.sin(3 * i) for i in range(300)]
        else:
            increments = [math.cos(i) for i in range(300)]
        return PnlObservation(series(platform_alpha_id, increments).points)

    client = Mock()
    client.fetch_pnl.side_effect = fetch_pnl
    def capture(observed="2026-09-09T00:00:00+00:00"):
        return capture_next_seed_series(case.database_path, client, account_scope="group-account",
            observed_at=observed, candidate_task_ids=(first.task.task_id, second.task.task_id), admit_seeds=admit_seeds)

    assert [capture() for _ in range(5)] == [0.0, 0.0, 0.0, 0.0, None]
    with open_database(case.database_path) as connection:
        assert {s.root_task_id for s in list_signal_seeds(connection)} == (
            {second.task.task_id} if admit_seeds else set())
        failed = next(p for p in list_pnl_series(connection) if p.platform_alpha_id == first.task.platform_alpha_id)
        assert failed.points is None and failed.retry_not_before is not None
    assert capture("2026-09-09T00:10:01+00:00") == 0.0
    assert capture("2026-09-09T00:10:02+00:00") is None
    with open_database(case.database_path) as connection:
        assert {s.root_task_id for s in list_signal_seeds(connection)} == (
            {first.task.task_id, second.task.task_id} if admit_seeds else set())
    assert attempts == {"reference": 1, "alpha_1": 1, first.task.platform_alpha_id: 2, second.task.platform_alpha_id: 1}
    client.submit_backtest.assert_not_called()
    client.submit_formal_alpha.assert_not_called()


@pytest.mark.parametrize("add_blocking_reference", [False, True])
def test_final_seed_pass_uses_current_references_for_cached_candidate(pending_seed, add_blocking_reference):
    case, _ = pending_seed
    with open_database(case.database_path) as connection:
        cached, missing = (checked_result(connection, identity) for identity in ("7", "8"))
        save_pnl_series(connection, series(cached.task.platform_alpha_id,
                        [math.cos(i) for i in range(300)], account="group-account"))
    client = Mock()
    client.fetch_pnl.side_effect = lambda *, platform_alpha_id: PnlObservation(series(platform_alpha_id,
        [math.cos(i) if platform_alpha_id == "blocking" else math.sin(i) for i in range(300)]).points)
    def capture():
        return capture_next_seed_series(case.database_path, client, account_scope="group-account",
            observed_at="2026-09-09T00:00:00+00:00", candidate_task_ids=(cached.task.task_id, missing.task.task_id))
    assert capture() == 0.0  # First reference is now available; cached candidate has not been admitted.
    if add_blocking_reference:
        with open_database(case.database_path) as connection:
            record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
                "group-account", "blocking", "rank(blocking)", "ACTIVE", "2026-09-08T00:00:00+00:00", False,
                {"id": "blocking", "status": "ACTIVE", "hidden": False,
                 "dateSubmitted": "2026-09-08T00:00:00+00:00", "regular": {"code": "rank(blocking)"},
                 "is": {"sharpe": 1.5}}, "2026-09-09T00:00:00+00:00"),))
        assert capture() == 0.0
    assert [capture() for _ in range(3)] == [0.0, 0.0, None]
    with open_database(case.database_path) as connection:
        assert {s.root_task_id for s in list_signal_seeds(connection)} == (
            set() if add_blocking_reference else {cached.task.task_id})
    assert {call.kwargs["platform_alpha_id"] for call in client.fetch_pnl.call_args_list} == {
        "reference", "alpha_1", missing.task.platform_alpha_id} | ({"blocking"} if add_blocking_reference else set())


def test_protocol_error_is_deferred_but_unrelated_program_error_is_not_swallowed(pending_seed):
    case, snapshot = pending_seed
    client = Mock()
    client.fetch_pnl.side_effect = WorldQuantProtocolError("worldquant_pnl_response_invalid")
    assert advance(case, snapshot, client) == 0
    with open_database(case.database_path) as connection:
        assert not list_signal_seeds(connection)
        assert list_pnl_series(connection)[0].points is None
    client.fetch_pnl.side_effect = ValueError("program_invariant_broken")
    with pytest.raises(ValueError, match="program_invariant_broken"):
        advance(case, snapshot, client, "2026-09-09T00:00:01+00:00")


def test_empty_submitted_baseline_still_collects_single_failed_quality_curve():
    case = seed_tests.SignalSeedExecutionTests()
    case.setUp()
    try:
        with open_database(case.database_path) as connection:
            first = case._completed(connection, "rank(close)", "1", 1.3, 0.8, capture_pnl=False)
            assert synchronize_signal_seeds(connection) == ()
        client = Mock()
        client.fetch_pnl.return_value = PnlObservation(series("alpha_1", [math.sin(i) for i in range(300)]).points)
        assert capture_next_seed_series(case.database_path, client, account_scope="group-account",
            observed_at="2026-09-09T00:00:00+00:00") == 0.0
        client.fetch_pnl.assert_called_once_with(platform_alpha_id="alpha_1")
        with open_database(case.database_path) as connection:
            assert [s.root_task_id for s in list_signal_seeds(connection)] == [first.task.task_id]
            second = case._completed(connection, "rank(open)", "2", 1.3, 0.8, capture_pnl=False)
            assert synchronize_signal_seeds(connection, candidate_task_ids=(second.task.task_id,)) == ()
        assert capture_next_seed_series(case.database_path, client, account_scope="group-account",
            observed_at="2026-09-09T00:00:01+00:00") == 0.0
        assert capture_next_seed_series(case.database_path, client, account_scope="group-account",
            observed_at="2026-09-09T00:00:02+00:00") is None
        with open_database(case.database_path) as connection:
            assert len(list_pnl_series(connection)) == 2
            assert [s.root_task_id for s in list_signal_seeds(connection)] == [first.task.task_id]
        client.submit_backtest.assert_not_called()
        client.submit_formal_alpha.assert_not_called()
    finally:
        case.doCleanups()


@pytest.mark.parametrize("increments", ([1.0] * 300, [math.sin(i) for i in range(100)]))
def test_unusable_curve_does_not_admit_seed_without_submitted_references(increments):
    case = seed_tests.SignalSeedExecutionTests()
    case.setUp()
    try:
        with open_database(case.database_path) as connection:
            first = case._completed(connection, "rank(close)", "1", 1.3, 0.8, capture_pnl=False)
            save_pnl_series(connection, series(first.task.platform_alpha_id, increments, "group-account"))
            assert synchronize_signal_seeds(connection) == ()
    finally:
        case.doCleanups()


def test_missing_existing_seed_curve_keeps_new_root_pending_until_comparable():
    from persistence.seeds import SignalSeedRecord, create_signal_seed
    case = seed_tests.SignalSeedExecutionTests()
    case.setUp()
    try:
        with open_database(case.database_path) as connection:
            old = case._completed(connection, "rank(close)", "1", 1.3, 0.8, capture_pnl=False)
            create_signal_seed(connection, SignalSeedRecord(old.task.task_id, old.task.finished_at))
            new = case._completed(connection, "rank(open)", "2", 1.3, 0.8)
            assert synchronize_signal_seeds(connection) == ()
            save_pnl_series(connection, series(old.task.platform_alpha_id,
                [math.cos(i) for i in range(300)], "group-account"))
            assert [s.root_task_id for s in synchronize_signal_seeds(connection)] == [new.task.task_id]
    finally:
        case.doCleanups()


def test_admission_compares_current_parent_even_when_original_root_is_uncorrelated():
    case = seed_tests.SignalSeedExecutionTests()
    case.setUp()
    try:
        with open_database(case.database_path) as connection:
            root = case._completed(connection, "rank(close)", "1", 1.3, 0.8, capture_pnl=False)
            save_pnl_series(connection, series(root.task.platform_alpha_id,
                [math.cos(i) for i in range(300)], "group-account"))
            assert len(synchronize_signal_seeds(connection)) == 1
            parent = case._child(connection, root.task.task_id, "rank(open)", "2",
                sharpe=1.5, fitness=1.1, base_passed=True)
            save_pnl_series(connection, series(parent.task.platform_alpha_id,
                [math.sin(i) for i in range(300)], "group-account"))
            candidate = case._completed(connection, "rank(volume)", "3", 1.4, 0.8)
            assert synchronize_signal_seeds(connection, candidate_task_ids=(candidate.task.task_id,)) == ()
            assert [s.root_task_id for s in list_signal_seeds(connection)] == [root.task.task_id]
    finally:
        case.doCleanups()
