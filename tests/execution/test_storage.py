import hashlib
import sqlite3
from datetime import datetime, timezone

import pytest

from execution.backtests import (
    apply_backtest_detail, prepare_backtest_task, record_backtest_yearly_stats, record_submission_accepted,
)
from execution.process_lock import exclusive_run_process
from execution.storage import inspect_storage, preview_pnl_prune, prune_pnl_series, vacuum_storage
from generation.ideas import COMBO_TEMPLATE_ID
from persistence.database import open_database, read_database
from persistence.pnl import PnlSeriesRecord, save_pnl_series
from persistence.schema import initialize_database_schema
from persistence.submissions import PlatformSubmittedAlphaRecord, record_platform_submitted_alphas
from worldquant.backtests import BacktestCheck, BacktestDetail, BacktestYearlyStat, STANDARD_REGULAR_CHECK_NAMES


OLD = "2026-01-01T00:00:00+00:00"
NOW = datetime(2026, 9, 30, tzinfo=timezone.utc)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "storage.sqlite3"
    with open_database(path) as connection:
        initialize_database_schema(connection)
    return path


def curve(connection, alpha, *, account="account", observed=OLD, pending=False, points=None):
    series = (("2020-01-01", 1.0), ("2020-01-02", 2.0)) if points is None else points
    save_pnl_series(connection, PnlSeriesRecord(
        account, alpha, observed, None if pending else series,
        "2026-10-01T00:00:00+00:00" if pending else None,
    ))


def completed(connection, alpha, *, account="account", failed_check="LOW_FITNESS", points=None):
    task = prepare_backtest_task(connection, account_scope=account, formula=f"rank({alpha})",
                                 settings={"delay": 1}, created_at=OLD)
    record_submission_accepted(connection, task.task.task_id, remote_id=alpha, observed_at=OLD)
    apply_backtest_detail(connection, task.task.task_id, BacktestDetail(
        platform_alpha_id=alpha, sharpe=1.5, fitness=0.8, turnover=0.12, returns=0.08,
        drawdown=0.04, margin=0.001, book_size=20_000_000, pnl=100_000,
        checks=tuple(BacktestCheck(name, "FAIL" if name == failed_check else "PASS", None, None, None)
                     for name in sorted(STANDARD_REGULAR_CHECK_NAMES)), grade="GOOD",
    ), observed_at=OLD)
    record_backtest_yearly_stats(connection, task.task.task_id, (
        BacktestYearlyStat(2023, 100_000, 20_000_000, 0.12, 1.5, 0.08, 0.04, 0.001, 0.8, 100, 100, "IS"),
    ), observed_at=OLD)
    curve(connection, alpha, account=account, points=points)
    return task.task.task_id


def submitted(connection, alpha, *, account="account"):
    payload = {"id": alpha, "status": "DECOMMISSIONED", "hidden": True,
               "dateSubmitted": OLD, "regular": {"code": f"rank({alpha})"}}
    record_platform_submitted_alphas(connection, (PlatformSubmittedAlphaRecord(
        account, alpha, f"rank({alpha})", "DECOMMISSIONED", OLD, True, payload, OLD,
    ),))


def test_preview_protects_unknown_sc_only_recent_and_shared_account_evidence(database):
    with open_database(database) as connection:
        completed(connection, "old_failure")
        completed(connection, "sc_only", failed_check="SELF_CORRELATION")
        completed(connection, "qualified", failed_check=None)
        task = completed(connection, "recent")
        connection.execute("UPDATE backtest_tasks SET last_observed_at=? WHERE task_id=?", (NOW.isoformat(), task))
        curve(connection, "unlinked")
        curve(connection, "pending", pending=True)
        completed(connection, "shared")
        completed(connection, "shared", account="another-account")
        submitted(connection, "shared")
        # The same Alpha has both a failed and a passing result in the same account.
        task = completed(connection, "duplicate_identity", failed_check=None)
        connection.execute("UPDATE backtest_tasks SET platform_alpha_id='old_failure' WHERE task_id=?", (task,))
    before = hashlib.sha256(database.read_bytes()).digest()
    report = preview_pnl_prune(database, observed_at=NOW)
    assert report.candidate_count == 1  # Only the other account's shared ID.
    reasons = dict(report.retained_counts)
    assert reasons == {"no_definite_rejection": 3, "retention_window": 1,
                       "unlinked_evidence": 2, "pending_evidence": 1, "submitted_reference": 1}
    assert report.candidate_payload_bytes > 0
    assert hashlib.sha256(database.read_bytes()).digest() == before


def test_preview_protects_all_lineage_members_and_bound_recovery_reference(database):
    with open_database(database) as connection:
        root = completed(connection, "root")
        child = completed(connection, "child")
        completed(connection, "bound_reference")
        connection.execute("INSERT INTO signal_seeds VALUES (?, ?)", (root, OLD))
        connection.execute("INSERT INTO backtest_mutations VALUES (?, ?, ?, ?, ?, ?)",
                           (child, root, "field", "root", "root", "child"))
        connection.execute("INSERT INTO backtest_mutation_references VALUES (?, ?, ?)",
                           (child, "bound_reference", "rank(bound_reference)"))
        checked = completed(connection, "checked")
        connection.execute("INSERT INTO submission_checks VALUES (?, ?, ?, ?, ?, ?)",
                           (checked, OLD, None, "request_error", 1, None))
    preview = preview_pnl_prune(database, observed_at=NOW)
    assert preview.candidate_count == 0
    assert dict(preview.retained_counts) == {"research_or_submission_dependency": 3, "recovery_reference": 1}


def test_capacity_counts_bytes_and_preview_age_is_inclusive(database):
    with open_database(database) as connection:
        completed(connection, "failure")
        curve(connection, "pending", pending=True)
        connection.execute("UPDATE platform_pnl_series SET observed_at=? WHERE platform_alpha_id='failure'",
                           ("2026-07-02T00:00:00+00:00",))  # Exactly 90 days ago.
    before = database.read_bytes()
    capacity = inspect_storage(database)
    assert capacity.database_file_bytes == len(before)
    assert capacity.wal_file_bytes == 0
    assert capacity.measurements.page_count * capacity.measurements.page_size == len(before)
    assert (capacity.measurements.pnl_count, capacity.measurements.captured_count) == (2, 1)
    assert capacity.measurements.payload_bytes > 0
    assert preview_pnl_prune(database, observed_at=NOW).candidate_count == 0
    assert preview_pnl_prune(database, observed_at=NOW, retention_days=89).candidate_count == 1
    with read_database(database) as connection:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM platform_pnl_series")
    assert database.read_bytes() == before


def test_preview_keeps_run_queue_archive_and_uncertain_submission_dependencies():
    from tests.execution.test_runs import AutomatedRunExecutionTests
    from persistence.submission_queue import initialize_submission_queue_schema
    case = AutomatedRunExecutionTests()
    case.setUp()
    try:
        run = case._prepare()
        with open_database(case.database_path) as connection:
            initialize_submission_queue_schema(connection)
            ids = {name: completed(connection, name, account="group-account")
                   for name in ("run_member", "queued", "family_root", "archived", "uncertain", "unused")}
            connection.execute("INSERT INTO automated_run_backtests VALUES (?, ?, 1)", (run.run_id, ids["run_member"]))
            connection.execute("INSERT INTO submission_queue VALUES (?, ?, ?, 1, ?, ?, ?)",
                               (ids["queued"], "group-account", run.run_id, ids["family_root"], "rank(queued)", OLD))
            connection.execute("INSERT INTO qualified_alpha_archive (task_id, archived_at) VALUES (?, ?)",
                               (ids["archived"], OLD))
            connection.execute("""INSERT INTO formal_submission_attempts (
                task_id, run_id, cycle_number, family_root_task_id, submission_mode,
                status, check_attempt_count, created_at, updated_at
            ) VALUES (?, ?, 1, ?, 'manual', 'submission_unknown', 0, ?, ?)""",
                (ids["uncertain"], run.run_id, ids["family_root"], OLD, OLD))
        preview = preview_pnl_prune(case.database_path, observed_at=NOW)
        assert preview.candidate_count == 1
        assert dict(preview.retained_counts) == {"research_or_submission_dependency": 5}
    finally:
        case.doCleanups()


@pytest.mark.parametrize("operation", [inspect_storage, preview_pnl_prune, prune_pnl_series, vacuum_storage])
def test_missing_database_is_not_created(tmp_path, operation):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        operation(path)
    assert not path.exists()
    assert not path.with_name(path.name + ".run.lock").exists()


def test_preview_rejects_short_retention_and_naive_time(database):
    for operation in (preview_pnl_prune, prune_pnl_series):
        with pytest.raises(ValueError, match="at_least_30"):
            operation(database, retention_days=29, observed_at=NOW)
        with pytest.raises(ValueError, match="timezone_required"):
            operation(database, observed_at=NOW.replace(tzinfo=None))


def test_preview_and_prune_protect_usable_combo_companion_material(database):
    with open_database(database) as connection:
        usable = completed(connection, "usable_idea")
        weak = completed(connection, "weak_idea")
        concentrated = completed(connection, "concentrated_idea")
        combo = completed(connection, "combo_idea")
        connection.execute("INSERT INTO formula_ideas VALUES (?, 'reversal', 'price_action', '[\"close\"]', 'h')", (usable,))
        connection.execute("INSERT INTO formula_ideas VALUES (?, 'reversal', 'price_action', '[\"open\"]', 'h')", (weak,))
        connection.execute("INSERT INTO formula_ideas VALUES (?, 'reversal', 'price_action', '[\"low\"]', 'h')", (concentrated,))
        connection.execute("INSERT INTO formula_ideas VALUES (?, ?, 'combo', '[\"close\",\"open\"]', 'h')", (combo, COMBO_TEMPLATE_ID))
        connection.execute("UPDATE backtest_results SET sharpe = 0.9 WHERE task_id = ?", (usable,))
        connection.execute("UPDATE backtest_results SET sharpe = 0.5 WHERE task_id = ?", (weak,))
        connection.execute("UPDATE backtest_results SET sharpe = 1.2 WHERE task_id IN (?, ?)", (concentrated, combo))
        connection.execute("UPDATE backtest_checks SET status = 'FAIL' WHERE task_id = ? AND check_name = 'CONCENTRATED_WEIGHT'", (concentrated,))

    preview = preview_pnl_prune(database, observed_at=NOW)
    assert preview.candidate_count == 3
    assert dict(preview.retained_counts) == {"research_or_submission_dependency": 1}

    result = prune_pnl_series(database, observed_at=NOW)
    assert result.deleted_count == 3
    assert dict(result.retained_counts) == {"research_or_submission_dependency": 1}
    with read_database(database) as connection:
        alphas = [row[0] for row in connection.execute("SELECT platform_alpha_id FROM platform_pnl_series ORDER BY 1")]
        assert alphas == ["usable_idea"]
        assert connection.execute("SELECT COUNT(*) FROM backtest_tasks").fetchone()[0] == 4
        assert connection.execute("SELECT COUNT(*) FROM backtest_results").fetchone()[0] == 4
        assert connection.execute("SELECT COUNT(*) FROM backtest_yearly_stats").fetchone()[0] == 4


def test_prune_count_mismatch_rolls_back_all_deletions(database):
    with open_database(database) as connection:
        completed(connection, "first")
        completed(connection, "second")
        connection.execute("""CREATE TRIGGER skip_one BEFORE DELETE ON platform_pnl_series
            WHEN OLD.platform_alpha_id='second' BEGIN SELECT RAISE(IGNORE); END""")
    with pytest.raises(ValueError, match="pnl_prune_row_count_mismatch"):
        prune_pnl_series(database, observed_at=NOW)
    with read_database(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM platform_pnl_series").fetchone()[0] == 2


def test_prune_apply_deletes_only_eligible_pnl_rows_and_respects_lock(database):
    with open_database(database) as connection:
        completed(connection, "old_failure")
        completed(connection, "sc_only", failed_check="SELF_CORRELATION")
        completed(connection, "qualified", failed_check=None)
        recent = completed(connection, "recent")
        connection.execute("UPDATE backtest_tasks SET last_observed_at=? WHERE task_id=?", (NOW.isoformat(), recent))
        curve(connection, "unlinked")
        curve(connection, "pending", pending=True)
        submitted_id = completed(connection, "submitted_ref")
        assert submitted_id
        submitted(connection, "submitted_ref")

    with exclusive_run_process(database):
        with pytest.raises(ValueError, match="已有命令正在使用此数据库"):
            prune_pnl_series(database, observed_at=NOW)
        with read_database(database) as connection:
            assert connection.execute("SELECT COUNT(*) FROM platform_pnl_series").fetchone()[0] == 7

    first = prune_pnl_series(database, observed_at=NOW)
    assert first.deleted_count == 1
    assert first.deleted_payload_bytes > 0
    assert not first.vacuumed
    assert dict(first.retained_counts) == {
        "no_definite_rejection": 2,
        "pending_evidence": 1,
        "retention_window": 1,
        "submitted_reference": 1,
        "unlinked_evidence": 1,
    }
    with read_database(database) as connection:
        alphas = {row[0] for row in connection.execute("SELECT platform_alpha_id FROM platform_pnl_series")}
        assert alphas == {"sc_only", "qualified", "recent", "unlinked", "pending", "submitted_ref"}
        assert connection.execute("SELECT COUNT(*) FROM backtest_tasks WHERE platform_alpha_id='old_failure'").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM backtest_results").fetchone()[0] == 5
        assert connection.execute("SELECT COUNT(*) FROM backtest_checks").fetchone()[0] > 0
        assert connection.execute("SELECT COUNT(*) FROM backtest_yearly_stats").fetchone()[0] == 5

    second = prune_pnl_series(database, observed_at=NOW)
    assert second.deleted_count == 0
    assert second.deleted_payload_bytes == 0


def test_prune_vacuum_and_standalone_vacuum_reclaim_disk_space(database):
    large_points = tuple((f"2020-{(index // 28) + 1:02d}-{(index % 28) + 1:02d}", float(index)) for index in range(300))

    def add_large_failures(prefix: str, count: int) -> None:
        with open_database(database) as connection:
            for index in range(count):
                completed(connection, f"{prefix}_{index:02d}", points=large_points)

    with open_database(database) as connection:
        completed(connection, "keep_qualified", failed_check=None, points=large_points)

    add_large_failures("batch1", 30)
    pruned = prune_pnl_series(database, observed_at=NOW, vacuum=False)
    assert pruned.deleted_count == 30
    after_prune = inspect_storage(database)
    assert after_prune.measurements.free_pages > 0

    vacuumed = vacuum_storage(database)
    assert vacuumed.free_pages_before > 0
    assert vacuumed.free_pages_after == 0
    assert vacuumed.database_bytes_after < vacuumed.database_bytes_before
    assert vacuumed.wal_bytes_after == 0

    add_large_failures("batch2", 30)
    pruned_and_vacuumed = prune_pnl_series(database, observed_at=NOW, vacuum=True)
    assert pruned_and_vacuumed.deleted_count == 30
    assert pruned_and_vacuumed.vacuumed
    assert pruned_and_vacuumed.database_bytes_after < pruned_and_vacuumed.database_bytes_before
    after_combined = inspect_storage(database)
    assert after_combined.measurements.free_pages == 0
    assert after_combined.wal_file_bytes == 0


def test_preview_and_prune_release_eliminated_failed_mutation_children_but_keep_active_frontier(database):
    with open_database(database) as connection:
        root = completed(connection, "frontier_root")
        connection.execute("UPDATE backtest_tasks SET submission_started_at=? WHERE task_id=?", (OLD, root))
        connection.execute("INSERT INTO signal_seeds VALUES (?, ?)", (root, OLD))

        active_branch = completed(connection, "active_frontier_branch")
        connection.execute("UPDATE backtest_tasks SET submission_started_at=? WHERE task_id=?", (OLD, active_branch))
        connection.execute("UPDATE backtest_results SET sharpe=1.6, fitness=1.1 WHERE task_id=?", (active_branch,))
        connection.execute("INSERT INTO backtest_mutations VALUES (?, ?, 'field_swap', 'formula', 'a', 'b')", (active_branch, root))

        eliminated = completed(connection, "eliminated_child")
        connection.execute("UPDATE backtest_tasks SET submission_started_at=? WHERE task_id=?", (OLD, eliminated))
        connection.execute("UPDATE backtest_results SET sharpe=0.3, fitness=0.2 WHERE task_id=?", (eliminated,))
        connection.execute("INSERT INTO backtest_mutations VALUES (?, ?, 'field_swap', 'formula', 'b', 'c')", (eliminated, active_branch))

    preview = preview_pnl_prune(database, observed_at=NOW)
    assert preview.candidate_count == 1
    assert dict(preview.retained_counts) == {"research_or_submission_dependency": 2}

    result = prune_pnl_series(database, observed_at=NOW)
    assert result.deleted_count == 1
    with read_database(database) as connection:
        alphas = {row[0] for row in connection.execute("SELECT platform_alpha_id FROM platform_pnl_series")}
        assert alphas == {"frontier_root", "active_frontier_branch"}
        assert connection.execute("SELECT COUNT(*) FROM backtest_mutations").fetchone()[0] == 2
