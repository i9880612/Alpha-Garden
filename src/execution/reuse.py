"""Admit a reviewed independent result through the normal research gates."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

from evaluation.correlation import CORRELATION_CUTOFF
from execution.backtests import (
    backtest_request_fingerprint, backtest_result_record, prepare_backtest_task,
    record_backtest_yearly_stats, record_submission_accepted,
)
from execution.process_lock import exclusive_run_process
from execution.retirement import load_retirement
from execution.seed_peers import seed_peer_selector
from execution.seeds import load_signal_frontiers, synchronize_signal_seeds
from generation.ideas import COMBO_TEMPLATE_ID, TEMPLATES
from generation.parser import parse_formula
from learning.pnl import PnlCorrelations
from learning.retirement import combo_source_ids
from learning.seed_correlation import assess_seed_correlation, assess_seed_redundancy
from learning.seeds import assess_signal_seed
from persistence.backtests import (
    BacktestSnapshot, get_backtest_mutation, get_backtest_task, get_backtest_task_by_identity,
    list_active_backtest_tasks, list_backtest_tasks, list_backtest_tasks_by_platform_alpha_id,
    list_completed_backtests, save_backtest_result,
)
from persistence.catalog import FieldCatalogContext, get_platform_catalog_sync
from persistence.database import open_database, read_database
from persistence.formula_ideas import FormulaIdeaRecord, get_formula_idea, list_formula_ideas, record_formula_idea
from persistence.pnl import PnlSeriesRecord, list_pnl_series, save_pnl_series
from persistence.runs import list_active_automated_runs
from persistence.seeds import list_signal_seeds
from persistence.submission_checks import SubmissionCheckRecord, get_submission_check, save_submission_check
from persistence.submissions import account_has_active_formal_submission, list_platform_submitted_alphas
from persistence.submitted_sync import require_submitted_baseline
from selection.settings import load_backtest_settings_policy
from submission.formal import assess_formal_check_payload, local_formal_submission_eligible
from worldquant.backtests import BacktestSettings
from worldquant.client import WorldQuantClient
from worldquant.config import load_worldquant_connection_settings


@dataclass(frozen=True)
class _Result:
    snapshot: BacktestSnapshot
    idea: FormulaIdeaRecord
    curve: PnlSeriesRecord


def _require_pass(payload):
    if assess_formal_check_payload(payload).state != "passed" or payload.get("source") == "local":
        raise ValueError("reuse_platform_checks_incomplete")
    sc = next(item.get("value") for item in payload["is"]["checks"]
              if item["name"].strip() == "SELF_CORRELATION")
    if type(sc) not in (float, int) or not -1 <= sc < CORRELATION_CUTOFF:
        raise ValueError("reuse_platform_sc_not_independent")


def _read_result(connection, scope, alpha_id):
    rows = list_backtest_tasks_by_platform_alpha_id(connection, account_scope=scope, platform_alpha_id=alpha_id)
    if len(rows) != 1:
        raise ValueError("reuse_source_missing_or_ambiguous")
    task = rows[0]
    key = task.task_id
    snapshot = get_backtest_task(connection, key)
    idea = get_formula_idea(connection, key)
    if (idea is None or get_backtest_mutation(connection, key) is not None
            or task.platform_error_at is not None or not task.submission_started_at or not task.remote_id
            or not local_formal_submission_eligible(snapshot) or not assess_signal_seed(snapshot).eligible):
        raise ValueError("reuse_independent_result_required")
    if ((idea.template_id, idea.family) not in {(t.template_id, t.family) for t in TEMPLATES}
            and (idea.template_id, idea.family) != (COMBO_TEMPLATE_ID, "combo")):
        raise ValueError("reuse_template_unknown")
    fingerprint = backtest_request_fingerprint(
        account_scope=scope, formula=task.formula, settings_json=task.settings_json)
    if (task.request_fingerprint != fingerprint or key != f"backtest_{fingerprint}"
            or parse_formula(task.formula).fingerprint != task.formula_fingerprint):
        raise ValueError("reuse_request_mismatch")
    check = get_submission_check(connection, key)
    if not check or check.error_code or check.retry_not_before or not check.payload_json:
        raise ValueError("reuse_source_check_missing")
    _require_pass(json.loads(check.payload_json))
    curves = list_pnl_series(connection, account_scope=scope, platform_alpha_ids=frozenset({alpha_id}))
    if not curves or not curves[0].points:
        raise ValueError("reuse_source_pnl_missing")
    return _Result(snapshot, idea, curves[0])


def _preflight(connection, entry, policy):
    task = entry.snapshot.task
    scope, alpha = task.account_scope, task.platform_alpha_id
    sync = get_platform_catalog_sync(connection)
    if (not sync or sync.account_scope != scope or sync.context != FieldCatalogContext(
            policy.instrument_type, policy.region, policy.universe, policy.delay)):
        raise ValueError("reuse_catalog_mismatch")
    if not policy.allows(BacktestSettings.from_platform_dict(json.loads(task.settings_json))):
        raise ValueError("reuse_request_mismatch")
    prior = get_backtest_task_by_identity(connection, account_scope=scope,
        formula_fingerprint=task.formula_fingerprint, settings_json=task.settings_json)
    matches = list_backtest_tasks_by_platform_alpha_id(connection, account_scope=scope, platform_alpha_id=alpha)
    curves = list_pnl_series(connection, account_scope=scope, platform_alpha_ids=frozenset({alpha}))
    if curves and curves[0].points != entry.curve.points:
        raise ValueError("reuse_pnl_conflict")
    if prior or matches or get_backtest_task(connection, task.task_id):
        if (prior == entry.snapshot and matches == (prior.task,) and curves
                and get_formula_idea(connection, task.task_id) == entry.idea
                and get_backtest_mutation(connection, task.task_id) is None
                and get_submission_check(connection, task.task_id) is not None):
            return "existing"
        raise ValueError("reuse_identity_conflict")
    if (list_active_automated_runs(connection) or list_active_backtest_tasks(connection)
            or account_has_active_formal_submission(connection, scope, observed_at=datetime.now(UTC))):
        raise ValueError("reuse_research_busy")
    require_submitted_baseline(connection, account_scope=scope)
    retired = load_retirement(connection)
    if entry.idea.template_id == COMBO_TEMPLATE_ID:
        sources = defaultdict(list)
        for record in list_backtest_tasks(connection):
            if record.status == "completed" and record.account_scope == scope:
                sources[scope, record.formula].append(record)
        templates = {i.task_id: i.template_id for i in list_formula_ideas(connection)}
        legs = set(combo_source_ids(task, sources, templates))
        if len(legs) != 2 or legs & retired.combo_task_ids:
            raise ValueError("reuse_combo_source_missing_ambiguous_or_retired")
    refs = list_platform_submitted_alphas(connection, account_scope=scope)
    frontier = load_signal_frontiers(connection, retirement=retired)
    roots = {s.root_task_id for s in list_signal_seeds(connection)}
    peers = list_completed_backtests(connection, task_ids=frozenset(roots.union(frontier.active_branch_task_ids)))
    peers = seed_peer_selector(connection, retired, incoming=entry.idea)(entry.snapshot, peers)
    ids = {s.task.platform_alpha_id for s in peers} | {r.platform_alpha_id for r in refs}
    series = list_pnl_series(connection, account_scope=scope, platform_alpha_ids=frozenset(ids)) + (entry.curve,)
    correlations = PnlCorrelations(series)
    sc = assess_seed_correlation(entry.snapshot, refs, series, correlations=correlations, require_candidate_curve=True)
    if sc.state != "passed" or (sc.maximum is not None and sc.maximum >= CORRELATION_CUTOFF):
        raise ValueError("reuse_submitted_overlap_or_missing")
    if assess_seed_redundancy(entry.snapshot, peers, correlations=correlations) != "passed":
        raise ValueError("reuse_seed_overlap_or_missing")
    return "ready"


def _read_platform_result(fetch, alpha, pending):
    """Only poll explicitly pending reads. Never retry a failed request or hold a DB writer."""
    for attempt in range(3):
        result = fetch(platform_alpha_id=alpha)
        if not pending(result) or attempt == 2:
            return result
        delay = result.retry_after_seconds or 3
        if delay > 15:
            return result
        sleep(delay)


def _verify(entry, account):
    task = entry.snapshot.task
    alpha = task.platform_alpha_id
    client = WorldQuantClient(base_url=account.base_url, credentials=account.credentials)
    client.authenticate()
    detail = client.fetch_backtest_detail(platform_alpha_id=alpha, expected_formula=task.formula,
                                          expected_settings=json.loads(task.settings_json))
    # Preserve the simulation's historical SC (often PENDING). Today's SC comes
    # from the independent full check, never from the original simulation detail.
    def simulation(result):
        return replace(result, checks=tuple(c for c in result.checks if c.name != "SELF_CORRELATION"))

    if (detail.platform_alpha_id != alpha or
            simulation(backtest_result_record(task.task_id, detail)) != simulation(entry.snapshot.result)):
        raise ValueError("reuse_result_mismatch")
    years = _read_platform_result(client.fetch_backtest_yearly_stats, alpha, lambda r: r.state == "pending")
    if years.state != "ready" or not years.stats:
        raise ValueError("reuse_yearly_stats_pending")
    # fetch_pnl already handles a short Retry-After internally.
    pnl = client.fetch_pnl(platform_alpha_id=alpha)
    if pnl.points is None:
        raise ValueError("reuse_pnl_pending")
    if pnl.points != entry.curve.points:
        raise ValueError("reuse_pnl_mismatch")
    check = _read_platform_result(client.fetch_formal_submission_check, alpha,
                                  lambda r: assess_formal_check_payload(r.payload).state == "pending")
    _require_pass(check.payload)
    return years.stats, SubmissionCheckRecord(
        task.task_id, datetime.now(UTC).isoformat(), json.dumps(check.payload, allow_nan=False), None)


def reuse_result(database: Path, source: Path, *, alpha_id: str, environment: Path,
                 settings: Path, apply: bool = False) -> str:
    """Use a single source transaction. No network or business writes on preview or replay."""
    if database.samefile(source):
        raise ValueError("reuse_same_database")
    account = load_worldquant_connection_settings(environment)
    policy = load_backtest_settings_policy(settings)
    with read_database(source) as origin:
        entry = _read_result(origin, account.account_scope, alpha_id)
    with read_database(database) as target:
        state = _preflight(target, entry, policy)
    if not apply or state == "existing":
        return state
    task = entry.snapshot.task
    with exclusive_run_process(database):
        years, check = _verify(entry, account)
        load_worldquant_connection_settings(environment, expected=account)
        with open_database(database) as target:
            target.execute("BEGIN IMMEDIATE")
            if _preflight(target, entry, load_backtest_settings_policy(settings)) == "existing":
                return "existing"
            prepared = prepare_backtest_task(target, account_scope=task.account_scope, formula=task.formula,
                settings=json.loads(task.settings_json), created_at=task.created_at)
            if prepared.task.task_id != task.task_id:
                raise ValueError("reuse_request_mismatch")
            record_submission_accepted(target, task.task_id, remote_id=task.remote_id,
                                       observed_at=task.submission_started_at, platform_alpha_id=alpha_id)
            save_backtest_result(target, entry.snapshot.result)
            saved = record_backtest_yearly_stats(target, task.task_id, years, observed_at=task.finished_at)
            if saved != entry.snapshot:
                raise ValueError("reuse_result_mismatch")
            record_formula_idea(target, entry.idea)
            save_pnl_series(target, entry.curve)
            save_submission_check(target, check)
            created = synchronize_signal_seeds(target, candidate_task_ids=(task.task_id,))
            if len(created) != 1 or created[0].root_task_id != task.task_id:
                raise ValueError("reuse_seed_rejected")
    return "imported"
