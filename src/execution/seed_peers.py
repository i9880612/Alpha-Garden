"""Select evidence for independent seed admission without changing budget ownership."""
from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache

from execution.catalog import load_generation_catalog
from execution.retirement import ResearchRetirement
from generation.direction import DIRECTION_REVERSAL
from generation.financial_logic import parse_logic
from generation.formula import formula_structure_fingerprint
from generation.parser import FormulaSyntaxError, parse_formula
from persistence.backtests import BacktestSnapshot, get_backtest_mutation
from persistence.catalog import get_platform_catalog_sync
from persistence.formula_ideas import FormulaIdeaRecord, get_formula_idea
from persistence.logic_library import read_library


# Fixed rollout boundary. A restart, a deferred PnL read or a replay must not
# give an earlier task the relaxed admission policy.
RETIREMENT_POLICY_FROM = datetime(2026, 12, 18, 3, tzinfo=UTC)


def seed_peer_selector(connection: sqlite3.Connection, retirement: ResearchRetirement,
                       *, incoming: FormulaIdeaRecord | None = None):
    """Cache only within this transaction. The caller supplies the live same-batch peers."""
    @cache
    def catalog(scope):
        sync = get_platform_catalog_sync(connection)
        if sync is None or sync.account_scope != scope:
            return None
        return load_generation_catalog(connection, sync.context, account_scope=scope)

    @cache
    def structure(scope, formula):
        operators = catalog(scope)
        if operators is None:
            return None
        try:
            parsed = parse_formula(formula)
        except FormulaSyntaxError:
            return None
        if any(name.isidentifier() and operators.operator(name) is None for name in parsed.facts.operator_names):
            return None
        return formula_structure_fingerprint(parsed.expression, operators)

    @cache
    def definitions(scope):
        path = connection.execute("PRAGMA database_list").fetchone()[2]
        return read_library(path, scope) if path else {}

    @cache
    def logic(scope, key):
        idea = incoming if incoming and key == incoming.task_id else get_formula_idea(connection, key)
        if idea is None:
            mutation = get_backtest_mutation(connection, key)
            if mutation and mutation.action == DIRECTION_REVERSAL:
                idea = get_formula_idea(connection, mutation.parent_task_id)
        if idea is None:
            return None
        if idea.template_id.startswith("logic_"):
            # Custom IDs include both observation windows. Compare the underlying
            # claim without those two windows, preserving the forecast and direction.
            entry = definitions(scope).get(idea.template_id)
            if not entry or not entry[1]:
                return None
            claim = parse_logic(entry[1]["logic"]).claim
            condition = replace(claim.condition, horizon=0) if claim.condition else None
            return replace(claim, horizon=0, condition=condition)
        return idea.template_id

    def select(snapshot: BacktestSnapshot, peers: tuple[BacktestSnapshot, ...], *,
               windows_only: bool = False) -> tuple[BacktestSnapshot, ...]:
        task = snapshot.task
        created = datetime.fromisoformat(task.created_at)
        if created < RETIREMENT_POLICY_FROM or not retirement.seed_retired_at:
            return () if windows_only else peers
        scope = task.account_scope
        kept = []
        for peer in peers:
            other = peer.task
            if other.account_scope != scope:
                continue
            at = retirement.seed_retired_at.get(other.task_id)
            if at is None or created <= at:
                if not windows_only:
                    kept.append(peer)
                continue
            if task.settings_json != other.settings_json:
                continue
            identity, prior = logic(scope, task.task_id), logic(scope, other.task_id)
            if identity is not None and prior is not None and identity != prior:
                continue
            # Missing metadata cannot prove a different structure. Retain the
            # previous PnL check for an otherwise matching logic and setting.
            left, right = structure(scope, task.formula), structure(scope, other.formula)
            if left is None or right is None or left == right:
                kept.append(peer)
        return tuple(kept)

    return select
