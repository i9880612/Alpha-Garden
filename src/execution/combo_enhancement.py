"""Pick companions for combo enhancement from saved backtests, within fixed bounds.

Companions are single-template signals (the raw material combos are made of) with
a daily PnL curve. Near-copies of one idea count once, and each companion joins at
most MAX_LINEAGES_PER_COMPANION parents over all history, so a handful of strong
companions cannot end up inside every lineage. Both ordinary combo enhancement and
lineage merges also enforce MAX_COMBO_TERMS (4 additive signal terms total) and
signal-source diversity (at least one new signal field, and crossing categories for
1-term + 1-term pairs).

That cap alone does not stop two lineages from meeting in the middle: a price signal
plus a fundamental companion and that fundamental signal plus a price companion are
the same alpha (the first real run made two pairs at correlation 1.0). A child's PnL
is close to parent + weight * companion, so before any backtest the predicted curve is
compared with every checked alpha of other lineages, every submitted alpha and the
children already chosen this cycle; at the platform's self-correlation line or above,
the pair is skipped and the next best one takes its place.

Lineage merge: a GOOD-or-better parent may also take a GOOD-or-better alpha of another
lineage as its companion when the pair is expected to reach EXCELLENT (Fitness 2.0).
The stronger side is the parent, each alpha joins one merge per cycle, and the veto
skips only submitted alphas and this cycle's children: a merge aims above the stored
alphas it resembles, which are variants of its own sources' ideas.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from execution.retirement import ResearchRetirement, load_retirement
from learning.pnl import pnl_increments
from evaluation.yearly import assess_yearly_stability
from generation.catalog import GenerationCatalog
from generation.combo_enhancement import (
    COMBO_ENHANCEMENT,
    MAX_COMBO_TERMS,
    BacktestMetrics,
    MIN_COMPANION_ABS_SHARPE,
    ComboEnhancementLeaf,
    EnhancementSignal,
    additive_terms,
    added_companion_term,
    companion_terms,
    has_signal_diversity,
    iter_combo_enhancement_leaves,
)
from generation.ideas import COMBO_TEMPLATE_ID
from generation.parser import FormulaSyntaxError, parse_formula
from persistence.backtests import (
    BACKTEST_CANCELLED_BEFORE_SUBMISSION_SQL,
    BacktestMutationRecord,
    BacktestSnapshot,
    list_backtest_yearly_stats,
)
from persistence.pnl import list_pnl_series
from persistence.submission_checks import list_submission_checks
from persistence.submissions import list_platform_submitted_alphas
from submission.formal import assess_formal_check_payload

MAX_COMPANIONS = 60
MERGE_GRADES = frozenset({"GOOD", "EXCELLENT", "SPECTACULAR"})
MERGE_MIN_FITNESS = 2.0
MAX_MERGES_PER_CYCLE = 10
# Both ordinary combo enhancement and lineage merges keep total additive signal terms
# within this bound: once mixes stack past four terms, linear return estimates break
# down (10-23: 3 + 3 terms, expected 2.6, got 1.98 below its parent), and each further
# layer fits the past more than adding a distinct idea.
MAX_MERGE_TERMS = MAX_COMBO_TERMS
MAX_LINEAGES_PER_COMPANION = 3
# The platform's self-correlation line: above it two alphas block each other at submission.
MAX_CROSS_LINEAGE_CORRELATION = 0.7
# Companions this correlated are one idea written differently (the platform's line).
SAME_IDEA_CORRELATION = 0.7
_MIN_OVERLAP_DAYS = 250


@dataclass(frozen=True, slots=True)
class ComboEnhancementPlan:
    leaves: dict[str, tuple[ComboEnhancementLeaf, ...]]
    # Pairs skipped because their predicted curve copies another lineage.
    skipped_as_duplicates: int = 0
    # Children that merge two qualified lineages (included in leaves).
    merges: int = 0


def load_combo_enhancement_leaves(
    connection: sqlite3.Connection,
    catalog: GenerationCatalog,
    *,
    account_scope: str,
    parents: tuple[BacktestSnapshot, ...],
    mutations: tuple[BacktestMutationRecord, ...],
    retirement: ResearchRetirement | None = None,
) -> ComboEnhancementPlan:
    """Leaves per parent task id; parents nearest a higher grade (highest Fitness) pick first."""
    retired = (retirement or load_retirement(connection)).combo_task_ids
    parents = tuple(p for p in parents if p.result is not None and p.task.platform_alpha_id
                    and p.task.task_id not in retired)
    if not parents:
        return ComboEnhancementPlan({})
    used_by_term: dict[str, set[str]] = defaultdict(set)
    for parent_id, before, after in connection.execute(
        f"""SELECT m.parent_task_id, m.before, m.after FROM backtest_mutations m
            JOIN backtest_tasks t ON t.task_id = m.child_task_id
            WHERE t.account_scope = ? AND m.action = ?
              AND NOT ({BACKTEST_CANCELLED_BEFORE_SUBMISSION_SQL})""", (account_scope, COMBO_ENHANCEMENT),
    ):
        term = added_companion_term(before, after)
        if term is not None:
            used_by_term[term].add(parent_id)
    companions = _companions(connection, account_scope, used_by_term, retired)
    lineage = _lineage_roots(mutations)
    merge_sources, lineage_peaks = _merge_sources(connection, account_scope, lineage, retired)
    if not companions and not merge_sources:
        return ComboEnhancementPlan({})
    parent_pnl = _daily_series(connection, account_scope,
                               frozenset(p.task.platform_alpha_id for p in parents))
    references = _reference_curves(connection, account_scope, lineage)
    companion_by_id = {companion.alpha_id: companion for companion in companions}
    companion_by_id.update({alpha_id: source for alpha_id, (source, _) in merge_sources.items()})
    used = {alpha_id: _companion_parents(signal, used_by_term)
            for alpha_id, signal in companion_by_id.items()}
    merged_alphas: set[str] = set()
    merges = 0
    offered: Counter[str] = Counter()
    skipped = 0
    leaves: dict[str, tuple[ComboEnhancementLeaf, ...]] = {}
    for parent in sorted(parents, key=lambda p: (-abs(p.result.fitness), p.task.task_id)):
        daily = parent_pnl.get(parent.task.platform_alpha_id)
        if not daily:
            continue
        root = lineage(parent.task.task_id)

        def distinct(plan, companion, daily=daily, root=root) -> bool:
            nonlocal skipped
            if references.distinct(_predicted(daily, companion.daily_pnl, plan.sign, plan.weight), root):
                return True
            skipped += 1
            return False

        try:
            expression = parse_formula(parent.task.formula).expression
        except FormulaSyntaxError:
            continue
        parent_terms = additive_terms(expression)
        if parent_terms >= MAX_COMBO_TERMS:
            continue
        available = tuple(
            companion for companion in companions
            # A pair this parent already tried would only repeat its saved result.
            if parent.task.task_id not in used[companion.alpha_id]
            and len(used[companion.alpha_id]) + offered[companion.alpha_id] < MAX_LINEAGES_PER_COMPANION
            and parent_terms + additive_terms(companion.expression) <= MAX_COMBO_TERMS
            and (catalog is None or has_signal_diversity(expression, companion.expression, catalog))
        )
        result = parent.result
        found = tuple(iter_combo_enhancement_leaves(
            expression, EnhancementSignal(parent.task.platform_alpha_id, expression, daily, BacktestMetrics(
                result.sharpe, result.fitness, result.returns, result.turnover)),
            available, catalog, accept=distinct))
        offered.update(leaf.companion_alpha_id for leaf in found)
        for leaf in found:
            references.add(_predicted(daily, companion_by_id[leaf.companion_alpha_id].daily_pnl,
                                      leaf.sign, leaf.weight), root)
        if (merges < MAX_MERGES_PER_CYCLE and (result.grade or "").upper() in MERGE_GRADES
                and parent.task.platform_alpha_id not in merged_alphas
                # Only a lineage's best alpha merges: a weaker sibling's merge would trail it.
                and lineage_peaks.get(root) == parent.task.platform_alpha_id):
            parent_signal = EnhancementSignal(parent.task.platform_alpha_id, expression, daily,
                BacktestMetrics(result.sharpe, result.fitness, result.returns, result.turnover))
            partners = tuple(
                source for alpha_id, (source, source_root) in sorted(merge_sources.items())
                if source_root != root and alpha_id not in merged_alphas
                and alpha_id != parent.task.platform_alpha_id
                and parent.task.task_id not in used[alpha_id]
                and parent_terms + additive_terms(source.expression) <= MAX_MERGE_TERMS
                and (catalog is None or has_signal_diversity(expression, source.expression, catalog))
                # The stronger side is the parent, so a pair is planned once.
                and _stronger(parent_signal.metrics, alpha_id, source.metrics,
                              parent.task.platform_alpha_id))

            def merge_ok(plan, source, daily=daily, root=root, fitness=abs(result.fitness)) -> bool:
                nonlocal skipped
                if plan.expected_gain * fitness < MERGE_MIN_FITNESS:
                    return False
                if references.distinct(_predicted(daily, source.daily_pnl, plan.sign, plan.weight),
                                       root, merge=True):
                    return True
                skipped += 1
                return False

            merged = tuple(replace(leaf, lineage_merge=True) for leaf in iter_combo_enhancement_leaves(
                expression, parent_signal, partners, catalog, limit=1, accept=merge_ok))
            for leaf in merged:
                merges += 1
                merged_alphas.update({parent.task.platform_alpha_id, leaf.companion_alpha_id})
                references.add(_predicted(daily, companion_by_id[leaf.companion_alpha_id].daily_pnl,
                                          leaf.sign, leaf.weight), root)
            found = merged + found
        if found:
            leaves[parent.task.task_id] = found
    return ComboEnhancementPlan(leaves, skipped, merges)


def _stronger(first: BacktestMetrics | None, second_id: str, second: BacktestMetrics | None,
              first_id: str) -> bool:
    """The higher-Sharpe side leads, so its partner joins at a weight of about 1 or less."""
    if first is None or second is None:
        return False
    return (abs(first.sharpe), second_id) > (abs(second.sharpe), first_id)


def _predicted(parent: Mapping[tuple[str, str], float], companion: Mapping[tuple[str, str], float], sign: int,
               weight: float) -> dict[tuple[str, str], float]:
    return {day: value + sign * weight * companion[day]
            for day, value in parent.items() if day in companion}


class _ReferenceCurves:
    """Daily PnL curves tagged with their lineage, for a bounded correlation scan."""

    def __init__(self) -> None:
        self._curves: list[tuple[str, dict[tuple[str, str], float], float, bool]] = []

    def add(self, daily: Mapping[tuple[str, str], float], root: str, *, submitted: bool = True) -> None:
        """``submitted`` marks a curve that binds a merge too: submitted alphas and the
        children chosen this cycle (stored alphas of other lineages pass False)."""
        if len(daily) < _MIN_OVERLAP_DAYS:
            return
        mean = sum(daily.values()) / len(daily)
        centered = {day: value - mean for day, value in daily.items()}
        norm = math.sqrt(sum(v * v for v in centered.values()))
        if norm > 0:
            self._curves.append((root, centered, norm, submitted))

    def distinct(self, daily: Mapping[tuple[str, str], float], root: str, *, merge: bool = False) -> bool:
        """False if any curve of another lineage correlates at the line or above.

        A merge is held only to submitted alphas and this cycle's children: it aims above
        every stored alpha it resembles (EXCELLENT), and the stored lineages it would
        overlap are variants of its own sources' ideas, which quality-first submission
        then leaves behind. The platform's check still guards submission.
        """
        if len(daily) < _MIN_OVERLAP_DAYS:
            return True
        mean = sum(daily.values()) / len(daily)
        centered = {day: value - mean for day, value in daily.items()}
        norm = math.sqrt(sum(v * v for v in centered.values()))
        if norm == 0:
            return True
        for other_root, other, other_norm, submitted in self._curves:
            if other_root == root or (merge and not submitted):
                continue
            if centered.keys() == other.keys():
                dot = sum(value * other[day] for day, value in centered.items())
                correlation = dot / (norm * other_norm)
            else:
                correlation = _correlation(centered, other)
            if correlation is not None and correlation >= MAX_CROSS_LINEAGE_CORRELATION:
                return False
        return True


def _lineage_roots(mutations: tuple[BacktestMutationRecord, ...]):
    parents = {mutation.child_task_id: mutation.parent_task_id for mutation in mutations}
    cache: dict[str, str] = {}

    def root(task_id: str) -> str:
        if task_id in cache:
            return cache[task_id]
        seen, current = set(), task_id
        while current in parents and current not in seen:
            seen.add(current)
            current = parents[current]
        cache[task_id] = current
        return current

    return root


def _reference_curves(connection: sqlite3.Connection, account_scope: str, lineage) -> _ReferenceCurves:
    """Every alpha whose submission check passed, and every submitted alpha."""
    checked = {}
    submitted: set[str] = set()
    for record in list_submission_checks(connection, account_scope=account_scope):
        payload = json.loads(record.payload_json) if record.payload_json else None
        if assess_formal_check_payload(payload).state == "passed":
            row = connection.execute("SELECT platform_alpha_id FROM backtest_tasks WHERE task_id=?",
                                     (record.task_id,)).fetchone()
            if row is not None and row[0]:
                checked[row[0]] = lineage(record.task_id)
    for reference in list_platform_submitted_alphas(connection, account_scope=account_scope):
        submitted.add(reference.platform_alpha_id)
        if reference.platform_alpha_id not in checked:
            row = connection.execute(
                "SELECT task_id FROM backtest_tasks WHERE account_scope=? AND platform_alpha_id=?",
                (account_scope, reference.platform_alpha_id)).fetchone()
            checked[reference.platform_alpha_id] = (lineage(row[0]) if row is not None
                                                     else f"submitted:{reference.platform_alpha_id}")
    curves = _ReferenceCurves()
    for alpha_id, daily in _daily_series(connection, account_scope, frozenset(checked)).items():
        curves.add(daily, checked[alpha_id], submitted=alpha_id in submitted)  # stored alphas
    return curves


def _merge_sources(connection: sqlite3.Connection, account_scope: str, lineage, retired: frozenset[str]
                   ) -> tuple[dict[str, tuple[EnhancementSignal, str]], dict[str, str]]:
    """Qualified GOOD-or-better alphas that are not submitted: alpha id -> (signal, lineage root),
    plus each lineage's best such alpha (root -> alpha id)."""
    submitted = {reference.platform_alpha_id
                 for reference in list_platform_submitted_alphas(connection, account_scope=account_scope)}
    rows = []
    for record in list_submission_checks(connection, account_scope=account_scope):
        payload = json.loads(record.payload_json) if record.payload_json else None
        if assess_formal_check_payload(payload).state != "passed":
            continue
        row = connection.execute(
            """SELECT t.task_id, t.formula, t.platform_alpha_id, r.sharpe, r.fitness, r.returns,
                      r.turnover, r.grade
               FROM backtest_tasks t JOIN backtest_results r ON r.task_id = t.task_id
               WHERE t.task_id = ? AND t.account_scope = ?""",
            (record.task_id, account_scope)).fetchone()
        if (row is not None and row[0] not in retired and row[2] and row[2] not in submitted
                and (row[7] or "").upper() in MERGE_GRADES and None not in row[3:7]):
            rows.append(row)
    yearly_by_task = list_backtest_yearly_stats(connection, task_ids=frozenset(row[0] for row in rows))
    stabilities = {
        row[0]: assess_yearly_stability(yearly_by_task.get(row[0]), overall_sharpe=row[3])
        for row in rows
    }

    def _stable_tier(task_id: str) -> int:
        stability = stabilities.get(task_id)
        return 0 if (stability is not None and not stability.companion_stable) else 1

    peaks: dict[str, str] = {}
    for row in sorted(rows, key=lambda row: (-_stable_tier(row[0]), -abs(row[4]), -abs(row[3]), row[2])):
        peaks.setdefault(lineage(row[0]), row[2])
    series = _daily_series(connection, account_scope, frozenset(row[2] for row in rows))
    # One alpha per idea: the best Fitness, then the plainest formula (a near-copy such
    # as zscore(zscore(normalize(x))+...) adds nothing but length to a merge).
    rows.sort(key=lambda row: (-_stable_tier(row[0]), -abs(row[4]), len(row[1]), row[2]))
    sources: dict[str, tuple[EnhancementSignal, str]] = {}
    for task_id, formula, alpha_id, sharpe, fitness, returns, turnover, _ in rows:
        stability = stabilities.get(task_id)
        if stability is not None and not stability.companion_stable:
            continue
        daily = series.get(alpha_id)
        if not daily:
            continue
        if any((value := _correlation(daily, kept.daily_pnl)) is not None and value > SAME_IDEA_CORRELATION
               for kept, _ in sources.values()):
            continue
        try:
            expression = parse_formula(formula).expression
        except FormulaSyntaxError:
            continue
        sources[alpha_id] = (EnhancementSignal(alpha_id, expression, daily,
                                               BacktestMetrics(sharpe, fitness, returns, turnover)),
                             lineage(task_id))
    return sources, peaks


def _companion_parents(signal: EnhancementSignal, used_by_term: Mapping[str, set[str]]) -> set[str]:
    return {parent for term in companion_terms(signal.expression) for parent in used_by_term.get(term, ())}


def _companions(
    connection: sqlite3.Connection, account_scope: str, used_by_term: Mapping[str, set[str]], retired: frozenset[str],
) -> tuple[EnhancementSignal, ...]:
    rows = connection.execute(
        """SELECT t.task_id, t.formula, t.platform_alpha_id, r.sharpe, r.fitness, r.returns, r.turnover
           FROM formula_ideas i
           JOIN backtest_tasks t ON t.task_id = i.task_id
           JOIN backtest_results r ON r.task_id = i.task_id
           WHERE t.account_scope = ? AND t.status = 'completed'
             AND t.platform_alpha_id IS NOT NULL AND i.template_id != ?
             AND abs(r.sharpe) >= ?
             -- A signal piling its book into a few names passes that flaw to every mix.
             AND NOT EXISTS (SELECT 1 FROM backtest_checks k WHERE k.task_id = t.task_id
                             AND k.check_name = 'CONCENTRATED_WEIGHT' AND k.status = 'FAIL')""",
        (account_scope, COMBO_TEMPLATE_ID, MIN_COMPANION_ABS_SHARPE),
    ).fetchall()
    rows = sorted(rows, key=lambda row: (-abs(row[3]), row[2]))
    yearly_by_task = list_backtest_yearly_stats(connection, task_ids=frozenset(row[0] for row in rows))
    series = _daily_series(connection, account_scope, frozenset(row[2] for row in rows))
    leaders: list[EnhancementSignal] = []
    available: list[EnhancementSignal] = []
    for task_id, formula, alpha_id, sharpe, fitness, returns, turnover in rows:
        if task_id in retired:
            continue
        stability = assess_yearly_stability(yearly_by_task.get(task_id), overall_sharpe=sharpe)
        if stability is not None and not stability.companion_stable:
            continue
        daily = series.get(alpha_id)
        if not daily:
            continue
        try:
            expression = parse_formula(formula).expression
        except FormulaSyntaxError:
            continue
        if any((value := _correlation(daily, leader.daily_pnl)) is not None
               and abs(value) > SAME_IDEA_CORRELATION for leader in leaders):
            continue
        metrics = (BacktestMetrics(sharpe, fitness, returns, turnover)
                   if None not in (fitness, returns, turnover) else None)
        leader = EnhancementSignal(alpha_id, expression, daily, metrics)
        # An exhausted idea still blocks its near-copies, but takes no available slot.
        leaders.append(leader)
        if len(_companion_parents(leader, used_by_term)) >= MAX_LINEAGES_PER_COMPANION:
            continue
        available.append(leader)
        if len(available) == MAX_COMPANIONS:
            break
    return tuple(available)


def _daily_series(connection, account_scope, alpha_ids) -> dict[str, dict[tuple[str, str], float]]:
    if not alpha_ids:
        return {}
    return {
        record.platform_alpha_id: pnl_increments(record.points)
        for record in list_pnl_series(connection, platform_alpha_ids=alpha_ids, account_scope=account_scope)
        if record.points
    }


def _correlation(first: Mapping[tuple[str, str], float], second: Mapping[tuple[str, str], float]) -> float | None:
    days = sorted(set(first) & set(second))
    if len(days) < _MIN_OVERLAP_DAYS:
        return None
    x = [first[day] for day in days]
    y = [second[day] for day in days]
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((v - mean_x) ** 2 for v in x)
    syy = sum((v - mean_y) ** 2 for v in y)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / math.sqrt(sxx * syy)
