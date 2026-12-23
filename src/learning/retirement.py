"""Only confirmed submissions and traceable inputs close research families."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache

from generation.combo_enhancement import COMBO_ENHANCEMENT, added_companion_term
from generation.formula import Binary, Call, Expression, Prefix, render_formula
from generation.ideas import COMBO_TEMPLATE_ID, combo_parent_expressions
from generation.parser import FormulaSyntaxError, parse_formula
from persistence.backtests import BacktestMutationRecord, BacktestTaskRecord
from persistence.submissions import normalize_submitted_formula


@dataclass(frozen=True, slots=True)
class ResearchRetirement:
    task_ids: frozenset[str] = frozenset()
    combo_task_ids: frozenset[str] = frozenset()
    inputs: frozenset[tuple[str, str]] = frozenset()
    # A later confirmation must not retroactively unblock an older candidate.
    seed_retired_at: dict[str, datetime] = field(default_factory=dict, hash=False)

    def blocks_combo(self, account: str, formula: str, *, parent: str | None = None) -> bool:
        """Recheck the two-signal or enhancement inputs in the batch transaction."""
        if not self.inputs:
            return False
        return ((parent is not None and (account, parent) in self.inputs)
                or any((account, text) in self.inputs for text in _source_terms(formula, parent)))


def _source_terms(formula: str, parent: str | None) -> tuple[str, ...]:
    if parent is not None:
        term = added_companion_term(parent, formula)
        if term is None:
            return ()
        # Enhancements may wrap an entire companion in zscore.
        expr = parse_formula(term).expression
        if isinstance(expr, Call) and expr.operator == "zscore" and len(expr.arguments) == 1:
            return term, render_formula(expr.arguments[0].value)
        return (term,)
    try:
        parts = combo_parent_expressions(parse_formula(formula).expression)
    except FormulaSyntaxError:
        return ()
    return tuple(render_formula(part) for part in parts or ())


def combo_source_ids(entry: BacktestTaskRecord, sources, templates: dict[str, str]) -> tuple[str, ...]:
    """Only unambiguous single-template inputs already completed when the pair was built."""
    cutoff = datetime.fromisoformat(entry.created_at)
    selected = []
    for term in _source_terms(entry.formula, None):
        ids = {s.task_id for s in sources.get((entry.account_scope, term), ())
               if s.task_id != entry.task_id and datetime.fromisoformat(s.finished_at) <= cutoff
               and s.task_id in templates and templates[s.task_id] != COMBO_TEMPLATE_ID}
        if len(ids) == 1:
            selected.extend(ids)
    return tuple(selected)


def _subtrees(expr: Expression):
    yield expr
    if isinstance(expr, Call):
        for arg in expr.arguments:
            yield from _subtrees(arg.value)
    elif isinstance(expr, Binary):
        yield from _subtrees(expr.left)
        yield from _subtrees(expr.right)
    elif isinstance(expr, Prefix):
        yield from _subtrees(expr.operand)


def derive_retirement(
    tasks: tuple[BacktestTaskRecord, ...], mutations: tuple[BacktestMutationRecord, ...],
    seed_ids: set[str], templates: dict[str, str], confirmed: dict[str, datetime],
    submitted: tuple[tuple[str, str, str, datetime], ...],
) -> ResearchRetirement:
    by_id = {t.task_id: t for t in tasks}
    links = {m.child_task_id: m for m in mutations}
    by_alpha = defaultdict(set)
    by_formula = defaultdict(set)
    sources = defaultdict(list)
    winners = dict(confirmed)
    for t in tasks:
        if t.status == "completed":
            by_alpha[t.account_scope, t.platform_alpha_id].add(t.task_id)
            by_formula[t.account_scope, normalize_submitted_formula(t.formula)].add(t.task_id)
            sources[t.account_scope, t.formula].append(t)
    for account, alpha, text, at in submitted:
        matches = by_alpha[account, alpha] or by_formula[account, text]
        if len(matches) == 1:
            key, = matches
            winners[key] = min(at, winners.get(key, at))
    if not winners:
        return ResearchRetirement()

    # The budget owner is the nearest seed or, for a stand-alone quality
    # lineage, the original task. A combination never unions its two families.
    def ancestry(k):
        seen = set()
        while True:
            if k in seen:
                raise ValueError("research_retirement_lineage_cycle")
            seen.add(k)
            yield k
            if k not in links:
                return
            parent = links[k].parent_task_id
            if by_id[parent].account_scope != by_id[k].account_scope:
                return
            k = parent

    def owner(k):
        path = ancestry(k)
        current = next(path)
        for parent in path:
            if current in seed_ids:
                break
            current = parent
        return current

    owners = {k: owner(k) for k in by_id}

    @cache
    def added_sources(step):
        entry = by_id[step]
        if templates.get(step) == COMBO_TEMPLATE_ID:
            return combo_source_ids(entry, sources, templates)
        if step not in links or links[step].action != COMBO_ENHANCEMENT:
            return ()
        terms = _source_terms(entry.formula, by_id[links[step].parent_task_id].formula)
        cutoff = datetime.fromisoformat(entry.created_at)
        ids = {s.task_id for text in terms for s in sources[entry.account_scope, text]
               if s.task_id != step and datetime.fromisoformat(s.finished_at) <= cutoff}
        return tuple(ids) if len(ids) == 1 else ()

    @cache
    def contributors(k):
        task = by_id[k]
        found = set()
        # Only recorded combination steps provide edges. A shared subexpression
        # in an unrelated formula is not evidence of contribution.
        for step in ancestry(k):
            for source in added_sources(step):
                found.add(source)
                found.update(contributors(source))
        if not found:
            return frozenset()
        try:
            present = {render_formula(e) for e in _subtrees(parse_formula(task.formula).expression)}
        except FormulaSyntaxError:
            return frozenset()
        return frozenset(s for s in found if by_id[s].formula in present)

    closed: dict[str, datetime] = {}
    for k, at in winners.items():
        for source in (k, *contributors(k)):
            root = owners[source]
            closed[root] = min(at, closed.get(root, at))
    # A different task ID or setting does not make a retired expression new.
    # Block its own descendants, without linking unrelated ancestors or siblings.
    identities = {}
    for task in tasks:
        at = closed.get(owners[task.task_id])
        if at is not None:
            identity = (task.account_scope, normalize_submitted_formula(task.formula))
            identities[identity] = min(at, identities.get(identity, at))
    aliases = {t.task_id: identities.get((t.account_scope, normalize_submitted_formula(t.formula))) for t in tasks}
    retired = frozenset(k for k in by_id if any(aliases[a] is not None for a in ancestry(k)))
    seed_retired_at = {k: min(aliases[a] for a in ancestry(k) if aliases[a] is not None)
                       for k in seed_ids & retired}
    # An unsubmitted mix can still evolve. It cannot recycle a retired
    # component as an input to a new mix. Its own family stays open.
    blocked = retired | frozenset(k for k in by_id if k not in retired
                                  and any(s in retired for s in contributors(k)))
    return ResearchRetirement(retired, blocked,
                              frozenset((by_id[k].account_scope, by_id[k].formula) for k in blocked),
                              seed_retired_at)
