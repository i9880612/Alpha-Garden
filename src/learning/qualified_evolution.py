from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from learning.frontiers import PARENT_ATTEMPT_BUDGET, count_parent_attempts
from learning.pnl import PnlCorrelations
from learning.quality import QUALITY_GRADES, qualified_order_key
from learning.seed_correlation import assess_seed_correlation
from learning.signal_duplicates import find_signal_duplicates
from persistence.backtests import BacktestMutationRecord, BacktestSnapshot
from persistence.pnl import PnlSeriesRecord
from persistence.submissions import PlatformSubmittedAlphaRecord


@dataclass(frozen=True, slots=True)
class QualifiedEvolutionRecord:
    task_id: str
    remaining_attempts: int
    replacement_task_id: str | None
    correlation_state: str
    parent_attempt_count: int = 0
    archived_by_descendant: bool = False

    @property
    def retired(self) -> bool:
        return self.remaining_attempts == 0 or self.replacement_task_id is not None or self.archived_by_descendant


def assess_qualified_evolution(
    checked: tuple[BacktestSnapshot, ...],
    mutations: tuple[BacktestMutationRecord, ...],
    attempted_child_task_ids: frozenset[str],
    series: tuple[PnlSeriesRecord, ...] = (),
    *, correlations: PnlCorrelations | None = None,
    quality_remaining: dict[str, int] | None = None,
    references: tuple[PlatformSubmittedAlphaRecord, ...] = (),
    archived_at: dict[str, str] | None = None,
    checked_at: dict[str, str] | None = None,
) -> tuple[QualifiedEvolutionRecord, ...]:
    """Keep individual budgets while retiring improvements and measured duplicates."""
    by_task = {snapshot.task.task_id: snapshot for snapshot in checked}
    parents = {mutation.child_task_id: mutation.parent_task_id for mutation in mutations}
    attempts = count_parent_attempts(mutations, attempted_child_task_ids)
    correlations = correlations or PnlCorrelations(series)
    states = {task_id: assess_seed_correlation(snapshot, references, series, correlations=correlations).state
              for task_id, snapshot in by_task.items()}
    priorities = {task_id: qualified_order_key(snapshot, states[task_id])
                  for task_id, snapshot in by_task.items()}
    archived_by_descendant: set[str] = set()
    archive_times = {task: datetime.fromisoformat(stamp) for task, stamp in (archived_at or {}).items()}
    check_times = {task: datetime.fromisoformat(stamp) for task, stamp in (checked_at or {}).items()}
    improvements: list[tuple[str, str]] = []
    roots: dict[str, str] = {}
    for child in sorted(checked, key=lambda s: (priorities[s.task.task_id], s.task.finished_at, s.task.task_id)):
        child_id = task_id = child.task.task_id
        visited = {task_id}
        while task_id in parents:
            task_id = parents[task_id]
            if task_id in visited:
                raise ValueError("qualified_evolution_cycle_detected")
            visited.add(task_id)
            parent = by_task.get(task_id)
            if (parent is None or parent.task.account_scope != child.task.account_scope
                    or parent.task.settings_json != child.task.settings_json):
                continue
            # Existing archives can predate quality ordering. A checked descendant
            # already ahead on Sharpe at archival proves that retirement, not a
            # new replacement or a new budget. Membership alone is insufficient.
            if (task_id in archive_times and child_id in check_times
                    and child.result.sharpe > parent.result.sharpe
                    and datetime.fromisoformat(child.task.finished_at) <= check_times[child_id] <= archive_times[task_id]):
                archived_by_descendant.add(task_id)
            if (states[child_id] in {"passed", "submitted"} and states[task_id] != "pending"
                    and child.result.grade in QUALITY_GRADES
                    and priorities[child_id] < priorities[task_id]):
                improvements.append((task_id, child_id))
        roots[child_id] = task_id

    replacements = {record.task_id: record.representative_task_id for record in find_signal_duplicates(
        tuple(s for s in checked if states[s.task.task_id] != "pending"),
        series, comparison_groups=roots, correlations=correlations, priorities=priorities,
    ) if states[record.representative_task_id] in {"passed", "submitted"}}

    duplicates = frozenset(replacements)
    for parent_id, child_id in improvements:
        # A redundant child must not retire its preferred representative or revive
        # a signal through an improvement chain. Distinct descendants keep the prior rule.
        if parent_id not in duplicates and child_id not in duplicates:
            replacements.setdefault(parent_id, child_id)
    return tuple(
        QualifiedEvolutionRecord(
            task_id=task_id,
            remaining_attempts=min(max(0, PARENT_ATTEMPT_BUDGET - attempts.get(task_id, 0)),
                                   quality_remaining[task_id] if quality_remaining is not None else PARENT_ATTEMPT_BUDGET),
            replacement_task_id=replacements.get(task_id),
            correlation_state=states[task_id],
            parent_attempt_count=attempts.get(task_id, 0),
            archived_by_descendant=task_id in archived_by_descendant,
        )
        for task_id in sorted(by_task)
    )
