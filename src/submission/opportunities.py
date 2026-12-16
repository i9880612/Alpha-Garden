"""Choose locally safe next submissions; each research lineage offers only its peak."""
from decimal import Decimal
from statistics import fmean

from evaluation.yearly import assess_yearly_stability
from evaluation.correlation import (
    CORRELATION_CALENDAR_YEARS, CORRELATION_CUTOFF, MIN_CORRELATION_INTERVALS, correlation_check,
)
from learning.quality import RANKED_GRADES, quality_order_key
from learning.pnl import PnlCorrelations
from learning.seed_correlation import assess_seed_correlation
from persistence.backtests import BacktestSnapshot
from persistence.pnl import PnlSeriesRecord
from persistence.submissions import PlatformSubmittedAlphaRecord


# Within the existing safe plan, allow a two-percent difference on both metrics.
QUALITY_RATIO = Decimal("0.98")


def _prefer_lower_correlation(ids, snapshots, assessments):
    """Only reorder complete, pairwise comparable groups; retain the original order for ties."""
    def stability(snapshot):
        yearly = assess_yearly_stability(getattr(snapshot, "yearly_stats", None),
                                        overall_sharpe=snapshot.result.sharpe)
        return yearly.submission_stable if yearly else None

    def risk(task_id):
        assessment = assessments[task_id]
        return fmean(value for _, value in assessment.peers), assessment.maximum

    ranked = []
    band = []
    for task_id in ids:
        s = snapshots[task_id]
        check = assessments[task_id]
        if (not check.required or check.compared != check.required
                or len(check.peers) != check.required or check.maximum is None):
            ranked.extend(sorted(band, key=risk))
            band = []
            ranked.append(task_id)
            continue
        metrics = (Decimal(str(s.result.fitness)), Decimal(str(s.result.sharpe)))
        tier = (s.result.grade, stability(s))
        if band:
            lo = tuple(map(min, low, metrics))
            hi = tuple(map(max, high, metrics))
            if tier != group or any(a < b * QUALITY_RATIO for a, b in zip(lo, hi)):
                ranked.extend(sorted(band, key=risk))
                band = []
        if not band:
            low = high = metrics
            group = tier
        else:
            low, high = lo, hi
        band.append(task_id)
    return tuple(ranked + sorted(band, key=risk))


def submission_order_key(snapshot: BacktestSnapshot) -> tuple[tuple[int, int, float, float], tuple[str, str]]:
    """Lower keys rank first. Insufficient annual evidence carries no penalty."""
    result = snapshot.result
    if result is None or snapshot.task.finished_at is None:
        raise ValueError("formal_submission_queue_result_missing")
    quality = quality_order_key(result, getattr(snapshot, "yearly_stats", None))
    return quality, (snapshot.task.finished_at, snapshot.task.task_id)


def select_submission_opportunities(
    candidates: tuple[BacktestSnapshot, ...],
    protected: tuple[BacktestSnapshot, ...],
    references: tuple[PlatformSubmittedAlphaRecord, ...],
    series: tuple[PnlSeriesRecord, ...],
    *, correlations: PnlCorrelations | None = None,
    lineage_roots: dict[str, str] | None = None,
    submitted: tuple[BacktestSnapshot, ...] = (),
    pending: tuple[BacktestSnapshot, ...] = (),
    exclusions: dict[str, str] | None = None,
) -> tuple[str, ...]:
    """Return independent next steps; recompute after each confirmed submission.

    If supplied, exclusions receives local correlation failures and missing
    evidence for this call. It does not participate in ordering or eligibility.

    Quality comes first: higher grade, then yearly IS stability within the grade,
    then Fitness, then Sharpe, and only then the step that blocks the fewest other
    eligible formulas. Submitting weaker or severely decaying alphas first would bank
    more of them through the platform's 10% rule, but weak submissions lower
    quality-weighted scores and can block a stronger alpha for good. For the same
    reason a protected formula (still being optimized) holds a candidate back only if
    it is at least as good. This is a deterministic local ordering, not a claim of
    global portfolio optimality. A final tie-break on mean and maximum submitted
    correlation never changes who can be offered. Correlation is pairwise, never a transitive family
    group. The caller must partition accounts and apply UI/source filters afterwards.

    When lineage_roots maps task ids to their research lineage root, only the peak
    formula of each lineage is ever submitted. Weaker rungs stay in the qualified
    archive even while the peak is still being optimized, and stay suppressed
    after the peak is submitted: research keeps climbing the ladder, but
    submission no longer banks every rung, so weak submissions neither dilute
    quality-weighted scores nor consume self-correlation headroom needed by
    future peaks. A strictly better descendant still supersedes a submitted peak.
    """
    correlations = correlations or PnlCorrelations(series)
    by_id = {s.task.task_id: s for s in (*candidates, *protected, *submitted, *pending)}
    # Annual stability is fixed for this plan, even when evaluating many pairs.
    priorities = {task_id: submission_order_key(s) for task_id, s in by_id.items() if s.result is not None}

    def correlation(first, second):
        a, b = by_id[first].task, by_id[second].task
        return correlations.correlation((a.account_scope, a.platform_alpha_id),
            (b.account_scope, b.platform_alpha_id), minimum_intervals=MIN_CORRELATION_INTERVALS,
            calendar_years=CORRELATION_CALENDAR_YEARS)

    def after(candidate, submitted):
        return correlation_check(correlation(candidate.task.task_id, submitted.task.task_id),
                                 candidate.result.sharpe, submitted.result.sharpe)

    assessments = {}

    def same_lineage(first, second):
        if lineage_roots is None:
            return False
        a, b = first.task.task_id, second.task.task_id
        return lineage_roots.get(a, a) == lineage_roots.get(b, b)

    def reference_state(snapshot):
        task_id = snapshot.task.task_id
        if task_id not in assessments:
            assessments[task_id] = assess_seed_correlation(
                snapshot, references, series, correlations=correlations, require_candidate_curve=True)
        return assessments[task_id].state

    # A lineage only ever submits its best formula that the submitted alphas do not
    # rule out (or already has). Every other member will never be banked, so nothing
    # needs to make way for it.
    protected_peaks = protected
    if lineage_roots is not None:
        held_ids = {s.task.task_id for s in (*submitted, *pending)}
        best: dict[str, BacktestSnapshot] = {}
        for task_id in sorted(priorities, key=priorities.get):
            snapshot = by_id[task_id]
            if snapshot.result.grade not in RANKED_GRADES:
                continue
            root = lineage_roots.get(task_id, task_id)
            if root in best:
                continue
            if task_id in held_ids or reference_state(snapshot) != "failed":
                best[root] = snapshot
        contenders = {snapshot.task.task_id for snapshot in best.values()}
        protected_peaks = tuple(s for s in protected if s.task.task_id in contenders)

        # A temporarily blocked peak cannot hand its place to a weaker rung.
        candidates = tuple(s for s in candidates if s.task.task_id in contenders)

    def preserves(candidate, other):
        # A weaker formula, sibling or non-peak never holds back a stronger one.
        a, b = candidate.task.task_id, other.task.task_id
        if a == b or same_lineage(candidate, other) or priorities[b][0] > priorities[a][0]:
            return True
        if after(other, candidate) == "passed":
            return True
        # Only inspect the other's submitted-reference eligibility when this
        # candidate would block it. Unknown evidence remains protected.
        return reference_state(other) == "failed"

    eligible = []
    for candidate in candidates:
        if not all(preserves(candidate, other) for other in protected_peaks):
            continue
        state = reference_state(candidate)
        if state == "passed":
            eligible.append(candidate)
        elif exclusions is not None and state in {"failed", "pending"}:
            exclusions[candidate.task.task_id] = state

    # Compare against the same set throughout. Missing A/B evidence must not
    # remove an independent C or make B eligible just because A was removed.
    missing = {s.task.task_id for s in eligible if any(
        other.task.task_id != s.task.task_id and correlation(s.task.task_id, other.task.task_id) is None
        for other in eligible)}
    if exclusions is not None:
        exclusions.update(dict.fromkeys(missing, "pending"))
    eligible = [s for s in eligible if s.task.task_id not in missing]
    result = []
    while eligible:
        def order(s):
            blocked = sum(other.task.task_id != s.task.task_id and after(other, s) != "passed"
                          for other in eligible)
            quality, tiebreak = priorities[s.task.task_id]
            return quality, blocked, tiebreak
        chosen = min(eligible, key=order)
        result.append(chosen.task.task_id)
        # Related successors wait for this step to be confirmed. Incompatible
        # peers remain history; independent formulas can be offered together.
        eligible = [other for other in eligible if other.task.task_id != chosen.task.task_id
                    and correlation(other.task.task_id, chosen.task.task_id) < CORRELATION_CUTOFF]
    if len(result) < 2 or not references:
        return tuple(result)
    return _prefer_lower_correlation(result, by_id, assessments)
