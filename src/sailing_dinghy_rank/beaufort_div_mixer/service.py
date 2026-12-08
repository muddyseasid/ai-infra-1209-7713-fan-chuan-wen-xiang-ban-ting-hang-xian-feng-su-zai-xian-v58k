"""Hamilton largest-remainder quota conservation and sliding-window wind-band dispersal."""

from __future__ import annotations

import math
from typing import Sequence

from ..course_safety_ranker.contracts import CourseScoreItem
from ..regatta_policy_vault.contracts import PolicySnapshot
from .contracts import BandQuotaAllocation, BeaufortMixResult, MixedCourseSlot


def allocate_largest_remainder_quotas(
    weights: dict[str, float],
    total_slots: int,
) -> tuple[BandQuotaAllocation, ...]:
    if total_slots < 0:
        raise ValueError("INVALID_SLOT_BUDGET: total_slots cannot be negative")
    if not weights:
        return ()
    if total_slots == 0:
        return tuple(
            BandQuotaAllocation(band=b, target_weight=w, exact_quota=0.0, allocated_slots=0, remainder=0.0)
            for b, w in sorted(weights.items())
        )
    weight_sum = sum(max(0.0, float(v)) for v in weights.values())
    if weight_sum <= 0.0:
        raise ValueError("INVALID_WEIGHTS: sum of Beaufort weights must be positive")
    normalized = {k: max(0.0, float(v)) / weight_sum for k, v in weights.items()}

    raw_rows: list[tuple[str, float, float, int, float]] = []
    floor_total = 0
    for band in sorted(normalized):
        w = normalized[band]
        exact = total_slots * w
        base = math.floor(exact + 1e-12)
        rem = max(0.0, exact - base)
        floor_total += base
        raw_rows.append((band, w, exact, base, rem))

    leftover = total_slots - floor_total
    # Deterministic tie-breaking: descending remainder, then ascending band name
    ranked_for_extra = sorted(raw_rows, key=lambda row: (-row[4], row[0]))
    extra_map = {band: 0 for band, _, _, _, _ in raw_rows}
    for idx in range(max(0, leftover)):
        chosen_band = ranked_for_extra[idx % len(ranked_for_extra)][0]
        extra_map[chosen_band] += 1

    allocations = tuple(
        BandQuotaAllocation(
            band=band,
            target_weight=w,
            exact_quota=exact,
            allocated_slots=base + extra_map[band],
            remainder=rem,
        )
        for band, w, exact, base, rem in raw_rows
    )
    assert sum(a.allocated_slots for a in allocations) == total_slots
    return allocations


def _consecutive_run_length(sequence: Sequence[str], candidate_band: str) -> int:
    run = 0
    for item in reversed(sequence):
        if item == candidate_band:
            run += 1
        else:
            break
    return run


def apply_sliding_wind_dispersal(
    candidates: Sequence[CourseScoreItem],
    quotas: tuple[BandQuotaAllocation, ...],
    sliding_window_size: int = 3,
    max_consecutive: int = 1,
    total_budget: int = 10,
) -> tuple[tuple[MixedCourseSlot, ...], int]:
    if not candidates or total_budget <= 0:
        return (), 0

    quota_remaining = {q.band: q.allocated_slots for q in quotas}
    pool = sorted(candidates, key=lambda c: (-c.calibrated_prob, c.course_id))
    selected: list[MixedCourseSlot] = []
    chosen_bands: list[str] = []
    used_ids: set[str] = set()

    target_count = min(total_budget, len(pool))
    while len(selected) < target_count:
        recent_win = chosen_bands[-max(1, sliding_window_size - 1) :] if sliding_window_size > 1 else []
        best_item: CourseScoreItem | None = None
        best_score = -1e18
        best_penalized = False

        for item in pool:
            if item.course_id in used_ids:
                continue
            band = item.beaufort_band
            run_len = _consecutive_run_length(chosen_bands, band)
            rem_quota = quota_remaining.get(band, 0)
            window_hits = sum(1 for b in recent_win if b == band)

            score = item.calibrated_prob
            penalized = False
            if rem_quota <= 0:
                score -= 0.45
                penalized = True
            if run_len >= max_consecutive:
                score -= 0.65 * (run_len - max_consecutive + 1)
                penalized = True
            if window_hits > 0:
                score -= 0.12 * window_hits
                penalized = True

            if score > best_score:
                best_score = score
                best_item = item
                best_penalized = penalized

        if best_item is None:
            break
        used_ids.add(best_item.course_id)
        chosen_bands.append(best_item.beaufort_band)
        if quota_remaining.get(best_item.beaufort_band, 0) > 0:
            quota_remaining[best_item.beaufort_band] -= 1
        selected.append(
            MixedCourseSlot(
                position=len(selected) + 1,
                course_id=best_item.course_id,
                zone_id=best_item.zone_id,
                beaufort_band=best_item.beaufort_band,
                calibrated_prob=best_item.calibrated_prob,
                window_start_ts=best_item.window_start_ts,
                window_end_ts=best_item.window_end_ts,
                relevance=best_item.relevance,
                dispersal_penalty_applied=best_penalized,
            )
        )

    max_run = 0
    cur_run = 0
    prev = ""
    for band in chosen_bands:
        if band == prev:
            cur_run += 1
        else:
            prev = band
            cur_run = 1
        if cur_run > max_run:
            max_run = cur_run
    return tuple(selected), max_run


class BeaufortDiversityMixer:
    """Facade combining Hamilton quota conservation with sliding-window wind dispersal."""

    def mix(
        self,
        candidates: Sequence[CourseScoreItem],
        policy: PolicySnapshot,
        budget_override: int | None = None,
    ) -> BeaufortMixResult:
        budget = policy.slot_budget if budget_override is None else budget_override
        quotas = allocate_largest_remainder_quotas(policy.beaufort_quotas, total_slots=budget)
        allocated_sum = sum(q.allocated_slots for q in quotas)
        ordered, max_run = apply_sliding_wind_dispersal(
            candidates=candidates,
            quotas=quotas,
            sliding_window_size=policy.sliding_window_size,
            max_consecutive=policy.max_consecutive_same_beaufort,
            total_budget=budget,
        )
        status = "OK" if ordered else "EMPTY_MIX_INPUT"
        return BeaufortMixResult(
            policy_version=policy.version,
            config_hash=policy.config_hash,
            total_budget=budget,
            allocated_sum=allocated_sum,
            quotas=quotas,
            ordered_slots=ordered,
            max_consecutive_run=max_run,
            status_code=status,
        )
