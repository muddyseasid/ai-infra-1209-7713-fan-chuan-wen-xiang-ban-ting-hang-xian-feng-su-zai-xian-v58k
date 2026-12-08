"""Shifted-Softmax/LogSumExp scoring, temperature scaling calibration, and OOD energy gate."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Sequence

from ..regatta_policy_vault.contracts import PolicySnapshot
from ..sailor_ctx_prep.contracts import CourseCandidateInput, SailorRequestContext
from .contracts import (
    CourseRankOutput,
    CourseScoreItem,
    OODTelemetryProbe,
    StalePolicyCacheError,
)


def shifted_log_sum_exp(logits: Sequence[float], temperature: float = 1.0) -> float:
    if temperature <= 0.0:
        raise ValueError("INVALID_TEMPERATURE: temperature must be > 0")
    if not logits:
        raise ValueError("EMPTY_LOGITS: cannot compute log_sum_exp on empty sequence")
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    if not math.isfinite(m):
        raise ValueError("NON_FINITE_LOGITS: logits contain NaN or Inf")
    acc = sum(math.exp(v - m) for v in scaled)
    return m + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    if not logits:
        return ()
    lse = shifted_log_sum_exp(logits, temperature=temperature)
    scaled = [float(x) / temperature for x in logits]
    return tuple(math.exp(v - lse) for v in scaled)


def high_precision_softmax_reference(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """High-precision Decimal reference oracle for numerical accuracy verification."""
    if not logits:
        return ()
    getcontext().prec = 64
    temp_d = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp_d for x in logits]
    m = max(scaled)
    exps = [(v - m).exp() for v in scaled]
    total = sum(exps)
    return tuple(float(e / total) for e in exps)


def compute_free_energy_score(logits: Sequence[float], temperature: float = 1.0) -> float:
    lse = shifted_log_sum_exp(logits, temperature=temperature)
    return -temperature * lse


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    if not probs or len(probs) != len(labels):
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        indices = [
            idx
            for idx, p in enumerate(probs)
            if (low <= p < high) or (b == n_bins - 1 and abs(p - 1.0) < 1e-12)
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if labels[i] > 0 else 0.0 for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


def evaluate_ood_telemetry(
    candidate: CourseCandidateInput,
    sailor: SailorRequestContext,
    ood_energy_threshold: float,
    temperature: float,
) -> OODTelemetryProbe:
    # Reference marine envelope: gust ~ 14.5±4.2 kt, swell ~ 0.85±0.32 m, current ~ 1.1±0.45 kt
    z_gust = (candidate.gust_kt - 14.5) / 4.2
    z_swell = (candidate.swell_m - 0.85) / 0.32
    z_curr = (candidate.cross_current_kt - 1.1) / 0.45
    dist = math.sqrt(z_gust * z_gust + z_swell * z_swell + z_curr * z_curr)
    # Candidate local energy combines domain fit logit and physical penalty
    safety_margin = (sailor.effective_wind_ceiling_kt - candidate.gust_kt) / 4.0
    local_logits = (candidate.raw_logit, safety_margin)
    free_energy = compute_free_energy_score(local_logits, temperature=temperature)
    is_ood = dist > 4.5 or free_energy > abs(ood_energy_threshold) * 2.5 or candidate.gust_kt > sailor.effective_wind_ceiling_kt * 1.45
    reason = "OOD_SQUALL_REJECT" if is_ood else "IN_DOMAIN"
    return OODTelemetryProbe(
        gust_kt=candidate.gust_kt,
        swell_m=candidate.swell_m,
        cross_current_kt=candidate.cross_current_kt,
        free_energy=free_energy,
        mahalanobis_distance=dist,
        is_ood=is_ood,
        reason_code=reason,
    )


class CourseSafetyRanker:
    """Calibrated ranker bound to regatta_policy_vault config_hash."""

    def __init__(self, bound_config_hash: str = "") -> None:
        self._cached_config_hash = bound_config_hash
        self._cached_temperature: float | None = None
        self._cached_ood_threshold: float | None = None
        self._hydrated = False
        self.recompute_count = 0

    def bind_policy(self, policy: PolicySnapshot, allow_recompute: bool = True) -> bool:
        if self._cached_config_hash and self._cached_config_hash != policy.config_hash:
            if not allow_recompute:
                raise StalePolicyCacheError(policy.config_hash, self._cached_config_hash)
            self._invalidate_and_reload(policy)
            return True
        if not self._cached_config_hash or not self._hydrated:
            first_load = not self._cached_config_hash
            self._cached_config_hash = policy.config_hash
            self._cached_temperature = policy.calibration_temperature
            self._cached_ood_threshold = policy.ood_energy_threshold
            self._hydrated = True
            if first_load:
                self.recompute_count += 1
            return first_load
        return False

    def _invalidate_and_reload(self, policy: PolicySnapshot) -> None:
        self._cached_config_hash = policy.config_hash
        self._cached_temperature = policy.calibration_temperature
        self._cached_ood_threshold = policy.ood_energy_threshold
        self._hydrated = True
        self.recompute_count += 1

    def rank_candidates(
        self,
        sailor: SailorRequestContext,
        candidates: Sequence[CourseCandidateInput],
        policy: PolicySnapshot,
        strict_cache_check: bool = False,
    ) -> CourseRankOutput:
        recomputed = self.bind_policy(policy, allow_recompute=not strict_cache_check)
        if not candidates:
            return CourseRankOutput(
                sailor_id=sailor.sailor_id,
                policy_version=policy.version,
                config_hash=policy.config_hash,
                accepted_courses=(),
                rejected_courses=(),
                cache_recomputed=recomputed,
                status_code="EMPTY_CANDIDATES",
            )

        temp = self._cached_temperature if self._cached_temperature is not None else policy.calibration_temperature
        ood_thresh = self._cached_ood_threshold if self._cached_ood_threshold is not None else policy.ood_energy_threshold

        # Compute calibrated logit per candidate independently for batch invariance
        calibrated_logits: list[float] = []
        probes: list[OODTelemetryProbe] = []
        for cand in candidates:
            probe = evaluate_ood_telemetry(cand, sailor, ood_thresh, temp)
            probes.append(probe)
            wind_headroom = max(-10.0, min(5.0, (sailor.effective_wind_ceiling_kt - cand.gust_kt) * 0.15))
            calibrated_logits.append(cand.raw_logit + wind_headroom)

        probs = shifted_softmax(calibrated_logits, temperature=temp)
        global_free_energy = compute_free_energy_score(calibrated_logits, temperature=temp)

        accepted: list[CourseScoreItem] = []
        rejected: list[CourseScoreItem] = []
        for cand, cal_logit, prob, probe in zip(candidates, calibrated_logits, probs, probes):
            item = CourseScoreItem(
                course_id=cand.course_id,
                zone_id=cand.zone_id,
                beaufort_band=cand.beaufort_band,
                raw_logit=cand.raw_logit,
                calibrated_logit=cal_logit,
                calibrated_prob=prob,
                free_energy=probe.free_energy if probe.is_ood else global_free_energy,
                is_ood=probe.is_ood,
                rejection_reason=probe.reason_code if probe.is_ood else "ACCEPTED",
                window_start_ts=cand.window_start_ts,
                window_end_ts=cand.window_end_ts,
                relevance=cand.relevance,
            )
            if probe.is_ood:
                rejected.append(item)
            else:
                accepted.append(item)

        accepted.sort(key=lambda c: (-c.calibrated_prob, c.course_id))
        status = "OK" if accepted else "ALL_CANDIDATES_OOD_REJECTED"
        return CourseRankOutput(
            sailor_id=sailor.sailor_id,
            policy_version=policy.version,
            config_hash=policy.config_hash,
            accepted_courses=tuple(accepted),
            rejected_courses=tuple(rejected),
            cache_recomputed=recomputed,
            status_code=status,
        )
