"""Validation, hull-class capability matching, and mask-safe batch packing for sailor contexts."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from .contracts import (
    CourseCandidateInput,
    PreparedSailorBatch,
    SUPPORTED_HULL_CLASSES,
    SailorRequestContext,
)


def _coerce_telemetry_frame(raw_frame: Sequence[Any]) -> tuple[float, float, float]:
    if len(raw_frame) != 3:
        raise ValueError(f"INVALID_TELEMETRY_FRAME: expected 3 channels, got {len(raw_frame)}")
    channels: list[float] = []
    for value in raw_frame:
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("NON_FINITE_TELEMETRY: NaN/Inf telemetry channel rejected")
        channels.append(num)
    return (channels[0], channels[1], channels[2])


def validate_sailor_request(payload: dict[str, Any], default_seed: int = 7713) -> SailorRequestContext:
    sailor_id = str(payload.get("sailor_id", "")).strip()
    if not sailor_id:
        raise ValueError("MISSING_SAILOR_ID: sailor_id must be non-empty")
    hull_class = str(payload.get("hull_class", "420")).strip()
    diagnostics: list[str] = []
    if hull_class not in SUPPORTED_HULL_CLASSES:
        diagnostics.append(f"UNKNOWN_HULL_FALLBACK:{hull_class}->420")
        hull_class = "420"
    skill_tier = max(1, min(5, int(payload.get("skill_tier", 2))))
    max_wind_kt = max(1.0, float(payload.get("max_wind_kt", 20.0)))
    request_ts = int(payload.get("request_ts", 0))
    raw_seq = payload.get("telemetry_seq") or [[12.0, 0.5, 0.5]]
    seq = tuple(_coerce_telemetry_frame(frame) for frame in raw_seq)
    raw_mask = payload.get("valid_mask")
    if raw_mask is None:
        mask = tuple(1 for _ in seq)
    else:
        if len(raw_mask) != len(seq):
            raise ValueError("MASK_LENGTH_MISMATCH: valid_mask length differs from telemetry_seq")
        mask = tuple(1 if int(v) != 0 else 0 for v in raw_mask)
    if sum(mask) == 0:
        diagnostics.append("ALL_MASKED_TELEMETRY_FALLBACK")
        seq = ((12.0, 0.5, 0.5),)
        mask = (1,)
    hull_min_skill = int(SUPPORTED_HULL_CLASSES[hull_class]["min_skill"])
    if skill_tier < hull_min_skill:
        diagnostics.append("SKILL_BELOW_HULL_RECOMMENDATION")
    seed = int(payload.get("seed", default_seed))
    return SailorRequestContext(
        sailor_id=sailor_id,
        hull_class=hull_class,
        skill_tier=skill_tier,
        max_wind_kt=max_wind_kt,
        request_ts=request_ts,
        telemetry_seq=seq,
        valid_mask=mask,
        seed=seed,
        diagnostic_codes=tuple(diagnostics),
    )


def parse_course_candidates(raw_items: Sequence[dict[str, Any]]) -> tuple[CourseCandidateInput, ...]:
    parsed: list[CourseCandidateInput] = []
    for item in raw_items:
        start_ts = int(item.get("window_start_ts", 0))
        end_ts = int(item.get("window_end_ts", start_ts + 3600))
        if end_ts < start_ts:
            raise ValueError(f"INVALID_COURSE_WINDOW: {item.get('course_id')} end < start")
        logit = float(item.get("raw_logit", 0.0))
        if not math.isfinite(logit):
            raise ValueError(f"NON_FINITE_LOGIT: {item.get('course_id')}")
        parsed.append(
            CourseCandidateInput(
                course_id=str(item["course_id"]),
                zone_id=str(item.get("zone_id", "inner_bay")),
                beaufort_band=str(item.get("beaufort_band", "moderate_b3_b4")),
                raw_logit=logit,
                gust_kt=float(item.get("gust_kt", 12.0)),
                swell_m=float(item.get("swell_m", 0.6)),
                cross_current_kt=float(item.get("cross_current_kt", 0.6)),
                window_start_ts=start_ts,
                window_end_ts=end_ts,
                relevance=int(item.get("relevance", 0)),
            )
        )
    return tuple(parsed)


def prepare_sailor_batch(
    requests: Sequence[dict[str, Any]],
    seed: int = 7713,
) -> PreparedSailorBatch:
    if not requests:
        return PreparedSailorBatch(
            contexts=(),
            max_seq_len=0,
            padded_telemetry=(),
            padded_masks=(),
            batch_seed=seed,
            status_code="EMPTY_SAILOR_BATCH",
        )
    rng = random.Random(seed)
    contexts = tuple(
        validate_sailor_request(req, default_seed=seed + idx + rng.randint(0, 0))
        for idx, req in enumerate(requests)
    )
    max_len = max(len(ctx.telemetry_seq) for ctx in contexts)
    padded_seq_list: list[tuple[tuple[float, float, float], ...]] = []
    padded_mask_list: list[tuple[int, ...]] = []
    for ctx in contexts:
        pad_count = max_len - len(ctx.telemetry_seq)
        # Pad values are deterministic sentinels strictly zeroed out by valid_mask=0
        seq_padded = ctx.telemetry_seq + ((0.0, 0.0, 0.0),) * pad_count
        mask_padded = ctx.valid_mask + (0,) * pad_count
        padded_seq_list.append(seq_padded)
        padded_mask_list.append(mask_padded)
    return PreparedSailorBatch(
        contexts=contexts,
        max_seq_len=max_len,
        padded_telemetry=tuple(padded_seq_list),
        padded_masks=tuple(padded_mask_list),
        batch_seed=seed,
        status_code="OK",
    )


class SailorContextPreparer:
    """Facade for sailor context validation, candidate parsing, and batch alignment."""

    def __init__(self, default_seed: int = 7713) -> None:
        self.default_seed = default_seed

    def prepare_single(self, payload: dict[str, Any]) -> SailorRequestContext:
        return validate_sailor_request(payload, default_seed=self.default_seed)

    def prepare_batch(self, payloads: Sequence[dict[str, Any]], seed: int | None = None) -> PreparedSailorBatch:
        return prepare_sailor_batch(payloads, seed=self.default_seed if seed is None else seed)

    def parse_candidates(self, raw_items: Sequence[dict[str, Any]]) -> tuple[CourseCandidateInput, ...]:
        return parse_course_candidates(raw_items)
