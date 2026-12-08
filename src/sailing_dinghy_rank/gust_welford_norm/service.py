"""Numerically stable Welford online variance and batch-invariant telemetry normalization."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    ChannelWelfordStats,
    DEFAULT_REFERENCE_MEANS,
    DEFAULT_REFERENCE_STDS,
    NormalizedTelemetryFrame,
    TELEMETRY_CHANNEL_NAMES,
    WelfordNormRequest,
)


def compute_welford_channel_stats(
    values: Sequence[float],
    channel_name: str,
    eps: float = 1e-8,
) -> ChannelWelfordStats:
    if eps <= 0.0:
        raise ValueError("INVALID_EPS: eps must be strictly positive")
    count = 0
    mean = 0.0
    m2 = 0.0
    for raw in values:
        x = float(raw)
        if not math.isfinite(x):
            raise ValueError(f"NON_FINITE_CHANNEL_VALUE: {channel_name} received {raw}")
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    if count == 0:
        return ChannelWelfordStats(
            channel=channel_name,
            count=0,
            mean=0.0,
            m2=0.0,
            variance=0.0,
            std=math.sqrt(eps),
            is_constant=True,
        )
    # Clamp tiny negative rounding noise near zero while preserving true positive m2
    variance = max(0.0, m2 / count)
    is_constant = variance <= 1e-18
    std = math.sqrt(variance + eps)
    return ChannelWelfordStats(
        channel=channel_name,
        count=count,
        mean=mean,
        m2=m2,
        variance=variance,
        std=std,
        is_constant=is_constant,
    )


def compute_channel_gradient_check(
    values: Sequence[float],
    channel_name: str,
    eps: float = 1e-8,
) -> tuple[float, ...]:
    """Compute exact centered analytical derivative dz_i / dx_i for finite-diff stability audit."""
    stats = compute_welford_channel_stats(values, channel_name=channel_name, eps=eps)
    n = stats.count
    if n == 0:
        return ()
    if stats.is_constant:
        return tuple(0.0 for _ in range(n))
    inv_std = 1.0 / stats.std
    inv_var = 1.0 / (stats.variance + eps)
    grads: list[float] = []
    for raw in values:
        centered = float(raw) - stats.mean
        dz = inv_std * ((1.0 - 1.0 / n) - (centered * centered * inv_var) / n)
        grads.append(dz)
    return tuple(grads)


def normalize_telemetry_sequence(request: WelfordNormRequest) -> NormalizedTelemetryFrame:
    if len(request.telemetry_seq) != len(request.valid_mask):
        raise ValueError("MASK_LENGTH_MISMATCH: sequence and mask length differ")
    valid_frames = [
        frame for frame, flag in zip(request.telemetry_seq, request.valid_mask) if int(flag) == 1
    ]
    diagnostics: list[str] = []
    if not valid_frames:
        diagnostics.append("EMPTY_VALID_MASK_ZEROED")
        zero_stats = tuple(
            compute_welford_channel_stats([], name, eps=request.eps)
            for name in TELEMETRY_CHANNEL_NAMES
        )
        zero_seq = tuple((0.0, 0.0, 0.0) for _ in request.telemetry_seq)
        return NormalizedTelemetryFrame(
            sailor_id=request.sailor_id,
            channel_stats=zero_stats,
            normalized_seq=zero_seq,
            pooled_z_vector=(0.0, 0.0, 0.0),
            valid_count=0,
            diagnostic_flags=tuple(diagnostics),
        )

    channel_stats: list[ChannelWelfordStats] = []
    for ch_idx, ch_name in enumerate(TELEMETRY_CHANNEL_NAMES):
        ch_vals = [frame[ch_idx] for frame in valid_frames]
        st = compute_welford_channel_stats(ch_vals, ch_name, eps=request.eps)
        if st.is_constant:
            diagnostics.append(f"CONSTANT_CHANNEL:{ch_name}")
        channel_stats.append(st)

    normalized_seq: list[tuple[float, float, float]] = []
    pooled_acc = [0.0, 0.0, 0.0]
    for frame, flag in zip(request.telemetry_seq, request.valid_mask):
        if int(flag) != 1:
            normalized_seq.append((0.0, 0.0, 0.0))
            continue
        z_row: list[float] = []
        for ch_idx in range(3):
            st = channel_stats[ch_idx]
            if request.use_reference_scale:
                ref_mean = DEFAULT_REFERENCE_MEANS[ch_idx]
                ref_std = math.sqrt(DEFAULT_REFERENCE_STDS[ch_idx] ** 2 + request.eps)
                z_val = (float(frame[ch_idx]) - ref_mean) / ref_std
            elif st.is_constant:
                z_val = 0.0
            else:
                z_val = (float(frame[ch_idx]) - st.mean) / st.std
            z_row.append(z_val)
            pooled_acc[ch_idx] += z_val
        normalized_seq.append((z_row[0], z_row[1], z_row[2]))

    valid_n = len(valid_frames)
    pooled_z = (
        pooled_acc[0] / valid_n,
        pooled_acc[1] / valid_n,
        pooled_acc[2] / valid_n,
    )
    return NormalizedTelemetryFrame(
        sailor_id=request.sailor_id,
        channel_stats=tuple(channel_stats),
        normalized_seq=tuple(normalized_seq),
        pooled_z_vector=pooled_z,
        valid_count=valid_n,
        diagnostic_flags=tuple(diagnostics),
    )


def normalize_telemetry_batch(
    requests: Sequence[WelfordNormRequest],
) -> tuple[NormalizedTelemetryFrame, ...]:
    """Normalize each sequence independently so padding length never alters inference outputs."""
    return tuple(normalize_telemetry_sequence(req) for req in requests)


class GustWelfordNormalizer:
    """Facade exposing single-pass Welford statistics and batch-invariant normalization."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    def channel_stats(self, values: Sequence[float], channel_name: str = "gust_kt") -> ChannelWelfordStats:
        return compute_welford_channel_stats(values, channel_name=channel_name, eps=self.eps)

    def normalize_one(
        self,
        sailor_id: str,
        telemetry_seq: Sequence[Sequence[float]],
        valid_mask: Sequence[int],
        use_reference_scale: bool = False,
    ) -> NormalizedTelemetryFrame:
        seq_tuple = tuple((float(r[0]), float(r[1]), float(r[2])) for r in telemetry_seq)
        mask_tuple = tuple(int(m) for m in valid_mask)
        req = WelfordNormRequest(
            sailor_id=sailor_id,
            telemetry_seq=seq_tuple,
            valid_mask=mask_tuple,
            eps=self.eps,
            use_reference_scale=use_reference_scale,
        )
        return normalize_telemetry_sequence(req)

    def normalize_batch(
        self,
        items: Sequence[tuple[str, Sequence[Sequence[float]], Sequence[int]]],
        use_reference_scale: bool = False,
    ) -> tuple[NormalizedTelemetryFrame, ...]:
        reqs = [
            WelfordNormRequest(
                sailor_id=sid,
                telemetry_seq=tuple((float(r[0]), float(r[1]), float(r[2])) for r in seq),
                valid_mask=tuple(int(m) for m in mask),
                eps=self.eps,
                use_reference_scale=use_reference_scale,
            )
            for sid, seq, mask in items
        ]
        return normalize_telemetry_batch(reqs)

    def max_batch_drift(
        self,
        single_frame: NormalizedTelemetryFrame,
        batched_frame: NormalizedTelemetryFrame,
    ) -> float:
        limit = min(len(single_frame.normalized_seq), len(batched_frame.normalized_seq))
        drift = 0.0
        for idx in range(limit):
            for ch in range(3):
                diff = abs(single_frame.normalized_seq[idx][ch] - batched_frame.normalized_seq[idx][ch])
                if diff > drift:
                    drift = diff
        for ch in range(3):
            pdiff = abs(single_frame.pooled_z_vector[ch] - batched_frame.pooled_z_vector[ch])
            if pdiff > drift:
                drift = pdiff
        return drift
