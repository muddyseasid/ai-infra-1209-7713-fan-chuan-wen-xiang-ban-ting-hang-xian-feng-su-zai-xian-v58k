"""Persistent regatta policy management with monotonic version lock and downstream invalidation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..regatta_store import RegattaStore, StoredPolicyRecord
from .contracts import (
    DOWNSTREAM_BOUND_MODULES,
    PolicyPublishInput,
    PolicySnapshot,
    SwellRestrictionWindow,
)


def _normalize_policy_payload(raw: dict[str, Any]) -> dict[str, Any]:
    quotas = {str(k): float(v) for k, v in (raw.get("beaufort_quotas") or {}).items()}
    total_q = sum(quotas.values())
    if total_q <= 0.0:
        raise ValueError("INVALID_QUOTAS: beaufort_quotas sum must be positive")
    normalized_quotas = {k: round(v / total_q, 6) for k, v in sorted(quotas.items())}
    windows: list[dict[str, Any]] = []
    for item in raw.get("restricted_swell_windows") or []:
        s_ts = int(item["start_ts"])
        e_ts = int(item["end_ts"])
        if e_ts <= s_ts:
            raise ValueError(f"INVALID_SWELL_WINDOW: {item.get('zone_id')} end_ts <= start_ts")
        windows.append(
            {
                "zone_id": str(item["zone_id"]),
                "start_ts": s_ts,
                "end_ts": e_ts,
                "reason": str(item.get("reason", "SWELL_HAZARD")),
            }
        )
    windows.sort(key=lambda w: (w["zone_id"], w["start_ts"], w["end_ts"]))
    temp = float(raw.get("calibration_temperature", 1.45))
    if temp <= 0.0:
        raise ValueError("INVALID_TEMPERATURE: calibration_temperature must be > 0")
    return {
        "calibration_temperature": temp,
        "ood_energy_threshold": float(raw.get("ood_energy_threshold", -1.25)),
        "welford_eps": float(raw.get("welford_eps", 1e-8)),
        "sliding_window_size": max(1, int(raw.get("sliding_window_size", 3))),
        "max_consecutive_same_beaufort": max(1, int(raw.get("max_consecutive_same_beaufort", 1))),
        "beaufort_quotas": normalized_quotas,
        "restricted_swell_windows": windows,
        "slot_budget": max(1, int(raw.get("slot_budget", 10))),
    }


def _record_to_snapshot(record: StoredPolicyRecord) -> PolicySnapshot:
    data = json.loads(record.payload_json)
    windows = tuple(
        SwellRestrictionWindow(
            zone_id=str(w["zone_id"]),
            start_ts=int(w["start_ts"]),
            end_ts=int(w["end_ts"]),
            reason=str(w["reason"]),
        )
        for w in data.get("restricted_swell_windows", [])
    )
    return PolicySnapshot(
        version=record.version,
        config_hash=record.config_hash,
        calibration_temperature=float(data["calibration_temperature"]),
        ood_energy_threshold=float(data["ood_energy_threshold"]),
        welford_eps=float(data["welford_eps"]),
        sliding_window_size=int(data["sliding_window_size"]),
        max_consecutive_same_beaufort=int(data["max_consecutive_same_beaufort"]),
        beaufort_quotas={str(k): float(v) for k, v in data["beaufort_quotas"].items()},
        restricted_swell_windows=windows,
        slot_budget=int(data["slot_budget"]),
        updated_at=record.updated_at,
        reason=record.reason,
    )


class RegattaPolicyVault:
    """Manages versioned regatta policies and propagates config_hash invalidation."""

    def __init__(self, store: RegattaStore, default_policy_path: str | Path | None = None) -> None:
        self.store = store
        self.default_policy_path = Path(default_policy_path) if default_policy_path else None
        self._bootstrap_default()

    def _bootstrap_default(self) -> None:
        if self.store.get_active_policy() is not None:
            return
        if self.default_policy_path and self.default_policy_path.is_file():
            raw = json.loads(self.default_policy_path.read_text(encoding="utf-8"))
        else:
            raw = {
                "calibration_temperature": 1.45,
                "ood_energy_threshold": -1.25,
                "welford_eps": 1e-8,
                "sliding_window_size": 3,
                "max_consecutive_same_beaufort": 1,
                "beaufort_quotas": {
                    "light_b1_b2": 0.25,
                    "moderate_b3_b4": 0.45,
                    "fresh_b5_b6": 0.30,
                },
                "restricted_swell_windows": [],
                "slot_budget": 10,
            }
        normalized = _normalize_policy_payload(raw)
        rec = self.store.seed_policy_if_empty(normalized, updated_at=1700000000, reason="BOOTSTRAP_POLICY")
        for mod in DOWNSTREAM_BOUND_MODULES:
            self.store.mark_module_synchronized(mod, rec.config_hash, rec.version, rec.updated_at)

    def active_policy(self) -> PolicySnapshot:
        rec = self.store.get_active_policy()
        if rec is None:
            self._bootstrap_default()
            rec = self.store.get_active_policy()
        assert rec is not None
        return _record_to_snapshot(rec)

    def publish_new_policy(self, publish_input: PolicyPublishInput) -> PolicySnapshot:
        raw_payload = {
            "calibration_temperature": publish_input.calibration_temperature,
            "ood_energy_threshold": publish_input.ood_energy_threshold,
            "welford_eps": publish_input.welford_eps,
            "sliding_window_size": publish_input.sliding_window_size,
            "max_consecutive_same_beaufort": publish_input.max_consecutive_same_beaufort,
            "beaufort_quotas": publish_input.beaufort_quotas,
            "restricted_swell_windows": [
                {
                    "zone_id": w.zone_id,
                    "start_ts": w.start_ts,
                    "end_ts": w.end_ts,
                    "reason": w.reason,
                }
                for w in publish_input.restricted_swell_windows
            ],
            "slot_budget": publish_input.slot_budget,
        }
        normalized = _normalize_policy_payload(raw_payload)
        rec = self.store.publish_policy(
            payload=normalized,
            expected_version=publish_input.expected_version,
            updated_at=publish_input.updated_at,
            reason=publish_input.reason,
            downstream_modules=DOWNSTREAM_BOUND_MODULES,
        )
        return _record_to_snapshot(rec)

    def publish_from_dict(self, raw_update: dict[str, Any], updated_at: int = 1700002500) -> PolicySnapshot:
        current = self.active_policy()
        expected = int(raw_update.get("expected_version", current.version))
        windows_raw = raw_update.get("restricted_swell_windows")
        if windows_raw is None:
            windows = current.restricted_swell_windows
        else:
            windows = tuple(
                SwellRestrictionWindow(
                    zone_id=str(w["zone_id"]),
                    start_ts=int(w["start_ts"]),
                    end_ts=int(w["end_ts"]),
                    reason=str(w.get("reason", "SWELL_HAZARD")),
                )
                for w in windows_raw
            )
        req = PolicyPublishInput(
            expected_version=expected,
            calibration_temperature=float(raw_update.get("calibration_temperature", current.calibration_temperature)),
            ood_energy_threshold=float(raw_update.get("ood_energy_threshold", current.ood_energy_threshold)),
            welford_eps=float(raw_update.get("welford_eps", current.welford_eps)),
            sliding_window_size=int(raw_update.get("sliding_window_size", current.sliding_window_size)),
            max_consecutive_same_beaufort=int(
                raw_update.get("max_consecutive_same_beaufort", current.max_consecutive_same_beaufort)
            ),
            beaufort_quotas=raw_update.get("beaufort_quotas", current.beaufort_quotas),
            restricted_swell_windows=windows,
            slot_budget=int(raw_update.get("slot_budget", current.slot_budget)),
            reason=str(raw_update.get("reason", "POLICY_UPDATE")),
            updated_at=updated_at,
        )
        return self.publish_new_policy(req)

    def verify_downstream_binding(self, module_name: str, observed_config_hash: str) -> tuple[bool, str]:
        active = self.active_policy()
        if observed_config_hash != active.config_hash:
            return False, f"POLICY_HASH_MISMATCH:{module_name}:{observed_config_hash}!={active.config_hash}"
        return True, "SYNCHRONIZED"

    def downstream_states(self) -> list[dict[str, Any]]:
        return self.store.list_module_states()
