"""Persistent audit ledger recording rank outputs, policy hashes, and atomic snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from ..regatta_policy_vault.contracts import PolicySnapshot
from ..regatta_store import RegattaStore
from ..swell_win_rerank.contracts import SwellRerankReport
from .contracts import JournalEntryRecord, JournalInspectionSummary


class DinghyRankJournal:
    """SQLite-backed audit journal synchronized with regatta_policy_vault config_hash."""

    def __init__(self, store: RegattaStore) -> None:
        self.store = store
        self._last_seen_hash = ""

    def record_rerank_outcome(
        self,
        sailor_id: str,
        report: SwellRerankReport,
        policy: PolicySnapshot,
        extra_rejected: Sequence[dict[str, Any]] = (),
        created_at: int | None = None,
    ) -> JournalEntryRecord:
        if report.config_hash != policy.config_hash:
            raise ValueError(
                f"POLICY_HASH_MISMATCH: report hash {report.config_hash} != policy {policy.config_hash}"
            )
        ts = report.request_ts if created_at is None else created_at
        selected_payload = [
            {
                "rank": s.final_rank,
                "course_id": s.course_id,
                "zone_id": s.zone_id,
                "beaufort_band": s.beaufort_band,
                "prob": round(s.calibrated_prob, 6),
                "margin_sec": s.time_margin_sec,
            }
            for s in report.approved_slots
        ]
        rejected_payload = [
            {
                "course_id": b.course_id,
                "zone_id": b.zone_id,
                "reason_code": b.reason_code,
            }
            for b in report.blocked_slots
        ] + list(extra_rejected)

        digest_src = json.dumps(
            {
                "sailor_id": sailor_id,
                "version": policy.version,
                "hash": policy.config_hash,
                "ts": ts,
                "selected": [s["course_id"] for s in selected_payload],
            },
            sort_keys=True,
        )
        entry_id = "JRN-" + hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:12].upper()

        self.store.append_journal_entry(
            entry_id=entry_id,
            sailor_id=sailor_id,
            policy_version=policy.version,
            config_hash=policy.config_hash,
            status_code=report.status_code,
            selected_courses=selected_payload,
            rejected_courses=rejected_payload,
            created_at=ts,
        )
        self.store.mark_module_synchronized("course_safety_ranker", policy.config_hash, policy.version, ts)
        self.store.mark_module_synchronized("swell_win_rerank", policy.config_hash, policy.version, ts)
        self.store.mark_module_synchronized("dinghy_rank_journal", policy.config_hash, policy.version, ts)
        self._last_seen_hash = policy.config_hash

        return JournalEntryRecord(
            entry_id=entry_id,
            sailor_id=sailor_id,
            policy_version=policy.version,
            config_hash=policy.config_hash,
            status_code=report.status_code,
            selected_courses=tuple(selected_payload),
            rejected_courses=tuple(rejected_payload),
            created_at=ts,
            storage_mode="MEMORY_FALLBACK" if self.store.degraded_mode else "SQLITE_WAL",
        )

    def inspect(self, active_policy: PolicySnapshot, limit: int = 50) -> JournalInspectionSummary:
        raw_entries = self.store.list_journal_entries(limit=limit)
        entries: list[JournalEntryRecord] = []
        sync_count = 0
        stale_count = 0
        storage_mode = "MEMORY_FALLBACK" if self.store.degraded_mode else "SQLITE_WAL"
        for row in raw_entries:
            if row["config_hash"] == active_policy.config_hash:
                sync_count += 1
            else:
                stale_count += 1
            entries.append(
                JournalEntryRecord(
                    entry_id=row["entry_id"],
                    sailor_id=row["sailor_id"],
                    policy_version=row["policy_version"],
                    config_hash=row["config_hash"],
                    status_code=row["status_code"],
                    selected_courses=tuple(row["selected_courses"]),
                    rejected_courses=tuple(row["rejected_courses"]),
                    created_at=row["created_at"],
                    storage_mode=storage_mode,
                )
            )
        return JournalInspectionSummary(
            active_policy_version=active_policy.version,
            active_config_hash=active_policy.config_hash,
            degraded_mode=self.store.degraded_mode,
            degraded_reason=self.store.degraded_reason,
            total_entries=len(entries),
            synchronized_entries=sync_count,
            stale_hash_entries=stale_count,
            module_states=tuple(self.store.list_module_states()),
            entries=tuple(entries),
        )

    def export_atomic(self, output_path: str | Path) -> dict[str, Any]:
        return self.store.export_snapshot_atomic(output_path)

    def summarize_by_sailor(
        self,
        sailor_id: str,
        active_policy: PolicySnapshot,
        limit: int = 50,
    ) -> dict[str, Any]:
        summary = self.inspect(active_policy=active_policy, limit=limit)
        matching = [e for e in summary.entries if e.sailor_id == sailor_id]
        accepted_counts: dict[str, int] = {}
        rejection_reasons: dict[str, int] = {}
        stale_count = 0
        for entry in matching:
            if entry.config_hash != active_policy.config_hash:
                stale_count += 1
            for item in entry.selected_courses:
                cid = str(item.get("course_id", ""))
                accepted_counts[cid] = accepted_counts.get(cid, 0) + 1
            for rej in entry.rejected_courses:
                rcode = str(rej.get("reason_code", "UNKNOWN"))
                rejection_reasons[rcode] = rejection_reasons.get(rcode, 0) + 1
        return {
            "sailor_id": sailor_id,
            "entry_count": len(matching),
            "stale_entry_count": stale_count,
            "active_config_hash": active_policy.config_hash,
            "accepted_course_freq": accepted_counts,
            "rejection_reason_freq": rejection_reasons,
            "storage_mode": "MEMORY_FALLBACK" if self.store.degraded_mode else "SQLITE_WAL",
        }

    def reconcile_downstream_sync(self, active_policy: PolicySnapshot, ts: int) -> dict[str, Any]:
        states = self.store.list_module_states()
        drifted: list[str] = []
        synchronized: list[str] = []
        for row in states:
            mod = str(row["module_name"])
            if row["bound_config_hash"] != active_policy.config_hash or row["status"] != "SYNCHRONIZED":
                drifted.append(mod)
                self.store.mark_module_synchronized(mod, active_policy.config_hash, active_policy.version, ts)
            else:
                synchronized.append(mod)
        return {
            "active_version": active_policy.version,
            "active_config_hash": active_policy.config_hash,
            "previously_drifted": drifted,
            "already_synchronized": synchronized,
            "reconciled_at": ts,
        }
