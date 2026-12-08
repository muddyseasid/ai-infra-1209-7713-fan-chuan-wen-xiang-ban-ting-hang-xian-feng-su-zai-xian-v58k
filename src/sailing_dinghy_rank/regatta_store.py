"""SQLite WAL ledger for regatta policies, invalidation markers, and atomic exports."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RegattaVersionConflictError(RuntimeError):
    """Raised when an optimistic-lock version check fails on policy update."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.code = "STALE_POLICY_VERSION"
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_POLICY_VERSION: expected v{expected_version}, found v{actual_version}"
        )


class StorageDegradedError(OSError):
    """Raised internally when the SQLite path cannot be initialized."""

    def __init__(self, path: str, detail: str) -> None:
        self.code = "STORAGE_FALLBACK_MEMORY"
        self.path = path
        super().__init__(f"STORAGE_FALLBACK_MEMORY ({path}): {detail}")


@dataclass(frozen=True)
class StoredPolicyRecord:
    version: int
    config_hash: str
    payload_json: str
    updated_at: int
    reason: str


def compute_regatta_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class RegattaStore:
    """Thread-safe SQLite WAL persistence with automatic memory fallback on unwritable paths."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.requested_path = str(db_path) if db_path is not None else ":memory:"
        self.degraded_mode = False
        self.degraded_reason = ""
        self._mem_conn: sqlite3.Connection | None = None
        if self.requested_path == ":memory:":
            self._mem_conn = self._open_connection(":memory:")
            self._init_schema(self._mem_conn)
        else:
            try:
                target = Path(self.requested_path)
                if target.parent.exists() and not target.parent.is_dir():
                    raise NotADirectoryError(f"parent is not a directory: {target.parent}")
                target.parent.mkdir(parents=True, exist_ok=True)
                conn = self._open_connection(str(target))
                self._init_schema(conn)
                conn.close()
            except OSError as exc:
                self.degraded_mode = True
                self.degraded_reason = f"STORAGE_FALLBACK_MEMORY: {exc}"
                self._mem_conn = self._open_connection(":memory:")
                self._init_schema(self._mem_conn)

    @staticmethod
    def _open_connection(target: str) -> sqlite3.Connection:
        conn = sqlite3.connect(target, check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        if target != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _connect(self) -> tuple[sqlite3.Connection, bool]:
        if self._mem_conn is not None:
            return self._mem_conn, False
        try:
            return self._open_connection(self.requested_path), True
        except OSError as exc:
            self.degraded_mode = True
            self.degraded_reason = f"STORAGE_FALLBACK_MEMORY: {exc}"
            self._mem_conn = self._open_connection(":memory:")
            self._init_schema(self._mem_conn)
            return self._mem_conn, False

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS regatta_policies (
                    version INTEGER PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS module_invalidation_state (
                    module_name TEXT PRIMARY KEY,
                    bound_config_hash TEXT NOT NULL,
                    bound_version INTEGER NOT NULL,
                    invalidated_at INTEGER NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rank_journal_entries (
                    entry_id TEXT PRIMARY KEY,
                    sailor_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    status_code TEXT NOT NULL,
                    selected_courses_json TEXT NOT NULL,
                    rejected_courses_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wind_calibration_decisions (
                    decision_id TEXT PRIMARY KEY,
                    sensor_id TEXT NOT NULL,
                    sailor_id TEXT NOT NULL,
                    hull_class TEXT NOT NULL,
                    action TEXT NOT NULL,
                    decision_code TEXT NOT NULL,
                    calibration_source TEXT NOT NULL,
                    bias_kt REAL NOT NULL,
                    gain REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )

    def seed_policy_if_empty(self, payload: dict[str, Any], updated_at: int, reason: str = "INITIAL_SEED") -> StoredPolicyRecord:
        conn, should_close = self._connect()
        try:
            row = conn.execute("SELECT * FROM regatta_policies WHERE is_active = 1 LIMIT 1").fetchone()
            if row is not None:
                return StoredPolicyRecord(
                    version=int(row["version"]),
                    config_hash=str(row["config_hash"]),
                    payload_json=str(row["payload_json"]),
                    updated_at=int(row["updated_at"]),
                    reason=str(row["reason"]),
                )
            fp = compute_regatta_fingerprint(payload)
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            with conn:
                conn.execute(
                    "INSERT INTO regatta_policies (version, config_hash, payload_json, updated_at, reason, is_active) VALUES (?, ?, ?, ?, ?, 1)",
                    (1, fp, encoded, updated_at, reason),
                )
            return StoredPolicyRecord(1, fp, encoded, updated_at, reason)
        finally:
            if should_close:
                conn.close()

    def get_active_policy(self) -> StoredPolicyRecord | None:
        conn, should_close = self._connect()
        try:
            row = conn.execute("SELECT * FROM regatta_policies WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                return None
            return StoredPolicyRecord(
                version=int(row["version"]),
                config_hash=str(row["config_hash"]),
                payload_json=str(row["payload_json"]),
                updated_at=int(row["updated_at"]),
                reason=str(row["reason"]),
            )
        finally:
            if should_close:
                conn.close()

    def publish_policy(
        self,
        payload: dict[str, Any],
        expected_version: int,
        updated_at: int,
        reason: str,
        downstream_modules: tuple[str, ...],
    ) -> StoredPolicyRecord:
        conn, should_close = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT MAX(version) AS max_v FROM regatta_policies").fetchone()
            current_max = int(row["max_v"]) if row and row["max_v"] is not None else 0
            active_row = conn.execute("SELECT version FROM regatta_policies WHERE is_active = 1 LIMIT 1").fetchone()
            active_ver = int(active_row["version"]) if active_row is not None else current_max
            if expected_version != active_ver:
                conn.rollback()
                raise RegattaVersionConflictError(expected_version, active_ver)
            next_version = current_max + 1
            fp = compute_regatta_fingerprint(payload)
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            conn.execute("UPDATE regatta_policies SET is_active = 0 WHERE is_active = 1")
            conn.execute(
                "INSERT INTO regatta_policies (version, config_hash, payload_json, updated_at, reason, is_active) VALUES (?, ?, ?, ?, ?, 1)",
                (next_version, fp, encoded, updated_at, reason),
            )
            for mod_name in downstream_modules:
                conn.execute(
                    """
                    INSERT INTO module_invalidation_state (module_name, bound_config_hash, bound_version, invalidated_at, status)
                    VALUES (?, ?, ?, ?, 'INVALIDATED_PENDING_RECOMPUTE')
                    ON CONFLICT(module_name) DO UPDATE SET
                        bound_config_hash = excluded.bound_config_hash,
                        bound_version = excluded.bound_version,
                        invalidated_at = excluded.invalidated_at,
                        status = 'INVALIDATED_PENDING_RECOMPUTE'
                    """,
                    (mod_name, fp, next_version, updated_at),
                )
            conn.commit()
            return StoredPolicyRecord(next_version, fp, encoded, updated_at, reason)
        finally:
            if should_close:
                conn.close()

    def mark_module_synchronized(self, module_name: str, config_hash: str, version: int, ts: int) -> None:
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO module_invalidation_state (module_name, bound_config_hash, bound_version, invalidated_at, status)
                    VALUES (?, ?, ?, ?, 'SYNCHRONIZED')
                    ON CONFLICT(module_name) DO UPDATE SET
                        bound_config_hash = excluded.bound_config_hash,
                        bound_version = excluded.bound_version,
                        invalidated_at = excluded.invalidated_at,
                        status = 'SYNCHRONIZED'
                    """,
                    (module_name, config_hash, version, ts),
                )
        finally:
            if should_close:
                conn.close()

    def list_module_states(self) -> list[dict[str, Any]]:
        conn, should_close = self._connect()
        try:
            rows = conn.execute(
                "SELECT module_name, bound_config_hash, bound_version, invalidated_at, status FROM module_invalidation_state ORDER BY module_name"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            if should_close:
                conn.close()

    def append_journal_entry(
        self,
        entry_id: str,
        sailor_id: str,
        policy_version: int,
        config_hash: str,
        status_code: str,
        selected_courses: list[dict[str, Any]],
        rejected_courses: list[dict[str, Any]],
        created_at: int,
    ) -> None:
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rank_journal_entries
                    (entry_id, sailor_id, policy_version, config_hash, status_code, selected_courses_json, rejected_courses_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry_id,
                        sailor_id,
                        policy_version,
                        config_hash,
                        status_code,
                        json.dumps(selected_courses, ensure_ascii=False),
                        json.dumps(rejected_courses, ensure_ascii=False),
                        created_at,
                    ),
                )
        finally:
            if should_close:
                conn.close()

    def list_journal_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        conn, should_close = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM rank_journal_entries ORDER BY created_at DESC, entry_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            results = []
            for r in rows:
                results.append(
                    {
                        "entry_id": r["entry_id"],
                        "sailor_id": r["sailor_id"],
                        "policy_version": int(r["policy_version"]),
                        "config_hash": r["config_hash"],
                        "status_code": r["status_code"],
                        "selected_courses": json.loads(r["selected_courses_json"]),
                        "rejected_courses": json.loads(r["rejected_courses_json"]),
                        "created_at": int(r["created_at"]),
                    }
                )
            return results
        finally:
            if should_close:
                conn.close()

    def append_wind_calibration_decision(
        self,
        decision_id: str,
        sensor_id: str,
        sailor_id: str,
        hull_class: str,
        action: str,
        decision_code: str,
        calibration_source: str,
        bias_kt: float,
        gain: float,
        sample_count: int,
        payload: dict[str, Any],
        created_at: int,
    ) -> None:
        """Persist a wind calibration/gust adjudication with full evidence JSON."""
        conn, should_close = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO wind_calibration_decisions
                    (decision_id, sensor_id, sailor_id, hull_class, action, decision_code,
                     calibration_source, bias_kt, gain, sample_count, evidence_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        sensor_id,
                        sailor_id,
                        hull_class,
                        action,
                        decision_code,
                        calibration_source,
                        float(bias_kt),
                        float(gain),
                        int(sample_count),
                        json.dumps(payload, ensure_ascii=False),
                        int(created_at),
                    ),
                )
        finally:
            if should_close:
                conn.close()

    def list_wind_calibration_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        conn, should_close = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM wind_calibration_decisions ORDER BY created_at DESC, decision_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "decision_id": r["decision_id"],
                    "sensor_id": r["sensor_id"],
                    "sailor_id": r["sailor_id"],
                    "hull_class": r["hull_class"],
                    "action": r["action"],
                    "decision_code": r["decision_code"],
                    "calibration_source": r["calibration_source"],
                    "bias_kt": float(r["bias_kt"]),
                    "gain": float(r["gain"]),
                    "sample_count": int(r["sample_count"]),
                    "evidence": json.loads(r["evidence_json"]),
                    "created_at": int(r["created_at"]),
                }
                for r in rows
            ]
        finally:
            if should_close:
                conn.close()

    def export_snapshot_atomic(self, output_path: str | Path) -> dict[str, Any]:
        active = self.get_active_policy()
        snapshot = {
            "degraded_mode": self.degraded_mode,
            "degraded_reason": self.degraded_reason,
            "active_policy": (
                {
                    "version": active.version,
                    "config_hash": active.config_hash,
                    "reason": active.reason,
                    "updated_at": active.updated_at,
                }
                if active
                else None
            ),
            "module_states": self.list_module_states(),
            "recent_entries": self.list_journal_entries(limit=25),
        }
        target = Path(output_path)
        try:
            if target.parent.exists() and not target.parent.is_dir():
                raise NotADirectoryError(f"parent is not a directory: {target.parent}")
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".regatta_", suffix=".json", dir=str(target.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(snapshot, handle, ensure_ascii=False, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, target)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            snapshot["export_status"] = "WRITTEN"
            snapshot["export_path"] = str(target)
        except OSError as exc:
            snapshot["export_status"] = "STORAGE_FALLBACK_MEMORY"
            snapshot["export_error"] = str(exc)
        return snapshot
