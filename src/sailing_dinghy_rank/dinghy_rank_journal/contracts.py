"""Contracts for dinghy ranking audit journal entries and snapshot exports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class JournalEntryRecord:
    entry_id: str
    sailor_id: str
    policy_version: int
    config_hash: str
    status_code: str
    selected_courses: tuple[dict[str, Any], ...]
    rejected_courses: tuple[dict[str, Any], ...]
    created_at: int
    storage_mode: str


@dataclass(frozen=True)
class JournalInspectionSummary:
    active_policy_version: int
    active_config_hash: str
    degraded_mode: bool
    degraded_reason: str
    total_entries: int
    synchronized_entries: int
    stale_hash_entries: int
    module_states: tuple[dict[str, Any], ...]
    entries: tuple[JournalEntryRecord, ...]
