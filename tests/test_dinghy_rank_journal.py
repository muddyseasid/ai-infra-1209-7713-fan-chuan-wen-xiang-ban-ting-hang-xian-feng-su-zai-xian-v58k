import json
import tempfile
import unittest
from pathlib import Path

from sailing_dinghy_rank.dinghy_rank_journal import DinghyRankJournal
from sailing_dinghy_rank.regatta_policy_vault import RegattaPolicyVault
from sailing_dinghy_rank.regatta_store import RegattaStore
from sailing_dinghy_rank.swell_win_rerank.contracts import (
    RerankedCourseSlot,
    SwellRerankReport,
    WindowBlockedCourse,
)


def _sample_report(policy_version: int, config_hash: str) -> SwellRerankReport:
    return SwellRerankReport(
        policy_version=policy_version,
        config_hash=config_hash,
        request_ts=1700001800,
        cache_invalidated=False,
        approved_slots=(
            RerankedCourseSlot(1, "CRS-1", "inner_bay", "moderate_b3_b4", 0.65, 1700001800, 1700005400, 3, 3600),
        ),
        blocked_slots=(
            WindowBlockedCourse("CRS-2", "outer_reef", "fresh_b5_b6", 1700003600, 1700007200, 1700003600, 1700007200, "SWELL_WINDOW_CONFLICT:EBB"),
        ),
        status_code="OK",
    )


class TestDinghyRankJournal(unittest.TestCase):
    def test_record_and_inspect_synchronizes_modules(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        journal = DinghyRankJournal(store)
        pol = vault.active_policy()

        entry = journal.record_rerank_outcome("SLR-1", _sample_report(pol.version, pol.config_hash), pol)
        self.assertTrue(entry.entry_id.startswith("JRN-"))
        summary = journal.inspect(pol)
        self.assertEqual(summary.total_entries, 1)
        self.assertEqual(summary.synchronized_entries, 1)
        self.assertEqual(summary.stale_hash_entries, 0)
        self.assertTrue(all(m["status"] == "SYNCHRONIZED" for m in summary.module_states))

    def test_hash_mismatch_rejected_before_logging(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        journal = DinghyRankJournal(store)
        pol = vault.active_policy()
        with self.assertRaises(ValueError):
            journal.record_rerank_outcome("SLR-1", _sample_report(pol.version, "wrong_hash_0000"), pol)

    def test_policy_update_marks_older_entries_as_stale_hash(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        journal = DinghyRankJournal(store)
        pol1 = vault.active_policy()
        journal.record_rerank_outcome("SLR-1", _sample_report(pol1.version, pol1.config_hash), pol1)

        pol2 = vault.publish_from_dict({"expected_version": 1, "slot_budget": 8})
        summary = journal.inspect(pol2)
        self.assertEqual(summary.stale_hash_entries, 1)
        self.assertEqual(summary.synchronized_entries, 0)

    def test_summarize_by_sailor_aggregates_accepted_and_rejected(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        journal = DinghyRankJournal(store)
        pol = vault.active_policy()
        journal.record_rerank_outcome("SLR-77", _sample_report(pol.version, pol.config_hash), pol)
        stats = journal.summarize_by_sailor("SLR-77", pol)
        self.assertEqual(stats["entry_count"], 1)
        self.assertEqual(stats["accepted_course_freq"]["CRS-1"], 1)
        self.assertEqual(stats["rejection_reason_freq"]["SWELL_WINDOW_CONFLICT:EBB"], 1)

    def test_reconcile_downstream_sync_recovers_drifted_modules(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        journal = DinghyRankJournal(store)
        pol2 = vault.publish_from_dict({"expected_version": 1, "slot_budget": 9})
        res = journal.reconcile_downstream_sync(pol2, ts=1700003000)
        self.assertEqual(len(res["previously_drifted"]), 3)
        self.assertTrue(all(m["status"] == "SYNCHRONIZED" for m in store.list_module_states()))

    def test_unwritable_blocker_file_parent_triggers_memory_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker_file = Path(tmpdir) / "file_parent_blocker"
            blocker_file.write_text("regular-file", encoding="utf-8")
            store = RegattaStore(blocker_file / "nested.sqlite")
            vault = RegattaPolicyVault(store)
            journal = DinghyRankJournal(store)
            pol = vault.active_policy()

            self.assertTrue(store.degraded_mode)
            entry = journal.record_rerank_outcome("SLR-FALLBACK", _sample_report(pol.version, pol.config_hash), pol)
            self.assertEqual(entry.storage_mode, "MEMORY_FALLBACK")

            # Export to blocker path also degrades gracefully without crashing
            bad_export = journal.export_atomic(blocker_file / "snapshot.json")
            self.assertEqual(bad_export["export_status"], "STORAGE_FALLBACK_MEMORY")

            good_export_path = Path(tmpdir) / "ok_snapshot.json"
            good_export = journal.export_atomic(good_export_path)
            self.assertEqual(good_export["export_status"], "WRITTEN")
            loaded = json.loads(good_export_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["active_policy"]["version"], 1)
