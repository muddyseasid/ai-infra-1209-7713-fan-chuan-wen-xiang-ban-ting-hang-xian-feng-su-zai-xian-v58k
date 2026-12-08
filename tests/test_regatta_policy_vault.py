import tempfile
import unittest
from pathlib import Path

from sailing_dinghy_rank.regatta_policy_vault import (
    DOWNSTREAM_BOUND_MODULES,
    RegattaPolicyVault,
)
from sailing_dinghy_rank.regatta_store import RegattaStore, RegattaVersionConflictError


class TestRegattaPolicyVault(unittest.TestCase):
    def test_bootstrap_initializes_v1_and_synchronizes_downstream(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        snap = vault.active_policy()
        self.assertEqual(snap.version, 1)
        self.assertEqual(len(snap.config_hash), 16)
        states = vault.downstream_states()
        self.assertEqual({s["module_name"] for s in states}, set(DOWNSTREAM_BOUND_MODULES))
        self.assertTrue(all(s["status"] == "SYNCHRONIZED" for s in states))

    def test_stale_version_rejected_and_hash_propagates(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        v1 = vault.active_policy()
        v2 = vault.publish_from_dict({"expected_version": 1, "slot_budget": 12, "reason": "EXPAND_FLEET"})
        self.assertEqual(v2.version, 2)
        self.assertNotEqual(v1.config_hash, v2.config_hash)

        states = vault.downstream_states()
        self.assertTrue(all(s["bound_config_hash"] == v2.config_hash for s in states))
        self.assertTrue(all(s["status"] == "INVALIDATED_PENDING_RECOMPUTE" for s in states))

        with self.assertRaises(RegattaVersionConflictError) as ctx:
            vault.publish_from_dict({"expected_version": 1, "slot_budget": 8})
        self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
        self.assertEqual(vault.active_policy().version, 2)

    def test_verify_downstream_binding_detects_hash_drift(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        v1 = vault.active_policy()
        vault.publish_from_dict({"expected_version": 1, "calibration_temperature": 1.8})
        ok, msg = vault.verify_downstream_binding("course_safety_ranker", v1.config_hash)
        self.assertFalse(ok)
        self.assertIn("POLICY_HASH_MISMATCH", msg)

    def test_invalid_temperature_rejected(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        with self.assertRaises(ValueError):
            vault.publish_from_dict({"expected_version": 1, "calibration_temperature": 0.0})

    def test_invalid_swell_window_rejected(self) -> None:
        store = RegattaStore(":memory:")
        vault = RegattaPolicyVault(store)
        with self.assertRaises(ValueError):
            vault.publish_from_dict(
                {
                    "expected_version": 1,
                    "restricted_swell_windows": [
                        {"zone_id": "outer_reef", "start_ts": 5000, "end_ts": 4000}
                    ],
                }
            )

    def test_sqlite_wal_persistence_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "regatta.sqlite"
            v1_store = RegattaStore(db_path)
            v1_vault = RegattaPolicyVault(v1_store)
            v2 = v1_vault.publish_from_dict({"expected_version": 1, "slot_budget": 14})

            reopened_store = RegattaStore(db_path)
            reopened_vault = RegattaPolicyVault(reopened_store)
            loaded = reopened_vault.active_policy()
            self.assertEqual(loaded.version, 2)
            self.assertEqual(loaded.config_hash, v2.config_hash)
            self.assertEqual(loaded.slot_budget, 14)
