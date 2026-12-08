import unittest

from sailing_dinghy_rank.sailor_ctx_prep import (
    SailorContextPreparer,
    prepare_sailor_batch,
    validate_sailor_request,
)


class TestSailorCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.preparer = SailorContextPreparer(default_seed=7713)

    def test_valid_sailor_context_and_ceiling(self) -> None:
        ctx = self.preparer.prepare_single(
            {
                "sailor_id": "SLR-OPT-10",
                "hull_class": "Optimist",
                "skill_tier": 2,
                "max_wind_kt": 24.0,
                "request_ts": 1700001000,
                "telemetry_seq": [[10.0, 0.4, 0.3], [11.0, 0.5, 0.4]],
                "valid_mask": [1, 1],
            }
        )
        self.assertEqual(ctx.hull_class, "Optimist")
        self.assertEqual(ctx.effective_wind_ceiling_kt, 16.0)
        self.assertEqual(ctx.valid_length, 2)
        self.assertEqual(ctx.diagnostic_codes, ())

    def test_unknown_hull_falls_back_with_diagnostic(self) -> None:
        ctx = validate_sailor_request(
            {
                "sailor_id": "SLR-UNK-1",
                "hull_class": "HydrofoilX",
                "skill_tier": 1,
                "max_wind_kt": 20.0,
                "telemetry_seq": [[12.0, 0.6, 0.5]],
                "valid_mask": [1],
            }
        )
        self.assertEqual(ctx.hull_class, "420")
        self.assertIn("UNKNOWN_HULL_FALLBACK:HydrofoilX->420", ctx.diagnostic_codes)
        self.assertIn("SKILL_BELOW_HULL_RECOMMENDATION", ctx.diagnostic_codes)

    def test_all_zero_mask_recovers_safely(self) -> None:
        ctx = validate_sailor_request(
            {
                "sailor_id": "SLR-ZERO-MASK",
                "hull_class": "Laser",
                "telemetry_seq": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "valid_mask": [0, 0],
            }
        )
        self.assertEqual(ctx.valid_length, 1)
        self.assertIn("ALL_MASKED_TELEMETRY_FALLBACK", ctx.diagnostic_codes)

    def test_non_finite_telemetry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_sailor_request(
                {
                    "sailor_id": "SLR-NAN",
                    "telemetry_seq": [[float("nan"), 0.5, 0.5]],
                    "valid_mask": [1],
                }
            )

    def test_mask_length_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_sailor_request(
                {
                    "sailor_id": "SLR-MISMATCH",
                    "telemetry_seq": [[12.0, 0.5, 0.5], [13.0, 0.6, 0.5]],
                    "valid_mask": [1],
                }
            )

    def test_batch_padding_aligns_to_longest_sequence(self) -> None:
        batch = prepare_sailor_batch(
            [
                {
                    "sailor_id": "S1",
                    "hull_class": "Laser",
                    "telemetry_seq": [[11.0, 0.4, 0.3]],
                    "valid_mask": [1],
                },
                {
                    "sailor_id": "S2",
                    "hull_class": "470",
                    "telemetry_seq": [[14.0, 0.8, 0.7], [15.0, 0.9, 0.8], [16.0, 1.0, 0.9]],
                    "valid_mask": [1, 1, 1],
                },
            ],
            seed=7713,
        )
        self.assertEqual(batch.status_code, "OK")
        self.assertEqual(batch.max_seq_len, 3)
        self.assertEqual(batch.padded_masks[0], (1, 0, 0))
        self.assertEqual(batch.padded_masks[1], (1, 1, 1))
        self.assertEqual(batch.padded_telemetry[0][1], (0.0, 0.0, 0.0))

    def test_empty_batch_returns_explicit_status(self) -> None:
        batch = self.preparer.prepare_batch([])
        self.assertEqual(batch.status_code, "EMPTY_SAILOR_BATCH")
        self.assertEqual(batch.max_seq_len, 0)
