import math
import unittest

from sailing_dinghy_rank.gust_welford_norm import GustWelfordNormalizer
from sailing_dinghy_rank.gust_welford_norm.service import compute_channel_gradient_check


class TestGustWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = GustWelfordNormalizer(eps=1e-8)

    def test_large_offset_catastrophic_cancellation(self) -> None:
        # Naive E[x^2] - E[x]^2 loses precision on 1e9 + tiny perturbations
        values = [1e9 + 0.001, 1e9 + 0.002, 1e9 + 0.003, 1e9 + 0.004]
        naive_mean_sq = sum(v * v for v in values) / len(values)
        naive_mean = sum(values) / len(values)
        naive_var = naive_mean_sq - naive_mean * naive_mean
        self.assertLessEqual(naive_var, 0.0)

        stats = self.norm.channel_stats(values, channel_name="gust_kt")
        self.assertGreater(stats.variance, 0.0)
        self.assertAlmostEqual(stats.variance, 1.25e-6, places=10)
        self.assertTrue(math.isfinite(stats.std))

    def test_zero_variance_constant_channel_safe(self) -> None:
        frame = self.norm.normalize_one(
            sailor_id="S-FLAT",
            telemetry_seq=[[12.5, 0.6, 0.5], [12.5, 0.6, 0.5], [12.5, 0.6, 0.5]],
            valid_mask=[1, 1, 1],
        )
        for st in frame.channel_stats:
            self.assertTrue(st.is_constant)
            self.assertGreater(st.std, 0.0)
        self.assertEqual(frame.pooled_z_vector, (0.0, 0.0, 0.0))
        self.assertIn("CONSTANT_CHANNEL:gust_kt", frame.diagnostic_flags)

    def test_gradient_finite_on_constant_and_perturbed_inputs(self) -> None:
        grads_flat = compute_channel_gradient_check([5.0, 5.0, 5.0], "gust_kt")
        self.assertEqual(grads_flat, (0.0, 0.0, 0.0))
        grads_var = compute_channel_gradient_check([10.0, 12.0, 14.0], "gust_kt")
        self.assertTrue(all(math.isfinite(g) for g in grads_var))

    def test_padding_mask_excludes_trailing_zeros(self) -> None:
        unpadded = self.norm.normalize_one(
            sailor_id="S-UNPAD",
            telemetry_seq=[[10.0, 0.4, 0.2], [14.0, 0.8, 0.6]],
            valid_mask=[1, 1],
        )
        padded = self.norm.normalize_one(
            sailor_id="S-UNPAD",
            telemetry_seq=[[10.0, 0.4, 0.2], [14.0, 0.8, 0.6], [0.0, 0.0, 0.0], [999.0, 99.0, 99.0]],
            valid_mask=[1, 1, 0, 0],
        )
        self.assertEqual(padded.valid_count, 2)
        for idx in range(3):
            self.assertAlmostEqual(unpadded.pooled_z_vector[idx], padded.pooled_z_vector[idx], places=10)
            self.assertAlmostEqual(unpadded.normalized_seq[0][idx], padded.normalized_seq[0][idx], places=10)

    def test_batch_invariance_across_mixed_lengths(self) -> None:
        short_seq = [[11.0, 0.5, 0.4], [15.0, 0.9, 0.8]]
        short_mask = [1, 1]
        single = self.norm.normalize_one("S-SHORT", short_seq, short_mask)

        padded_seq = short_seq + [[0.0, 0.0, 0.0]] * 6
        padded_mask = short_mask + [0] * 6
        long_seq = [[float(10 + i), 0.3 + 0.1 * i, 0.2 + 0.05 * i] for i in range(8)]
        long_mask = [1] * 8
        batched = self.norm.normalize_batch(
            [
                ("S-SHORT", padded_seq, padded_mask),
                ("S-LONG", long_seq, long_mask),
            ]
        )
        drift = self.norm.max_batch_drift(single, batched[0])
        self.assertLess(drift, 1e-12)

    def test_empty_valid_mask_returns_zeroed_diagnostics(self) -> None:
        frame = self.norm.normalize_one(
            sailor_id="S-EMPTY",
            telemetry_seq=[[10.0, 0.5, 0.5]],
            valid_mask=[0],
        )
        self.assertEqual(frame.valid_count, 0)
        self.assertIn("EMPTY_VALID_MASK_ZEROED", frame.diagnostic_flags)
        self.assertEqual(frame.pooled_z_vector, (0.0, 0.0, 0.0))
