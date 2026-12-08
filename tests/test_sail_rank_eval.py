import unittest

from sailing_dinghy_rank.sail_rank_eval import (
    SailRankEvaluator,
    compute_beaufort_entropy,
    compute_ndcg_at_k,
)
from sailing_dinghy_rank.sail_rank_eval.service import (
    compute_band_coverage_ratio,
    compute_precision_and_recall_at_k,
)


class TestSailRankEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = SailRankEvaluator(default_k=4, n_bins=5)

    def test_ndcg_ideal_ordering_equals_one(self) -> None:
        score, status = compute_ndcg_at_k([3, 2, 1, 0], k=4)
        self.assertEqual(status, "OK")
        self.assertAlmostEqual(score, 1.0, places=10)

    def test_empty_relevant_set_does_not_divide_by_zero(self) -> None:
        score, status = compute_ndcg_at_k([0, 0, 0], k=3)
        self.assertEqual(score, 0.0)
        self.assertEqual(status, "EMPTY_RELEVANT_SET")

        prec, rec, pr_status = compute_precision_and_recall_at_k([0, 0], total_relevant_in_pool=0, k=2)
        self.assertEqual((prec, rec, pr_status), (0.0, 0.0, "EMPTY_RELEVANT_SET"))

    def test_mixed_valid_and_empty_relevant_queries(self) -> None:
        report = self.evaluator.evaluate(
            [
                {
                    "query_id": "Q-VALID",
                    "relevances": [3, 1, 0],
                    "bands": ["light_b1_b2", "moderate_b3_b4", "fresh_b5_b6"],
                    "raw_probs": [0.95, 0.03, 0.02],
                    "calibrated_probs": [0.65, 0.25, 0.10],
                },
                {
                    "query_id": "Q-EMPTY-REL",
                    "relevances": [0, 0, 0],
                    "bands": ["moderate_b3_b4", "moderate_b3_b4", "light_b1_b2"],
                    "raw_probs": [0.90, 0.05, 0.05],
                    "calibrated_probs": [0.40, 0.35, 0.25],
                },
            ]
        )
        self.assertEqual(report.query_count, 2)
        self.assertEqual(report.valid_query_count, 1)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.status_code, "OK")
        self.assertEqual(report.per_query[1].status_code, "EMPTY_RELEVANT_SET")

    def test_beaufort_entropy_increases_with_dispersal(self) -> None:
        monotonous = compute_beaufort_entropy(["moderate_b3_b4"] * 4)
        dispersed = compute_beaufort_entropy(["light_b1_b2", "moderate_b3_b4", "fresh_b5_b6", "light_b1_b2"])
        self.assertEqual(monotonous, 0.0)
        self.assertGreater(dispersed, 1.4)

    def test_band_coverage_and_precision_recall(self) -> None:
        cov = compute_band_coverage_ratio(
            ["light_b1_b2", "moderate_b3_b4"],
            ["light_b1_b2", "moderate_b3_b4", "fresh_b5_b6"],
        )
        self.assertAlmostEqual(cov, 2.0 / 3.0, places=6)
        prec, rec, st = compute_precision_and_recall_at_k([2, 0, 1, 0], total_relevant_in_pool=3, k=3)
        self.assertEqual(st, "OK")
        self.assertAlmostEqual(prec, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(rec, 2.0 / 3.0, places=6)

    def test_ablation_and_empty_query_list(self) -> None:
        empty_rep = self.evaluator.evaluate([])
        self.assertEqual(empty_rep.status_code, "EMPTY_EVAL_QUERIES")
        ablation = self.evaluator.summarize_ablation(
            [{"query_id": "Q1", "relevances": [1, 3], "bands": ["a", "a"], "calibrated_probs": [0.95, 0.05]}],
            [{"query_id": "Q1", "relevances": [3, 1], "bands": ["a", "b"], "calibrated_probs": [0.75, 0.25]}],
        )
        self.assertGreater(ablation["ndcg_delta"], 0.0)
        self.assertGreater(ablation["entropy_delta"], 0.0)
