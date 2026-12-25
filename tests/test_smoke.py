# -*- coding: utf-8 -*-
"""冒烟测试：检查数据生成、校准拟合与完整流程能否正常运行。"""
from __future__ import annotations

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hpsf.data_gen import build_dataset  # noqa: E402
from hpsf.metrics import evaluate  # noqa: E402
from hpsf.pipeline import Solver  # noqa: E402
from hpsf.retrieval import ContrastiveRetriever  # noqa: E402
from hpsf.semantics import OfflineSemanticPrior  # noqa: E402


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_dataset(seed=2026)
        cls.prior = OfflineSemanticPrior().fit(cls.data["support"])
        cls.retriever = ContrastiveRetriever(cls.data["support"])
        cls.solver = Solver(cls.data, cls.prior, cls.retriever)
        cls.summary = cls.solver.fit_all_calibrations(cls.data["calib"])

    def test_dataset_shape(self):
        stats = self.data["meta"]["stats"]
        self.assertEqual(stats["n_entities"], 610)
        self.assertEqual(stats["n_triples"], 2318)
        self.assertEqual(stats["n_relations"], 12)
        self.assertEqual(stats["n_questions"]["support"], 400)
        self.assertEqual(stats["n_questions"]["calib"], 100)
        self.assertEqual(stats["n_questions"]["test_seen"], 250)
        self.assertEqual(stats["n_questions"]["test_unseen"], 250)

    def test_calibration_parameters(self):
        for key in ["full", "no_ga", "no_retrieval", "no_semantic"]:
            params = self.solver.calibrations[key]
            self.assertGreaterEqual(params["lam"], 0.0)
            self.assertGreater(params["threshold"], 0.0)
            self.assertLess(params["threshold"], 1.0)

    def test_full_pipeline(self):
        qs = random.Random(7).sample(self.data["test_unseen"], 80)
        preds = [self.solver.solve(q, "full") for q in qs]
        res = evaluate(qs, preds)
        self.assertGreater(res["hits1"], 0.65)
        self.assertGreater(res["coverage"], 0.8)
        self.assertGreater(res["path_acc"], 0.65)

    def test_retrieval_helps(self):
        qs = random.Random(7).sample(self.data["test_unseen"], 80)
        res_full = evaluate(qs, [self.solver.solve(q, "full") for q in qs])
        res_no = evaluate(qs, [self.solver.solve(q, "no_retrieval_rank") for q in qs])
        self.assertGreater(res_full["hits1"], res_no["hits1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
