# -*- coding: utf-8 -*-
"""把语义先验、搜索、校准与检索串联成完整求解流程。"""
from __future__ import annotations

import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import LogisticCalibrator, select_threshold
from .kg import ALL_RELATIONS, KG
from .retrieval import ContrastiveRetriever
from .search import (
    Candidate,
    astar,
    enumerate_freq,
    genetic_search,
    greedy_beam,
    mcts,
    merge_candidates,
)

METHOD_CONFIGS: Dict[str, dict] = {
    "freq": {"pool": "freq"},
    "greedy": {"pool": "greedy"},
    "astar": {"pool": "astar"},
    "mcts": {"pool": "mcts"},
    "ga": {"pool": "ga"},
    "astar_mcts": {"pool": "astar_mcts"},
    "no_ga": {"pool": "astar_mcts", "retrieval": True, "calibrated": True,
              "abstain": True, "calib_key": "no_ga"},
    "no_retrieval": {"pool": "full", "retrieval": False, "calibrated": True,
                     "abstain": True, "calib_key": "no_retrieval"},
    "no_calibration": {"pool": "full", "retrieval": True, "calibrated": False,
                       "abstain": False, "fixed_lam": 0.5},
    "no_abstain": {"pool": "full", "retrieval": True, "calibrated": True,
                   "abstain": False, "calib_key": "full"},
    "no_semantic": {"pool": "full_nosem", "retrieval": True, "calibrated": True,
                    "abstain": True, "calib_key": "no_semantic"},
    "full": {"pool": "full", "retrieval": True, "calibrated": True,
             "abstain": True, "calib_key": "full"},
    # 仅用于排序阶段的消融（关闭拒答）
    "no_ga_rank": {"pool": "astar_mcts", "retrieval": True, "calibrated": True,
                   "abstain": False, "calib_key": "no_ga"},
    "no_retrieval_rank": {"pool": "full", "retrieval": False, "calibrated": True,
                          "abstain": False, "calib_key": "no_retrieval"},
    "no_semantic_rank": {"pool": "full_nosem", "retrieval": True, "calibrated": True,
                         "abstain": False, "calib_key": "no_semantic"},
}

MAIN_METHODS = ["freq", "greedy", "astar", "mcts", "ga", "astar_mcts", "full"]
ABLATION_METHODS = ["full", "no_ga", "no_retrieval", "no_calibration", "no_abstain", "no_semantic"]
ABLATION_RANK_METHODS = ["no_abstain", "no_ga_rank", "no_retrieval_rank", "no_calibration", "no_semantic_rank"]

# 需要拟合校准参数的方法 -> (候选池, 是否使用检索)
CALIB_SPECS = {
    "full": ("full", True),
    "no_ga": ("astar_mcts", True),
    "no_retrieval": ("full", False),
    "no_semantic": ("full_nosem", True),
}

LAMBDA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


class Solver:
    def __init__(self, data: dict, prior, retriever: ContrastiveRetriever,
                 budget: Optional[dict] = None,
                 calibrations: Optional[dict] = None,
                 target_precision: float = 0.9) -> None:
        self.kg = KG.from_dict(data["kg"])
        self.prior = prior
        self.retriever = retriever
        self.budget = budget or {
            "astar_budget": 220,
            "astar_branch": 6,
            "mcts_iterations": 120,
            "mcts_branch": 8,
            "ga_pop": 36,
            "ga_gens": 24,
        }
        self.target_precision = target_precision
        self.calibrations: Dict[str, dict] = calibrations or {}
        self._cache: Dict[Tuple[str, str], List[Candidate]] = {}
        self._rel_cache: Dict[Tuple[str, bool], Dict[str, float]] = {}

    @staticmethod
    def _seed(qid: str) -> int:
        return zlib.crc32(qid.encode("utf-8")) & 0xFFFFFF

    def relation_scores(self, q: dict, semantic: bool = True) -> Dict[str, float]:
        key = (q["id"], semantic)
        if key not in self._rel_cache:
            if semantic:
                self._rel_cache[key] = self.prior.relation_scores(q["question"], q["topic"])
            else:
                self._rel_cache[key] = {r: 0.5 for r in ALL_RELATIONS}
        return self._rel_cache[key]

    def _full_search(self, q: dict, semantic: bool = True) -> List[Candidate]:
        rel_scores = self.relation_scores(q, semantic)
        topic, hop = q["topic"], q["hop"]
        b = self.budget
        a_cands = astar(self.kg, self.prior, topic, hop, rel_scores,
                        budget=b["astar_budget"], branch=b["astar_branch"], max_candidates=25)
        m_cands = mcts(self.kg, self.prior, topic, hop, rel_scores,
                       iterations=b["mcts_iterations"], branch=b["mcts_branch"],
                       max_candidates=25, seed=self._seed(q["id"]))
        seeds = [c.relations for c in merge_candidates([a_cands, m_cands], max_candidates=12)]
        g_cands = genetic_search(self.kg, self.prior, topic, hop, rel_scores,
                                 seeds=seeds, pop_size=b["ga_pop"], generations=b["ga_gens"],
                                 max_candidates=25, seed=self._seed(q["id"]))
        return merge_candidates([a_cands, m_cands, g_cands], max_candidates=45)

    def candidate_pool(self, q: dict, pool_key: str) -> List[Candidate]:
        key = (q["id"], pool_key)
        if key in self._cache:
            return self._cache[key]
        qid = q["id"]
        topic, hop = q["topic"], q["hop"]
        if pool_key == "freq":
            cands = enumerate_freq(self.kg, self.prior, topic, hop, self.relation_scores(q))
        elif pool_key == "greedy":
            cands = greedy_beam(self.kg, self.prior, topic, hop, self.relation_scores(q))
        elif pool_key == "astar":
            cands = astar(self.kg, self.prior, topic, hop, self.relation_scores(q),
                          budget=self.budget["astar_budget"], branch=self.budget["astar_branch"])
        elif pool_key == "mcts":
            cands = mcts(self.kg, self.prior, topic, hop, self.relation_scores(q),
                         iterations=self.budget["mcts_iterations"], branch=self.budget["mcts_branch"],
                         seed=self._seed(qid))
        elif pool_key == "ga":
            cands = genetic_search(self.kg, self.prior, topic, hop, self.relation_scores(q),
                                   seeds=None, pop_size=self.budget["ga_pop"],
                                   generations=self.budget["ga_gens"], seed=self._seed(qid))
        elif pool_key == "astar_mcts":
            a_cands = astar(self.kg, self.prior, topic, hop, self.relation_scores(q),
                            budget=self.budget["astar_budget"], branch=self.budget["astar_branch"])
            m_cands = mcts(self.kg, self.prior, topic, hop, self.relation_scores(q),
                           iterations=self.budget["mcts_iterations"], branch=self.budget["mcts_branch"],
                           seed=self._seed(qid))
            cands = merge_candidates([a_cands, m_cands], max_candidates=40)
        elif pool_key == "full":
            cands = self._full_search(q, semantic=True)
        elif pool_key == "full_nosem":
            cands = self._full_search(q, semantic=False)
        else:
            raise ValueError("unknown pool " + pool_key)
        self._cache[key] = cands
        return cands

    def _retrieval_scores(self, q: dict, cands: Sequence[Candidate], use_retrieval: bool):
        if not use_retrieval:
            return {}
        chains = list({c.relations for c in cands})
        return self.retriever.score_chains(q["question"], q["topic"], chains)

    def _score_candidates(self, q: dict, cands: Sequence[Candidate], method: str):
        cfg = METHOD_CONFIGS[method]
        use_retr = cfg.get("retrieval", False)
        retr = self._retrieval_scores(q, cands, use_retr)
        if cfg.get("calibrated", False):
            params = self.calibrations[cfg["calib_key"]]
            lam = params["lam"]
            s = np.asarray([
                c.raw_score + (lam * retr.get(c.relations, 0.0) if use_retr else 0.0)
                for c in cands
            ], dtype=float)
            platt = params["platt"]
            conf = platt.predict_proba(s.reshape(-1, 1)) if len(s) else np.zeros(0)
            threshold = params["threshold"]
        else:
            lam = cfg.get("fixed_lam", 0.0) if use_retr else 0.0
            s = np.asarray([
                c.raw_score + (lam * retr.get(c.relations, 0.0) if use_retr else 0.0)
                for c in cands
            ], dtype=float)
            conf = np.clip(s / (1.0 + np.abs(s)), 0.0, 1.0)
            threshold = 0.0
        order = list(np.argsort(-s))
        return cfg, order, s, conf, threshold, retr

    def _ranked_confidence(self, q: dict, cands: Sequence[Candidate], method: str):
        cfg, order, s, conf, threshold, retr = self._score_candidates(q, cands, method)
        top_conf = float(conf[order[0]])
        return cfg, order, top_conf, threshold

    def rank_pool(self, q: dict, cands: Sequence[Candidate], method: str) -> dict:
        cfg = METHOD_CONFIGS.get(method)
        if cfg is None:
            raise ValueError("unknown method " + method)
        if not cands:
            return {
                "answer": None,
                "path_relations": (),
                "path_entities": (),
                "confidence": 0.0,
                "abstain": True,
                "ranked_answers": [],
                "n_candidates": 0,
                "candidates": [],
            }
        cfg, order, top_conf, threshold = self._ranked_confidence(q, cands, method)
        ranked_cands = [cands[i] for i in order]
        top = ranked_cands[0]
        abstain = bool(cfg.get("abstain", False) and top_conf < threshold)
        ranked_answers: List[str] = []
        for c in ranked_cands:
            a = c.entities[-1]
            if a not in ranked_answers:
                ranked_answers.append(a)
        return {
            "answer": None if abstain else top.entities[-1],
            "path_relations": top.relations,
            "path_entities": top.entities,
            "confidence": top_conf,
            "abstain": abstain,
            "ranked_answers": ranked_answers,
            "n_candidates": len(cands),
            "candidates": ranked_cands[:8],
        }

    def solve(self, q: dict, method: str) -> dict:
        t0 = time.perf_counter()
        cfg = METHOD_CONFIGS[method]
        cands = self.candidate_pool(q, cfg["pool"])
        pred = self.rank_pool(q, cands, method)
        pred["time_ms"] = (time.perf_counter() - t0) * 1000.0
        return pred

    def explain(self, q: dict, method: str, top_n: int = 8) -> dict:
        """返回排序后的候选路径及各项得分，供演示系统展示。"""
        cfg = METHOD_CONFIGS[method]
        cands = self.candidate_pool(q, cfg["pool"])
        if not cands:
            return {"threshold": 0.0, "rows": []}
        cfg, order, s, conf, threshold, retr = self._score_candidates(q, cands, method)
        rows = []
        for idx in order[:top_n]:
            c = cands[idx]
            rows.append({
                "relations": list(c.relations),
                "entities": list(c.entities),
                "answer": c.entities[-1],
                "raw_score": float(c.raw_score),
                "retr_score": float(retr.get(c.relations, 0.0)),
                "final_score": float(s[idx]),
                "confidence": float(conf[idx]),
                "source": c.source,
                "above_threshold": bool(conf[idx] >= threshold),
            })
        return {"threshold": float(threshold), "rows": rows}

    # ---- 小样本特征校准 ----
    def fit_calibration(self, calib_questions: Sequence[dict], pool_key: str = "full",
                        use_retrieval: bool = True, target_precision: float = 0.9) -> dict:
        """在少量标注问题上选择检索特征权重并做 Platt 概率校准，再选拒答阈值。"""
        qdata = []
        for q in calib_questions:
            cands = self.candidate_pool(q, pool_key)
            retr = self._retrieval_scores(q, cands, use_retrieval)
            qdata.append((q, cands, retr))

        lam_grid = LAMBDA_GRID if use_retrieval else [0.0]
        best_lam, best_acc = 0.0, -1.0
        for lam in lam_grid:
            acc = 0
            for q, cands, retr in qdata:
                if not cands:
                    continue
                scores = [c.raw_score + (lam * retr.get(c.relations, 0.0) if use_retrieval else 0.0)
                          for c in cands]
                top = cands[int(np.argmax(scores))]
                acc += 1 if top.entities[-1] in set(q["answers"]) else 0
            if acc > best_acc:
                best_acc = acc
                best_lam = lam

        X: List[List[float]] = []
        y: List[float] = []
        for q, cands, retr in qdata:
            if not cands:
                continue
            scores = [c.raw_score + (best_lam * retr.get(c.relations, 0.0) if use_retrieval else 0.0)
                      for c in cands]
            idx = int(np.argmax(scores))
            top = cands[idx]
            X.append([scores[idx]])
            y.append(1.0 if top.entities[-1] in set(q["answers"]) else 0.0)
        platt = LogisticCalibrator(l2=0.001, lr=0.3, steps=700).fit(X, y)
        confs = platt.predict_proba(X)
        threshold = select_threshold(confs, y, target_precision=target_precision)
        cov = float(np.mean(confs >= threshold)) if len(confs) else 0.0
        prec = float(np.mean(np.asarray(y)[confs >= threshold])) if (confs >= threshold).any() else 0.0
        return {
            "lam": float(best_lam),
            "platt": platt,
            "threshold": float(threshold),
            "calib_acc": best_acc / max(len(qdata), 1),
            "calib_coverage": cov,
            "calib_precision": prec,
            "n_calib": len(qdata),
        }

    def fit_all_calibrations(self, calib_questions: Sequence[dict], target_precision: float = 0.9) -> dict:
        summary = {}
        for key, (pool_key, use_retr) in CALIB_SPECS.items():
            info = self.fit_calibration(calib_questions, pool_key=pool_key,
                                        use_retrieval=use_retr,
                                        target_precision=target_precision)
            self.calibrations[key] = {
                "lam": info["lam"],
                "platt": info["platt"],
                "threshold": info["threshold"],
            }
            summary[key] = {k: v for k, v in info.items() if k != "platt"}
        return summary
