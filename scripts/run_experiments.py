# -*- coding: utf-8 -*-
"""运行全部实验并把结果保存为 JSON。"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hpsf.calibration import brier_score, expected_calibration_error  # noqa: E402
from hpsf.metrics import evaluate  # noqa: E402
from hpsf.pipeline import (  # noqa: E402
    ABLATION_METHODS,
    ABLATION_RANK_METHODS,
    MAIN_METHODS,
    Solver,
)
from hpsf.retrieval import ContrastiveRetriever  # noqa: E402
from hpsf.semantics import OfflineSemanticPrior  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def run_methods(solver, questions, methods):
    out = {}
    for m in methods:
        t0 = time.time()
        preds = [solver.solve(q, m) for q in questions]
        res = evaluate(questions, preds)
        res["time_avg_ms"] = float(np.mean([p["time_ms"] for p in preds])) if preds else 0.0
        res["n_candidates_avg"] = float(np.mean([p["n_candidates"] for p in preds])) if preds else 0.0
        res["total_time_s"] = time.time() - t0
        out[m] = res
        print("  %-12s hits=%.3f f1=%.3f path=%.3f cov=%.3f hal=%.3f" % (
            m, res["hits1"], res["f1"], res["path_acc"], res["coverage"], res["hallucination"]))
    return out


def fit_full_only(solver, subset, target_precision=0.9):
    info = solver.fit_calibration(subset, pool_key="full", use_retrieval=True,
                                  target_precision=target_precision)
    solver.calibrations["full"] = {
        "lam": info["lam"], "platt": info["platt"], "threshold": info["threshold"],
    }
    return info


def corrupt_question(q, level, seed):
    if level <= 0:
        return q
    rng = random.Random(seed)
    text = q["question"]
    topic = q["topic"]
    idx = text.find(topic)
    protected = set()
    if idx >= 0:
        protected = set(range(idx, idx + len(topic)))
    candidates = [i for i in range(len(text)) if i not in protected and text[i] not in "？?。"]
    k = min(level, len(candidates))
    drop = set(rng.sample(candidates, k))
    noisy = "".join(ch for i, ch in enumerate(text) if i not in drop)
    nq = copy.deepcopy(q)
    nq["question"] = noisy
    nq["id"] = q["id"] + "_n%d" % level
    return nq


def main():
    t_start = time.time()
    with open(os.path.join(ROOT, "data", "kgqa_mh.json"), encoding="utf-8") as f:
        data = json.load(f)
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    prior = OfflineSemanticPrior().fit(data["support"])
    retriever = ContrastiveRetriever(data["support"])
    solver = Solver(data, prior, retriever)

    print("== 1. 校准拟合 ==")
    calib_summary = solver.fit_all_calibrations(data["calib"], target_precision=0.9)
    for k, v in calib_summary.items():
        print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})

    test_seen = data["test_seen"]
    test_unseen = data["test_unseen"]
    test_all = test_seen + test_unseen

    print("== 2. 主对比实验 ==")
    main_results = {}
    for split, qs in [("test_seen", test_seen), ("test_unseen", test_unseen), ("test_all", test_all)]:
        print(" --", split)
        main_results[split] = run_methods(solver, qs, MAIN_METHODS)

    print("== 3. 消融实验 ==")
    ablation_results = {}
    for split, qs in [("test_unseen", test_unseen), ("test_all", test_all)]:
        print(" --", split)
        ablation_results[split] = run_methods(solver, qs, ABLATION_METHODS)

    print("== 3b. 排序阶段消融（关闭拒答） ==")
    ablation_rank_results = {}
    for split, qs in [("test_unseen", test_unseen), ("test_all", test_all)]:
        print(" --", split)
        ablation_rank_results[split] = run_methods(solver, qs, ABLATION_RANK_METHODS)

    print("== 4. 小样本校准曲线 ==")
    calib_sweep = []
    for K in [10, 20, 40, 80]:
        rows = []
        for rep in range(3):
            rng = random.Random(1000 + K * 10 + rep)
            subset = rng.sample(data["calib"], K)
            solver.calibrations = {}
            info = fit_full_only(solver, subset)
            preds = [solver.solve(q, "full") for q in test_unseen]
            res = evaluate(test_unseen, preds)
            preds_rank = [solver.solve(q, "no_abstain") for q in test_unseen]
            res_rank = evaluate(test_unseen, preds_rank)
            # 校准前后对比（top-1 置信度）
            lam = info["lam"]
            platt = info["platt"]
            raw_confs = []
            cal_confs = []
            corrects = []
            for q in test_unseen:
                cands = solver.candidate_pool(q, "full")
                retr = solver._retrieval_scores(q, cands, True)
                scores = [c.raw_score + lam * retr.get(c.relations, 0.0) for c in cands]
                idx = int(np.argmax(scores))
                s = scores[idx]
                raw_confs.append(float(np.clip(s / (1.0 + abs(s)), 0.0, 1.0)))
                cal_confs.append(float(platt.predict_proba(np.asarray([[s]]))[0]))
                corrects.append(1.0 if cands[idx].entities[-1] in set(q["answers"]) else 0.0)
            rows.append({
                "K": K,
                "rep": rep,
                "lam": info["lam"],
                "threshold": info["threshold"],
                "hits1": res["hits1"],
                "f1": res["f1"],
                "path_acc": res["path_acc"],
                "coverage": res["coverage"],
                "hallucination": res["hallucination"],
                "hits1_rank": res_rank["hits1"],
                "f1_rank": res_rank["f1"],
                "path_acc_rank": res_rank["path_acc"],
                "ece_raw": expected_calibration_error(raw_confs, corrects),
                "ece_cal": expected_calibration_error(cal_confs, corrects),
                "brier_raw": brier_score(raw_confs, corrects),
                "brier_cal": brier_score(cal_confs, corrects),
            })
        calib_sweep.append({
            "K": K,
            "hits1_mean": float(np.mean([r["hits1"] for r in rows])),
            "f1_mean": float(np.mean([r["f1"] for r in rows])),
            "path_acc_mean": float(np.mean([r["path_acc"] for r in rows])),
            "coverage_mean": float(np.mean([r["coverage"] for r in rows])),
            "hallucination_mean": float(np.mean([r["hallucination"] for r in rows])),
            "hits1_rank_mean": float(np.mean([r["hits1_rank"] for r in rows])),
            "f1_rank_mean": float(np.mean([r["f1_rank"] for r in rows])),
            "path_acc_rank_mean": float(np.mean([r["path_acc_rank"] for r in rows])),
            "ece_raw_mean": float(np.mean([r["ece_raw"] for r in rows])),
            "ece_cal_mean": float(np.mean([r["ece_cal"] for r in rows])),
            "brier_raw_mean": float(np.mean([r["brier_raw"] for r in rows])),
            "brier_cal_mean": float(np.mean([r["brier_cal"] for r in rows])),
            "reps": rows,
        })
        print("  K=%d hits=%.3f hit_rank=%.3f cov=%.3f hal=%.3f ece_raw=%.3f ece_cal=%.3f" % (
            K, calib_sweep[-1]["hits1_mean"], calib_sweep[-1]["hits1_rank_mean"],
            calib_sweep[-1]["coverage_mean"],
            calib_sweep[-1]["hallucination_mean"], calib_sweep[-1]["ece_raw_mean"],
            calib_sweep[-1]["ece_cal_mean"]))

    # 恢复完整校准
    solver.calibrations = {}
    solver.fit_all_calibrations(data["calib"], target_precision=0.9)

    print("== 5. 阈值扫描 ==")
    conf_list = []
    correct_list = []
    for q in test_unseen:
        cands = solver.candidate_pool(q, "full")
        cfg, order, top_conf, _ = solver._ranked_confidence(q, cands, "full")
        top = cands[order[0]]
        conf_list.append(top_conf)
        correct_list.append(1.0 if top.entities[-1] in set(q["answers"]) else 0.0)
    conf_arr = np.asarray(conf_list)
    corr_arr = np.asarray(correct_list)
    threshold_rows = []
    for t in [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        mask = conf_arr >= t
        cov = float(mask.mean())
        prec = float(corr_arr[mask].mean()) if mask.any() else 0.0
        threshold_rows.append({
            "threshold": t,
            "coverage": cov,
            "precision": prec,
            "hallucination": 1.0 - prec if mask.any() else 0.0,
            "hits1": float((corr_arr * mask).mean()),
        })
    threshold_rows.append({"threshold": 0.0, "coverage": 1.0,
                           "precision": float(corr_arr.mean()),
                           "hallucination": float(1 - corr_arr.mean()),
                           "hits1": float(corr_arr.mean())})
    print("  threshold sweep done")

    print("== 6. 噪声鲁棒性 ==")
    robustness = {}
    for level in [0, 1, 2]:
        qs = [corrupt_question(q, level, 9000 + i + 17 * level) for i, q in enumerate(test_unseen)]
        robustness["noise_%d" % level] = run_methods(solver, qs, ["full", "no_calibration", "no_retrieval"])

    print("== 7. 按跳数分析 ==")
    hop_results = {}
    for h in [1, 2, 3]:
        qs = [q for q in test_unseen if q["hop"] == h]
        hop_results["hop_%d" % h] = run_methods(solver, qs, ["mcts", "full"])
        hop_results["hop_%d" % h]["n"] = len(qs)

    print("== 8. 案例分析 ==")
    case = None
    for q in test_unseen:
        if q["hop"] != 3:
            continue
        pred = solver.solve(q, "full")
        if pred["answer"] in set(q["answers"]) and not pred["abstain"]:
            cands = solver.candidate_pool(q, "full")
            retr = solver._retrieval_scores(q, cands, True)
            params = solver.calibrations["full"]
            lam = params["lam"]
            platt = params["platt"]
            rows = []
            for c in cands:
                s = c.raw_score + lam * retr.get(c.relations, 0.0)
                conf = float(platt.predict_proba(np.asarray([[s]]))[0])
                rows.append({
                    "relations": list(c.relations),
                    "entities": list(c.entities),
                    "answer": c.entities[-1],
                    "rel_score": round(c.rel_score, 4),
                    "trans_score": round(c.trans_score, 4),
                    "retr_score": round(retr.get(c.relations, 0.0), 4),
                    "final_score": round(s, 4),
                    "confidence": round(conf, 4),
                    "is_gold_path": list(c.relations) == q["gold_chain"],
                })
            rows.sort(key=lambda r: r["confidence"], reverse=True)
            case = {
                "question": q,
                "prediction": {
                    "answer": pred["answer"],
                    "relations": list(pred["path_relations"]),
                    "confidence": pred["confidence"],
                    "abstain": pred["abstain"],
                },
                "top_candidates": rows[:8],
            }
            break

    stats = data["meta"]["stats"]
    calibrations_dump = {}
    for key, params in solver.calibrations.items():
        calibrations_dump[key] = {
            "lam": params["lam"],
            "threshold": params["threshold"],
            "platt": params["platt"].to_dict(),
        }
    save_json(stats, os.path.join(out_dir, "data_stats.json"))
    save_json(main_results, os.path.join(out_dir, "main_results.json"))
    save_json(ablation_results, os.path.join(out_dir, "ablation_results.json"))
    save_json(ablation_rank_results, os.path.join(out_dir, "ablation_rank_results.json"))
    save_json(calib_sweep, os.path.join(out_dir, "calibration_sweep.json"))
    save_json(threshold_rows, os.path.join(out_dir, "threshold_sweep.json"))
    save_json(robustness, os.path.join(out_dir, "robustness.json"))
    save_json(hop_results, os.path.join(out_dir, "hop_results.json"))
    save_json(case, os.path.join(out_dir, "case_study.json"))
    save_json(calibrations_dump, os.path.join(out_dir, "calibrations.json"))
    save_json(calib_summary_to_dump(calib_summary), os.path.join(out_dir, "calibration_summary.json"))
    print("done in %.1f s" % (time.time() - t_start))


def calib_summary_to_dump(summary):
    out = {}
    for k, v in summary.items():
        out[k] = {kk: vv for kk, vv in v.items() if kk != "platt"}
    return out


if __name__ == "__main__":
    main()
