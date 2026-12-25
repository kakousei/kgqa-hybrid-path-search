# -*- coding: utf-8 -*-
"""命令行演示：对单个问题运行求解流程并打印候选路径。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hpsf.calibration import LogisticCalibrator  # noqa: E402
from hpsf.pipeline import Solver  # noqa: E402
from hpsf.retrieval import ContrastiveRetriever  # noqa: E402
from hpsf.semantics import OfflineSemanticPrior  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def load_calibrations(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    out = {}
    for key, v in obj.items():
        out[key] = {
            "lam": v["lam"],
            "threshold": v["threshold"],
            "platt": LogisticCalibrator.from_dict(v["platt"]),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default="P136拍的作品的制作公司的办公点设在哪里？")
    parser.add_argument("--topic", default="P136")
    parser.add_argument("--hop", type=int, default=3)
    parser.add_argument("--method", default="full")
    args = parser.parse_args()

    with open(os.path.join(ROOT, "data", "kgqa_mh.json"), encoding="utf-8") as f:
        data = json.load(f)
    prior = OfflineSemanticPrior().fit(data["support"])
    retriever = ContrastiveRetriever(data["support"])
    calib_path = os.path.join(ROOT, "results", "calibrations.json")
    calibrations = load_calibrations(calib_path) if os.path.exists(calib_path) else {}
    solver = Solver(data, prior, retriever, calibrations=calibrations)

    qid = "demo_%08x" % (zlib.crc32((args.question + args.topic + str(args.hop)).encode("utf-8")) & 0xFFFFFFFF)
    q = {
        "id": qid,
        "question": args.question,
        "topic": args.topic,
        "topic_type": solver.kg.entity_type.get(args.topic),
        "hop": args.hop,
        "gold_chain": [],
        "answers": [],
        "split": "demo",
        "template_kind": "demo",
    }
    pred = solver.solve(q, args.method)
    exp = solver.explain(q, args.method)

    print("问题:", args.question)
    print("主题实体:", args.topic, "| 跳数:", args.hop, "| 方法:", args.method)
    if pred["abstain"]:
        print("结果: 拒答（置信度 %.4f 低于阈值 %.4f）" % (pred["confidence"], exp["threshold"]))
    else:
        print("答案:", pred["answer"], "| 置信度: %.4f" % pred["confidence"])
    if pred["path_entities"]:
        path = pred["path_entities"][0]
        for rel, ent in zip(pred["path_relations"], pred["path_entities"][1:]):
            path += " -[%s]-> %s" % (rel, ent)
        print("路径:", path)
    print("候选路径数:", pred["n_candidates"], "| 耗时: %.2f ms" % pred["time_ms"])
    print()
    print("排名  路径                                      答案   检索分   综合分   置信度")
    for i, row in enumerate(exp["rows"][:5], 1):
        r = " - ".join(row["relations"])
        print("%2d   %-40s %-6s %7.3f %7.3f %7.3f" % (
            i, r, row["answer"], row["retr_score"], row["final_score"], row["confidence"]))


if __name__ == "__main__":
    main()
