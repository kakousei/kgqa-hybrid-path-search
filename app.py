# -*- coding: utf-8 -*-
"""HPSF-KGQA 本地演示服务（标准库实现，无需额外 Web 框架）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from hpsf.calibration import LogisticCalibrator  # noqa: E402
from hpsf.pipeline import METHOD_CONFIGS, Solver  # noqa: E402
from hpsf.retrieval import ContrastiveRetriever  # noqa: E402
from hpsf.semantics import OfflineSemanticPrior  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

METHOD_LABELS = [
    ("full", "HPSF（完整）"),
    ("no_calibration", "去掉特征校准"),
    ("no_retrieval", "去掉对比式检索"),
    ("no_abstain", "完整排序（不拒答）"),
    ("astar", "A*"),
    ("mcts", "MCTS"),
    ("ga", "遗传算法"),
    ("astar_mcts", "A*+MCTS"),
]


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


class State:
    def __init__(self):
        with open(os.path.join(ROOT, "data", "kgqa_mh.json"), encoding="utf-8") as f:
            self.data = json.load(f)
        self.prior = OfflineSemanticPrior().fit(self.data["support"])
        self.retriever = ContrastiveRetriever(self.data["support"])
        calib_path = os.path.join(ROOT, "results", "calibrations.json")
        calibrations = load_calibrations(calib_path) if os.path.exists(calib_path) else {}
        self.solver = Solver(self.data, self.prior, self.retriever, calibrations=calibrations)
        self.kg = self.solver.kg
        self.examples = []
        pool = self.data["test_unseen"] + self.data["test_seen"]
        for hop in (1, 2, 3):
            for q in pool:
                if q["hop"] == hop:
                    self.examples.append({
                        "question": q["question"],
                        "topic": q["topic"],
                        "hop": hop,
                        "template_kind": q["template_kind"],
                    })
                    break

    def infer_topic(self, question):
        hits = [e for e in self.kg.entity_type if e in question]
        if not hits:
            return None
        return max(hits, key=len)

    def query(self, payload):
        question = (payload.get("question") or "").strip()
        if not question:
            return {"ok": False, "error": "问题不能为空"}
        topic = (payload.get("topic") or "").strip() or self.infer_topic(question)
        if not topic or topic not in self.kg.entity_type:
            return {"ok": False, "error": "未能在问题中找到知识图谱实体，请填写主题实体"}
        try:
            hop = int(payload.get("hop", 1))
        except (TypeError, ValueError):
            return {"ok": False, "error": "跳数必须是 1、2 或 3"}
        if hop not in (1, 2, 3):
            return {"ok": False, "error": "跳数必须是 1、2 或 3"}
        method = payload.get("method", "full")
        if method not in METHOD_CONFIGS:
            return {"ok": False, "error": "未知的方法：" + str(method)}
        qid = "web_%08x" % (zlib.crc32((question + topic + str(hop)).encode("utf-8")) & 0xFFFFFFFF)
        q = {
            "id": qid,
            "question": question,
            "topic": topic,
            "topic_type": self.kg.entity_type[topic],
            "hop": hop,
            "gold_chain": [],
            "answers": [],
            "split": "web",
            "template_kind": "web",
        }
        pred = self.solver.solve(q, method)
        exp = self.solver.explain(q, method, top_n=8)
        return {
            "ok": True,
            "answer": pred["answer"],
            "abstain": pred["abstain"],
            "confidence": round(float(pred["confidence"]), 4),
            "relations": list(pred["path_relations"]),
            "entities": list(pred["path_entities"]),
            "n_candidates": pred["n_candidates"],
            "time_ms": round(float(pred["time_ms"]), 2),
            "threshold": round(float(exp["threshold"]), 4),
            "candidates": exp["rows"],
        }


STATE = None


class Handler(BaseHTTPRequestHandler):
    server_version = "HPSF-KGQA/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, content_type):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "web", "index.html"), encoding="utf-8") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/examples":
            self._json(200, {"examples": STATE.examples})
        elif path == "/api/methods":
            self._json(200, {"methods": [{"key": k, "label": v} for k, v in METHOD_LABELS]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/query":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._json(400, {"ok": False, "error": "请求格式错误"})
            return
        try:
            result = STATE.query(payload)
        except Exception as exc:
            self._json(500, {"ok": False, "error": "内部错误：" + str(exc)})
            return
        self._json(200 if result.get("ok") else 400, result)


def main():
    global STATE
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    print("loading data and calibration ...")
    STATE = State()
    print("Open http://%s:%d" % (args.host, args.port))
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
