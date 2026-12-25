# -*- coding: utf-8 -*-
"""生成 KGQA-MH 基准数据并保存到 data/ 目录。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hpsf.data_gen import build_dataset  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    out_dir = os.path.join(ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    data = build_dataset(seed=2026)
    path = os.path.join(out_dir, "kgqa_mh.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    stats = data["meta"]["stats"]
    print("saved:", path)
    print("entities:", stats["n_entities"], "triples:", stats["n_triples"], "relations:", stats["n_relations"])
    print("questions:", stats["n_questions"])
    print("by hop:", stats["n_by_hop"])


if __name__ == "__main__":
    main()
