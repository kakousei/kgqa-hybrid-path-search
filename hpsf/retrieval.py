# -*- coding: utf-8 -*-
"""对比式检索增强模块。

把支持集问题映射为字符二元组 TF-IDF 向量，检索出与当前问题相似的支持样本；
对候选关系序列，统计相似样本中“同序列”与“不同序列”的相似度，用正负差值
作为对比式检索得分。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

_PUNCT = re.compile(r"[？?。.,，、！!；;：:\s\u3000]")


def _clean(text: str) -> str:
    return _PUNCT.sub("", text)


def _bigrams(text: str) -> List[str]:
    text = _clean(text)
    if len(text) < 2:
        return [text] if text else []
    return [text[i:i + 2] for i in range(len(text) - 1)]


class ContrastiveRetriever:
    def __init__(self, support_questions: Sequence[dict], top_k: int = 20) -> None:
        self.top_k = top_k
        self.entries: List[dict] = []
        self._idf: Dict[str, float] = {}
        self._default_idf = 1.0
        self._vectors: List[Dict[str, float]] = []
        self._norms: List[float] = []
        docs = []
        for q in support_questions:
            text = q["question"].replace(q["topic"], "{T}")
            docs.append(text)
            self.entries.append({"text": text, "chain": tuple(q["gold_chain"])})
        df: Counter = Counter()
        for d in docs:
            for bg in set(_bigrams(d)):
                df[bg] += 1
        n = len(docs)
        self._idf = {bg: math.log((n + 1.0) / (c + 1.0)) + 1.0 for bg, c in df.items()}
        self._default_idf = math.log(n + 1.0) + 1.0
        for text in docs:
            vec = self._vector(text)
            self._vectors.append(vec)
            self._norms.append(math.sqrt(sum(v * v for v in vec.values())) or 1.0)

    def _vector(self, text: str) -> Dict[str, float]:
        vec = Counter(_bigrams(text))
        out = {}
        for bg, cnt in vec.items():
            out[bg] = cnt * self._idf.get(bg, self._default_idf)
        return out

    def _sim_to_all(self, text: str) -> List[float]:
        vec = self._vector(text)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        sims = []
        for i, ovec in enumerate(self._vectors):
            common = set(vec) & set(ovec)
            num = sum(vec[k] * ovec[k] for k in common)
            sims.append(num / (norm * self._norms[i]))
        return sims

    def score_chains(self, question: str, topic: str, chains: Sequence[Tuple[str, ...]]) -> Dict[Tuple[str, ...], float]:
        text = question.replace(topic, "{T}")
        sims = self._sim_to_all(text)
        order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[: self.top_k]
        retrieved = [(sims[i], self.entries[i]["chain"]) for i in order]
        unique_chains = set(chains)
        out: Dict[Tuple[str, ...], float] = {}
        for chain in unique_chains:
            pos = [s for s, c in retrieved if c == chain]
            neg = [s for s, c in retrieved if c != chain]
            pos_score = sum(sorted(pos, reverse=True)[:3]) / 3.0 if pos else 0.0
            neg_score = sum(sorted(neg, reverse=True)[:3]) / 3.0 if neg else 0.0
            if not neg:
                out[chain] = pos_score
            elif not pos:
                out[chain] = -neg_score
            else:
                out[chain] = pos_score - neg_score
        return out
