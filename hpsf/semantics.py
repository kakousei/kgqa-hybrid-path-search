# -*- coding: utf-8 -*-
"""语义引导模块。

支持两种后端：
1) OfflineSemanticPrior：基于关系描述与问题文本的字符二元组相似度 + 线索词匹配，
   不依赖外部服务，实验中默认使用；
2) LLMSemanticPrior：OpenAI 兼容接口的大模型后端，通过环境变量配置后启用。
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from .kg import ALL_RELATIONS, base_relation, rel_domain_range

# 关系线索词：只覆盖训练/校准模板中出现的说法，未见过说法作为泛化测试
RELATION_CUES: Dict[str, List[str]] = {
    "导演": ["执导"],
    "^导演": ["的导演", "导演是谁", "谁导演"],
    "主演": ["主演"],
    "^主演": ["的主演", "主演有", "谁主演"],
    "编剧": ["编剧"],
    "^编剧": ["的编剧", "谁编剧"],
    "出生地": ["出生地", "出生于", "生于"],
    "^出生地": ["出生于", "出生在"],
    "创办": ["创办", "创立"],
    "^创办": ["创办者", "由谁创办", "创始人"],
    "获奖": ["获奖", "获得了", "赢得"],
    "^获奖": ["获奖者", "颁发给"],
    "类型": ["类型"],
    "^类型": ["类型下", "该类型"],
    "出品公司": ["出品公司", "出品", "制作公司"],
    "^出品公司": ["出品了", "出品方", "出品的"],
    "作品获奖": ["获奖", "获得了"],
    "^作品获奖": ["颁给了", "获奖作品"],
    "总部": ["总部"],
    "^总部": ["总部位于", "设有总部", "总部在"],
    "母公司": ["母公司"],
    "^母公司": ["母公司是", "的母公司"],
    "位于": ["位于", "上级地区"],
    "^位于": ["属于", "下辖"],
}

TYPE_WORDS: Dict[str, List[str]] = {
    "Person": ["人物", "谁"],
    "Work": ["作品", "影视", "电影", "电视剧", "片子", "剧"],
    "Org": ["公司", "机构", "组织"],
    "Place": ["地区", "地点", "哪里", "故乡"],
    "Award": ["奖项", "奖", "荣誉"],
    "Genre": ["类型", "题材", "类别"],
}


def _bigrams(text: str) -> List[str]:
    text = text.replace(" ", "").replace("\u3000", "")
    if len(text) < 2:
        return [text] if text else []
    return [text[i:i + 2] for i in range(len(text) - 1)]


class OfflineSemanticPrior:
    def __init__(self) -> None:
        self.descriptions: Dict[str, str] = {}
        for rel in ALL_RELATIONS:
            base = base_relation(rel)
            d, r = rel_domain_range(rel)
            parts = [rel.replace("^", ""), base]
            parts += RELATION_CUES.get(rel, [])
            parts += TYPE_WORDS.get(d, []) + TYPE_WORDS.get(r, [])
            self.descriptions[rel] = " ".join(parts)

        self._idf: Dict[str, float] = {}
        self._default_idf = 1.0
        self._desc_vecs: Dict[str, Counter] = {}

        self.transition_counts: Dict[str, Counter] = defaultdict(Counter)
        self.transition_totals: Counter = Counter()
        self.relation_prior: Counter = Counter()
        self.n_support = 0
        self._max_prior = 1

    # ---- 训练：从支持集估计 IDF、关系转移与关系频次 ----
    def fit(self, support_questions: List[dict]) -> "OfflineSemanticPrior":
        docs = list(self.descriptions.values()) + [q["question"] for q in support_questions]
        df: Counter = Counter()
        for d in docs:
            for bg in set(_bigrams(d)):
                df[bg] += 1
        n = len(docs)
        self._idf = {bg: math.log((n + 1.0) / (c + 1.0)) + 1.0 for bg, c in df.items()}
        self._default_idf = math.log(n + 1.0) + 1.0
        self._desc_vecs = {rel: self._vector(desc) for rel, desc in self.descriptions.items()}

        self.transition_counts = defaultdict(Counter)
        self.transition_totals = Counter()
        self.relation_prior = Counter()
        self.n_support = len(support_questions)
        for q in support_questions:
            chain = list(q["gold_chain"])
            for r in chain:
                self.relation_prior[r] += 1
            for a, b in zip(chain, chain[1:]):
                self.transition_counts[a][b] += 1
                self.transition_totals[a] += 1
        self._max_prior = max(self.relation_prior.values()) if self.relation_prior else 1
        return self

    def _vector(self, text: str) -> Counter:
        vec = Counter(_bigrams(text))
        for bg in list(vec):
            vec[bg] *= self._idf.get(bg, self._default_idf)
        return vec

    @staticmethod
    def _cosine(v1: Counter, v2: Counter) -> float:
        if not v1 or not v2:
            return 0.0
        common = set(v1) & set(v2)
        num = sum(v1[k] * v2[k] for k in common)
        n1 = math.sqrt(sum(x * x for x in v1.values()))
        n2 = math.sqrt(sum(x * x for x in v2.values()))
        return num / (n1 * n2) if n1 and n2 else 0.0

    def relation_scores(self, question: str, topic: Optional[str] = None) -> Dict[str, float]:
        """返回每个候选关系（含逆关系）的语义得分，取值约在 [0,1]。"""
        q = question
        if topic:
            q = q.replace(topic, " ")
        qv = self._vector(q)
        scores: Dict[str, float] = {}
        for rel, desc_vec in self._desc_vecs.items():
            cos = self._cosine(qv, desc_vec)
            cues = RELATION_CUES.get(rel, [])
            cue_hit = 1.0 if any(c in q for c in cues) else 0.0
            scores[rel] = 0.6 * cos + 0.4 * cue_hit
        return scores

    def transition_prob(self, prev: Optional[str], nxt: str) -> float:
        if prev is None:
            return 1.0
        total = self.transition_totals.get(prev, 0)
        count = self.transition_counts[prev].get(nxt, 0)
        return (count + 0.5) / (total + 0.5 * len(ALL_RELATIONS))

    def prior_score(self, relations: List[str]) -> float:
        if not relations:
            return 0.0
        vals = [self.relation_prior.get(r, 0) for r in relations]
        return sum(vals) / (len(vals) * max(self._max_prior, 1))


class LLMSemanticPrior:
    """OpenAI 兼容接口的大模型语义引导后端。

    需要通过环境变量配置：
      HPSF_LLM_API_KEY   必填
      HPSF_LLM_BASE_URL  默认 https://api.openai.com/v1
      HPSF_LLM_MODEL     默认 gpt-4o-mini
    返回结构与 OfflineSemanticPrior.relation_scores 一致；失败时回退到离线先验。
    """

    PROMPT_HEAD = (
        "你是知识图谱问答中的关系排序助手。给定一个问题和一组候选关系（含逆关系，前缀 ^ 表示反向遍历），"
        "请判断每个关系与问题的相关程度，输出 0 到 1 之间的分数。只输出 JSON 对象，键为关系名，值为分数。"
    )

    def __init__(self, fallback: Optional[OfflineSemanticPrior] = None) -> None:
        self.api_key = os.environ.get("HPSF_LLM_API_KEY", "")
        self.base_url = os.environ.get("HPSF_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("HPSF_LLM_MODEL", "gpt-4o-mini")
        self.fallback = fallback

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def relation_scores(self, question: str, topic: Optional[str] = None) -> Dict[str, float]:
        if not self.enabled:
            if self.fallback is None:
                return {r: 0.0 for r in ALL_RELATIONS}
            return self.fallback.relation_scores(question, topic)

        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self.PROMPT_HEAD},
                {
                    "role": "user",
                    "content": "问题：%s\n候选关系：%s" % (question, "、".join(ALL_RELATIONS)),
                },
            ],
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            scores = json.loads(text)
            out = {}
            for rel in ALL_RELATIONS:
                v = scores.get(rel, 0.0)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = 0.0
                out[rel] = max(0.0, min(1.0, v))
            return out
        except Exception:
            if self.fallback is None:
                return {r: 0.0 for r in ALL_RELATIONS}
            return self.fallback.relation_scores(question, topic)

    # 保持与离线先验一致的其余接口
    def transition_prob(self, prev: Optional[str], nxt: str) -> float:
        if self.fallback is None:
            return 1.0
        return self.fallback.transition_prob(prev, nxt)

    def prior_score(self, relations: List[str]) -> float:
        if self.fallback is None:
            return 0.0
        return self.fallback.prior_score(relations)
