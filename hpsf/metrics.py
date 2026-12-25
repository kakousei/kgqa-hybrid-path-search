# -*- coding: utf-8 -*-
"""评价指标。"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set


def answer_in_gold(answer: str, gold: Iterable[str]) -> bool:
    return answer in set(gold)


def set_f1(pred: Iterable[str], gold: Iterable[str]) -> float:
    pred_set: Set[str] = set(pred)
    gold_set: Set[str] = set(gold)
    if not pred_set or not gold_set:
        return 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0
    p = inter / len(pred_set)
    r = inter / len(gold_set)
    return 2 * p * r / (p + r)


def evaluate(questions: Sequence[dict], predictions: Sequence[dict]) -> Dict[str, float]:
    n = len(questions)
    assert n == len(predictions)
    hits = 0
    f1s: List[float] = []
    path_acc = 0
    answered = 0
    hallucination = 0
    for q, pred in zip(questions, predictions):
        gold = q["answers"]
        abstain = pred.get("abstain", False)
        answer = pred.get("answer")
        if abstain:
            answer = None
        if answer is not None and answer_in_gold(answer, gold):
            hits += 1
        # F1: 用排序后的前 |gold| 个不同答案
        if abstain:
            f1s.append(0.0)
        else:
            ranked = pred.get("ranked_answers", [])
            k = max(1, len(gold))
            f1s.append(set_f1(ranked[:k], gold))
        if tuple(pred.get("path_relations", ())) == tuple(q["gold_chain"]):
            path_acc += 1
        if not abstain:
            answered += 1
            if answer is None or not answer_in_gold(answer, gold):
                hallucination += 1
    return {
        "n": n,
        "hits1": hits / n,
        "f1": sum(f1s) / n,
        "path_acc": path_acc / n,
        "coverage": answered / n,
        "hallucination": (hallucination / answered) if answered else 0.0,
    }
