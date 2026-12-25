# -*- coding: utf-8 -*-
"""小样本特征校准模块：逻辑回归（Platt 缩放）与校准指标。"""
from __future__ import annotations

import json
from typing import List, Sequence, Tuple

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticCalibrator:
    """在标准化特征上拟合逻辑回归，输出路径正确的概率。"""

    def __init__(self, l2: float = 0.01, lr: float = 0.5, steps: int = 900) -> None:
        self.l2 = l2
        self.lr = lr
        self.steps = steps
        self.mu = None
        self.sigma = None
        self.w = None
        self.b = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LogisticCalibrator":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0)
        self.sigma[self.sigma < 1e-6] = 1.0
        Z = (X - self.mu) / self.sigma
        n, d = Z.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(self.steps):
            p = _sigmoid(Z @ w + b)
            diff = p - y
            gw = Z.T @ diff / n + self.l2 * w
            gb = diff.mean()
            w -= self.lr * gw
            b -= self.lr * gb
        self.w = w
        self.b = float(b)
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Z = (X - self.mu) / self.sigma
        return _sigmoid(Z @ self.w + self.b)

    def to_dict(self) -> dict:
        return {
            "mu": self.mu.tolist(),
            "sigma": self.sigma.tolist(),
            "w": self.w.tolist(),
            "b": self.b,
            "l2": self.l2,
        }

    @classmethod
    def from_dict(cls, obj: dict) -> "LogisticCalibrator":
        cal = cls(l2=obj.get("l2", 0.01))
        cal.mu = np.asarray(obj["mu"], dtype=float)
        cal.sigma = np.asarray(obj["sigma"], dtype=float)
        cal.w = np.asarray(obj["w"], dtype=float)
        cal.b = float(obj["b"])
        return cal


def expected_calibration_error(conf: Sequence[float], correct: Sequence[float], n_bins: int = 10) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not mask.any():
            continue
        ece += mask.sum() / len(conf) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def brier_score(conf: Sequence[float], correct: Sequence[float]) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return 0.0
    return float(np.mean((conf - correct) ** 2))


def select_threshold(conf: Sequence[float], correct: Sequence[float],
                     target_precision: float = 0.9) -> float:
    """在校准集上选择满足精度要求且覆盖率最大的置信度阈值。"""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return 0.5
    thresholds = np.unique(conf)
    best_t = float(np.max(conf) + 1e-6)
    best_cov = -1.0
    for t in thresholds:
        mask = conf >= t
        if not mask.any():
            continue
        precision = correct[mask].mean()
        if precision >= target_precision:
            cov = mask.mean()
            if cov > best_cov:
                best_cov = cov
                best_t = float(t)
    if best_cov < 0:
        return 0.5
    return best_t
