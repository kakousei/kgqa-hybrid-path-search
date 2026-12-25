# -*- coding: utf-8 -*-
"""根据实验结果绘制论文图表。"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

METHOD_CN = {
    "freq": "频次枚举",
    "greedy": "语义束搜索",
    "astar": "A*",
    "mcts": "MCTS",
    "ga": "遗传算法",
    "astar_mcts": "A*+MCTS",
    "full": "HPSF（本文）",
}

ABL_CN = {
    "no_abstain": "完整模型",
    "no_ga_rank": "去掉遗传算法",
    "no_retrieval_rank": "去掉对比式检索",
    "no_calibration": "去掉特征校准",
    "no_semantic_rank": "去掉语义引导",
}


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def framework():
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EAF1FB", ec="#2F5597", fs=10.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=12, linewidth=1.2, color="#404040"))

    box(0.15, 1.15, 1.55, 1.3, "输入\n问题 / 主题实体 / 跳数")
    box(2.15, 2.15, 2.0, 1.1, "语义引导\nLLM接口 / 离线先验", fc="#FFF4E0", ec="#BF8F00")
    box(2.15, 0.15, 2.0, 1.3, "对比检索库\n支持集问题与路径", fc="#EAF6EA", ec="#548235")
    box(4.65, 0.75, 2.35, 2.05, "混合路径搜索\nA* 启发式搜索\nMCTS 树搜索\n遗传算法全局优化", fc="#EAF1FB", ec="#2F5597")
    box(7.45, 0.75, 2.2, 2.05, "校准与决策\n特征权重校准\nPlatt 置信度校准\n阈值拒答", fc="#F3EAF7", ec="#7030A0")
    box(10.05, 1.15, 1.7, 1.3, "输出\n答案 + 推理路径\n或拒答")

    arrow(1.7, 1.8, 2.15, 1.8)
    arrow(4.15, 2.5, 4.65, 2.3)
    arrow(4.15, 0.75, 4.65, 1.05)
    arrow(7.0, 1.8, 7.45, 1.8)
    arrow(9.65, 1.8, 10.05, 1.8)
    ax.text(6.0, 0.28, "候选路径集合", ha="center", fontsize=9.5, color="#555555")
    ax.text(8.55, 0.28, "排序与置信度", ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig1_framework.png"), dpi=220)
    plt.close(fig)


def main_comparison():
    main = load("main_results.json")
    methods = ["freq", "greedy", "astar", "mcts", "ga", "astar_mcts", "full"]
    seen = [main["test_seen"][m]["hits1"] for m in methods]
    unseen = [main["test_unseen"][m]["hits1"] for m in methods]
    x = np.arange(len(methods))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ax.bar(x - w / 2, seen, w, label="见过模板", color="#8FAADC")
    ax.bar(x + w / 2, unseen, w, label="未见改写", color="#2F5597")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_CN[m] for m in methods], fontsize=9.5)
    ax.set_ylabel("Hits@1")
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    for i, v in enumerate(unseen):
        ax.text(i + w / 2, v + 0.015, "%.2f" % v, ha="center", fontsize=8, color="#2F5597")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_main_comparison.png"), dpi=220)
    plt.close(fig)


def calibration_curve():
    sweep = load("calibration_sweep.json")
    ks = [r["K"] for r in sweep]
    rank = [r["hits1_rank_mean"] for r in sweep]
    cov = [r["coverage_mean"] for r in sweep]
    ece_raw = [r["ece_raw_mean"] for r in sweep]
    ece_cal = [r["ece_cal_mean"] for r in sweep]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axes[0]
    ax.plot(ks, rank, marker="o", label="排序 Hits@1", color="#2F5597")
    ax.plot(ks, cov, marker="s", label="覆盖率", color="#BF8F00")
    ax.set_xlabel("校准样本数 K")
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.05)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("（a）排序性能与覆盖率", fontsize=11)

    ax = axes[1]
    ax.plot(ks, ece_raw, marker="^", label="校准前 ECE", color="#A6A6A6")
    ax.plot(ks, ece_cal, marker="o", label="Platt 校准后 ECE", color="#7030A0")
    ax.set_xlabel("校准样本数 K")
    ax.set_ylabel("ECE")
    ax.set_ylim(0, 0.7)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("（b）置信度校准误差", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_calibration.png"), dpi=220)
    plt.close(fig)


def threshold_curve():
    rows = load("threshold_sweep.json")
    rows = [r for r in rows if 0.5 <= r["threshold"] <= 0.85]
    rows.sort(key=lambda r: r["coverage"])
    cov = [r["coverage"] for r in rows]
    prec = [r["precision"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(cov, prec, marker="o", color="#2F5597", linewidth=1.4)
    for r in rows:
        if r["threshold"] in (0.8, 0.85):
            ax.annotate("τ=%.2f" % r["threshold"], (r["coverage"], r["precision"]),
                        textcoords="offset points", xytext=(4, 6), fontsize=7.5)
    ax.scatter([1.0], [0.8], marker="*", s=110, color="#C00000", zorder=5)
    ax.annotate("默认阈值 0.63", (1.0, 0.8), textcoords="offset points",
                xytext=(-62, 8), fontsize=7.5, color="#C00000")
    ax.axhline(0.9, linestyle="--", color="#C00000", linewidth=1)
    ax.text(0.02, 0.91, "目标精度 0.9", fontsize=8, color="#C00000")
    ax.set_xlabel("覆盖率")
    ax.set_ylabel("回答精度（1-幻觉率）")
    ax.set_xlim(0.1, 1.05)
    ax.set_ylim(0.74, 0.97)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_threshold.png"), dpi=220)
    plt.close(fig)


def robustness_and_hop():
    rob = load("robustness.json")
    hop = load("hop_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axes[0]
    levels = [0, 1, 2]
    for method, label, color, marker in [
        ("full", "HPSF", "#2F5597", "o"),
        ("no_calibration", "去掉特征校准", "#BF8F00", "s"),
        ("no_retrieval", "去掉对比式检索", "#A6A6A6", "^"),
    ]:
        vals = [rob["noise_%d" % lv][method]["hits1"] for lv in levels]
        ax.plot(levels, vals, marker=marker, label=label, color=color)
    ax.set_xticks(levels)
    ax.set_xticklabels(["0（原始）", "1（删除1字符）", "2（删除2字符）"])
    ax.set_ylabel("Hits@1")
    ax.set_ylim(0, 1.0)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("（a）问题文本噪声", fontsize=11)

    ax = axes[1]
    hs = [1, 2, 3]
    for method, label, color, marker in [("mcts", "MCTS", "#7F7F7F", "s"), ("full", "HPSF", "#2F5597", "o")]:
        vals = [hop["hop_%d" % h][method]["hits1"] for h in hs]
        ax.plot(hs, vals, marker=marker, label=label, color=color)
    ax.set_xticks(hs)
    ax.set_xticklabels(["1 跳", "2 跳", "3 跳"])
    ax.set_ylabel("Hits@1")
    ax.set_ylim(0, 1.05)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("（b）不同跳数", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_robustness.png"), dpi=220)
    plt.close(fig)


def main():
    framework()
    main_comparison()
    calibration_curve()
    threshold_curve()
    robustness_and_hop()
    print("figures saved to", FIG)


if __name__ == "__main__":
    main()
