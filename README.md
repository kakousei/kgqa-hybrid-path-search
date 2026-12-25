# 知识图谱多跳推理的混合路径搜索框架（HPSF-KGQA）

本项目为《人工智能》课程期末论文的配套代码实现，面向知识图谱多跳问答中的路径搜索与幻觉问题，实现了语义引导、A*/MCTS 搜索、遗传算法优化、小样本特征校准与对比式检索增强的组合框架，并提供一个本地演示系统。

## 方法概览

1. **语义引导**：根据关系描述与问题的字符二元组相似度及线索词匹配，为每个候选关系打分。代码同时预留了 OpenAI 兼容接口的大模型后端，配置环境变量后即可启用。
2. **混合路径搜索**：A* 风格的启发式搜索负责高效扩展高潜力路径，MCTS 通过 UCT 平衡探索与利用，遗传算法在关系序列空间进行交叉、变异与全局寻优。
3. **小样本特征校准**：在少量标注问题上选择检索特征的权重，使用 Platt 缩放将排序得分映射为路径正确的概率，并按目标精度选择拒答阈值。
4. **对比式检索增强**：将支持集问题编码为字符二元组 TF-IDF 向量，检索相似样本，比较候选关系序列在正负样本中的支持度，得到对比式检索得分。
5. **演示系统**：标准库 HTTP 服务与单页前端，可实时查看答案、推理路径和各候选得分。

## 目录结构

```
code/
├── app.py                     # 本地演示服务
├── hpsf/
│   ├── kg.py                  # 知识图谱与关系定义
│   ├── data_gen.py            # KGQA-MH 基准数据构造
│   ├── semantics.py           # 离线语义先验 / LLM 后端
│   ├── search.py              # A*、MCTS、遗传算法、束搜索
│   ├── retrieval.py           # 对比式检索
│   ├── calibration.py         # Platt 校准与阈值选择
│   ├── pipeline.py            # 求解流程与校准拟合
│   └── metrics.py             # 评价指标
├── scripts/
│   ├── generate_data.py       # 生成基准数据
│   ├── run_experiments.py     # 运行全部实验
│   ├── make_figures.py        # 绘制论文图表
│   └── demo_cli.py            # 命令行演示
├── web/index.html             # 演示页面
├── data/kgqa_mh.json          # 已生成的数据（可复现）
├── results/                   # 实验结果 JSON
├── figures/                   # 论文图表
└── tests/test_smoke.py        # 冒烟测试
```

## 环境

- Python 3.9 及以上
- 依赖：`numpy`、`matplotlib`

```bash
pip install -r requirements.txt
```

## 复现实验

在 `code/` 目录下依次执行：

```bash
python scripts/generate_data.py
python scripts/run_experiments.py
python scripts/make_figures.py
```

`generate_data.py` 固定随机种子，可重复生成包含 610 个实体、2318 条三元组、12 种关系和 1000 个问题的 KGQA-MH 基准。`run_experiments.py` 会在 20 余秒内完成主对比、消融、小样本校准、阈值扫描、噪声鲁棒性与跳数分析，结果写入 `results/`。

## 启动演示

```bash
python app.py --port 7860
```

浏览器打开 `http://127.0.0.1:7860`。页面提供 1/2/3 跳示例，可切换完整模型与消融方法，展示答案、置信度、推理路径以及候选路径的检索分、综合分和校准置信度。

## 主要结果

测试集共 500 个问题（见过模板 250 个、未见改写 250 个）：

| 方法 | 见过模板 Hits@1 | 未见改写 Hits@1 | 全部 Hits@1 |
| --- | --- | --- | --- |
| 频次枚举 | 0.960 | 0.508 | 0.734 |
| 语义束搜索 | 0.964 | 0.504 | 0.734 |
| A* | 0.980 | 0.488 | 0.734 |
| MCTS | 0.960 | 0.532 | 0.746 |
| 遗传算法 | 0.980 | 0.472 | 0.726 |
| A*+MCTS | 0.960 | 0.496 | 0.728 |
| **HPSF（本文）** | **1.000** | **0.800** | **0.900** |

消融实验（全部测试集，含拒答）：去掉对比式检索后 Hits@1 降至 0.480；去掉特征校准降至 0.850；去掉语义引导降至 0.816；去掉遗传算法为 0.894。

小样本校准实验中，校准样本数从 10 增加到 80 时，Platt 校准后的 ECE 从 0.141 降至 0.086，排序 Hits@1 稳定在 0.765~0.795。

## 大模型语义后端（可选）

默认使用离线语义先验以保证可复现。若需启用 OpenAI 兼容接口的大模型语义引导：

```bash
set HPSF_LLM_API_KEY=your-key
set HPSF_LLM_BASE_URL=https://api.openai.com/v1
set HPSF_LLM_MODEL=gpt-4o-mini
```

`hpsf/semantics.py` 中的 `LLMSemanticPrior` 会读取上述环境变量，失败时自动回退到离线先验。

## 数据说明

`data/kgqa_mh.json` 由 `hpsf/data_gen.py` 在固定种子下生成，问题按 1/2/3 跳与预定义关系链模板采样。训练支持集 400 题、校准集 100 题（见过与未见模板各半）、测试集各 250 题（见过模板与未见改写分开统计）。

## 许可

MIT License。详见 `LICENSE`。
