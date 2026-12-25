# -*- coding: utf-8 -*-
"""KGQA-MH 基准数据构造。

在固定随机种子下生成一个带类型约束的知识图谱，并按预定义的多跳关系链模板
生成问题。问题给出主题实体、问题和跳数，目标是找出从主题实体出发、长度等于
跳数且与问题语义最匹配的推理路径。
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

from .kg import KG, RELATIONS, rel_domain_range

# 每条链：关系序列（含逆关系）、见过的模板、未见过的改写模板
CHAIN_SPECS: List[dict] = [
    # ---- 1 跳 ----
    {"rels": ["导演"], "seen": "{t}执导了哪些作品？", "unseen": "{t}拍过哪些影视作品？"},
    {"rels": ["主演"], "seen": "{t}主演了哪些作品？", "unseen": "{t}参演过哪些影视作品？"},
    {"rels": ["编剧"], "seen": "{t}编剧了哪些作品？", "unseen": "{t}写过哪些影视剧本？"},
    {"rels": ["出生地"], "seen": "{t}的出生地是哪里？", "unseen": "{t}是哪里人？"},
    {"rels": ["创办"], "seen": "{t}创办了哪些机构？", "unseen": "{t}成立了哪些公司？"},
    {"rels": ["获奖"], "seen": "{t}获得了哪些奖项？", "unseen": "{t}拿过哪些奖？"},
    {"rels": ["类型"], "seen": "{t}属于什么类型？", "unseen": "{t}是什么题材？"},
    {"rels": ["出品公司"], "seen": "{t}的出品公司是哪家？", "unseen": "{t}是由哪家公司制作的？"},
    {"rels": ["作品获奖"], "seen": "{t}获得了哪些奖项？", "unseen": "{t}拿过哪些奖？"},
    {"rels": ["总部"], "seen": "{t}的总部位于哪里？", "unseen": "{t}的办公地点设在哪里？"},
    {"rels": ["母公司"], "seen": "{t}的母公司是哪家？", "unseen": "{t}归属于哪家公司？"},
    {"rels": ["位于"], "seen": "{t}位于哪个上级地区？", "unseen": "{t}属于哪个地区？"},
    {"rels": ["^导演"], "seen": "{t}的导演是谁？", "unseen": "{t}的执导者是谁？"},
    {"rels": ["^主演"], "seen": "{t}的主演有哪些？", "unseen": "{t}的出演者有哪些？"},
    {"rels": ["^编剧"], "seen": "{t}的编剧是谁？", "unseen": "{t}的剧作者是谁？"},
    {"rels": ["^获奖"], "seen": "奖项{t}的获奖者是谁？", "unseen": "{t}最终颁给了谁？"},
    {"rels": ["^类型"], "seen": "类型{t}下有哪些作品？", "unseen": "有哪些作品属于{t}这一类型？"},
    {"rels": ["^出品公司"], "seen": "机构{t}出品了哪些作品？", "unseen": "{t}制作了哪些影视作品？"},
    {"rels": ["^作品获奖"], "seen": "奖项{t}颁给了哪些作品？", "unseen": "哪些作品拿过{t}？"},
    {"rels": ["^总部"], "seen": "哪些机构的总部位于{t}？", "unseen": "哪些机构在{t}设立了办公点？"},
    {"rels": ["^母公司"], "seen": "哪些机构的母公司是{t}？", "unseen": "{t}控股了哪些公司？"},
    {"rels": ["^位于"], "seen": "哪些地区属于{t}？", "unseen": "哪些地区归{t}管辖？"},
    {"rels": ["^出生地"], "seen": "哪些人物出生于{t}？", "unseen": "{t}是哪些人的故乡？"},
    {"rels": ["^创办"], "seen": "机构{t}是由谁创办的？", "unseen": "{t}最初是由谁建立的？"},
    # ---- 2 跳 ----
    {"rels": ["导演", "类型"], "seen": "{t}执导的作品属于什么类型？", "unseen": "{t}拍的作品是什么题材？"},
    {"rels": ["导演", "出品公司"], "seen": "{t}执导的作品由哪家公司出品？", "unseen": "{t}拍的作品是哪个公司制作的？"},
    {"rels": ["导演", "作品获奖"], "seen": "{t}执导的作品获得了哪些奖项？", "unseen": "{t}拍的作品拿过哪些奖？"},
    {"rels": ["主演", "类型"], "seen": "{t}主演的作品属于什么类型？", "unseen": "{t}参演的作品是什么题材？"},
    {"rels": ["主演", "^导演"], "seen": "{t}主演的作品的导演是谁？", "unseen": "{t}参演作品的执导者是谁？"},
    {"rels": ["主演", "出品公司"], "seen": "{t}主演的作品的出品公司是哪家？", "unseen": "{t}参演作品的出品方是哪家？"},
    {"rels": ["编剧", "类型"], "seen": "{t}编剧的作品属于什么类型？", "unseen": "{t}写的剧本是什么题材？"},
    {"rels": ["编剧", "^导演"], "seen": "{t}编剧的作品的导演是谁？", "unseen": "{t}写的剧本由谁执导？"},
    {"rels": ["出生地", "位于"], "seen": "{t}的出生地属于哪个上级地区？", "unseen": "{t}的故乡属于哪个地区？"},
    {"rels": ["创办", "总部"], "seen": "{t}创办的机构的总部位于哪里？", "unseen": "{t}成立的机构办公点设在哪里？"},
    {"rels": ["^导演", "出生地"], "seen": "{t}的导演出生于哪里？", "unseen": "{t}的执导者出生于哪里？"},
    {"rels": ["^导演", "获奖"], "seen": "{t}的导演获得了哪些奖项？", "unseen": "{t}的执导者拿过哪些奖？"},
    {"rels": ["^导演", "主演"], "seen": "{t}的导演还主演了哪些作品？", "unseen": "{t}的执导者还参演过哪些影视作品？"},
    {"rels": ["出品公司", "总部"], "seen": "{t}的出品公司的总部位于哪里？", "unseen": "{t}的制作公司的办公点设在哪里？"},
    {"rels": ["出品公司", "母公司"], "seen": "{t}的出品公司的母公司是哪家？", "unseen": "{t}的出品方归属于哪家公司？"},
    {"rels": ["总部", "位于"], "seen": "{t}的总部位于哪个上级地区？", "unseen": "{t}的办公地点属于哪个地区？"},
    {"rels": ["母公司", "总部"], "seen": "{t}的母公司的总部位于哪里？", "unseen": "{t}的母公司的办公点设在哪里？"},
    {"rels": ["位于", "位于"], "seen": "{t}的上级地区还属于哪个上级地区？", "unseen": "{t}的上级地区的上级地区是哪里？"},
    # ---- 3 跳 ----
    {"rels": ["导演", "出品公司", "总部"], "seen": "{t}执导的作品的出品公司的总部位于哪里？", "unseen": "{t}拍的作品的制作公司的办公点设在哪里？"},
    {"rels": ["主演", "^导演", "出生地"], "seen": "{t}主演的作品的导演出生于哪里？", "unseen": "{t}参演作品的执导者出生于哪里？"},
    {"rels": ["创办", "总部", "位于"], "seen": "{t}创办的机构的总部位于哪个上级地区？", "unseen": "{t}成立的机构的办公点属于哪个地区？"},
    {"rels": ["^导演", "主演", "类型"], "seen": "{t}的导演主演的作品属于什么类型？", "unseen": "{t}的执导者参演的作品是什么题材？"},
    {"rels": ["出品公司", "母公司", "总部"], "seen": "{t}的出品公司的母公司的总部位于哪里？", "unseen": "{t}的出品方的母公司的办公点设在哪里？"},
    {"rels": ["出生地", "位于", "位于"], "seen": "{t}的出生地所在的上级地区属于哪个更大的地区？", "unseen": "{t}的故乡的上级地区还属于哪个地区？"},
    {"rels": ["^导演", "创办", "总部"], "seen": "{t}的导演创办的机构的总部位于哪里？", "unseen": "{t}的执导者成立的机构的办公点设在哪里？"},
    {"rels": ["^主演", "出生地", "位于"], "seen": "{t}的主演的出生地属于哪个上级地区？", "unseen": "{t}的出演者的故乡属于哪个地区？"},
]

SPLIT_ALLOC = {"support": 8, "calib": 2, "test_seen": 5, "test_unseen": 5}


def _follow(kg: KG, topic: str, rels: List[str]) -> List[str]:
    frontier = {topic}
    for rel in rels:
        nxt = set()
        for e in frontier:
            for r, n in kg.neighbors(e):
                if r == rel:
                    nxt.add(n)
        frontier = nxt
        if not frontier:
            break
    return sorted(frontier)


def build_kg(seed: int = 2026) -> KG:
    rng = random.Random(seed)
    kg = KG()

    genres = [kg.add_entity("G%03d" % i, "Genre") for i in range(1, 21)]
    countries = [kg.add_entity("L%03d" % i, "Place") for i in range(1, 6)]
    provinces = [kg.add_entity("L%03d" % i, "Place") for i in range(6, 21)]
    cities = [kg.add_entity("L%03d" % i, "Place") for i in range(21, 61)]
    awards = [kg.add_entity("A%03d" % i, "Award") for i in range(1, 51)]
    orgs = [kg.add_entity("O%03d" % i, "Org") for i in range(1, 61)]
    persons = [kg.add_entity("P%03d" % i, "Person") for i in range(1, 181)]
    works = [kg.add_entity("W%03d" % i, "Work") for i in range(1, 241)]

    seen = set()

    def add(h, r, t):
        key = (h, r, t)
        if key not in seen:
            seen.add(key)
            kg.add_triple(h, r, t)

    # 地区层级：城市 -> 省 -> 国家
    for p in provinces:
        add(p, "位于", rng.choice(countries))
    for c in cities:
        add(c, "位于", rng.choice(provinces))

    # 机构：总部所在地与母公司（按编号顺序保证无环）
    for i, o in enumerate(orgs):
        add(o, "总部", rng.choice(cities))
        if i > 0 and rng.random() < 0.4:
            add(o, "母公司", orgs[rng.randrange(i)])

    # 人物：出生地、创办机构、获奖
    for p in persons:
        add(p, "出生地", rng.choice(cities))
        if rng.random() < 0.3:
            add(p, "创办", rng.choice(orgs))
        for _ in range(rng.choices([0, 1, 2], weights=[0.35, 0.45, 0.2])[0]):
            add(p, "获奖", rng.choice(awards))

    # 作品：导演、主演、编剧、类型、出品公司、获奖
    for w in works:
        add(rng.choice(persons), "导演", w)
        add(rng.choice(persons), "编剧", w)
        k = rng.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0]
        for p in rng.sample(persons, k):
            add(p, "主演", w)
        add(w, "类型", rng.choice(genres))
        add(w, "出品公司", rng.choice(orgs))
        if rng.random() < 0.3:
            add(w, "作品获奖", rng.choice(awards))

    # 干扰边：增加同类型关系之间的歧义
    for _ in range(40):
        add(rng.choice(persons), "导演", rng.choice(works))
    for _ in range(150):
        add(rng.choice(persons), "主演", rng.choice(works))
    for _ in range(30):
        add(rng.choice(works), "类型", rng.choice(genres))
    for _ in range(30):
        add(rng.choice(works), "出品公司", rng.choice(orgs))
    for _ in range(80):
        add(rng.choice(persons), "获奖", rng.choice(awards))
    for _ in range(40):
        add(rng.choice(works), "作品获奖", rng.choice(awards))
    for _ in range(10):
        i = rng.randrange(1, len(orgs))
        add(orgs[i], "母公司", orgs[rng.randrange(i)])
    for _ in range(10):
        add(rng.choice(cities), "位于", rng.choice(countries))
    for _ in range(20):
        add(rng.choice(persons), "创办", rng.choice(orgs))
    return kg


def _generate_split(kg: KG, seed: int, alloc: Dict[str, int]):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for e, t in kg.entity_type.items():
        by_type[t].append(e)

    records: Dict[str, List[dict]] = {k: [] for k in alloc}
    for si, spec in enumerate(CHAIN_SPECS):
        rels = spec["rels"]
        topic_type = rel_domain_range(rels[0])[0]
        candidates = by_type[topic_type]
        for split, n in alloc.items():
            used = set()
            got = 0
            attempts = 0
            while got < n and attempts < n * 60:
                attempts += 1
                topic = rng.choice(candidates)
                if topic in used:
                    continue
                answers = _follow(kg, topic, rels)
                if not answers:
                    continue
                # 校准集混合见过的模板与改写模板，测试集分开统计
                if split == "test_unseen":
                    template = spec["unseen"]
                    kind = "unseen"
                elif split == "calib" and got % 2 == 1:
                    template = spec["unseen"]
                    kind = "unseen"
                else:
                    template = spec["seen"]
                    kind = "seen"
                used.add(topic)
                qid = "%s_%02d_%02d" % (split, si, got)
                records[split].append({
                    "id": qid,
                    "question": template.format(t=topic),
                    "topic": topic,
                    "topic_type": topic_type,
                    "hop": len(rels),
                    "gold_chain": list(rels),
                    "answers": answers,
                    "split": split,
                    "template_kind": kind,
                })
                got += 1
    return records


def build_dataset(seed: int = 2026) -> dict:
    kg = build_kg(seed)
    splits = _generate_split(kg, seed + 1, SPLIT_ALLOC)

    stats = {
        "n_entities": len(kg.entity_type),
        "n_triples": len(kg.triples),
        "n_entities_by_type": {t: kg.entities_of_type(t).__len__() for t in sorted(set(kg.entity_type.values()))},
        "n_relations": len(RELATIONS),
        "n_questions": {k: len(v) for k, v in splits.items()},
        "n_by_hop": {},
    }
    for split, qs in splits.items():
        hop_dist = defaultdict(int)
        for q in qs:
            hop_dist[q["hop"]] += 1
        stats["n_by_hop"][split] = dict(sorted(hop_dist.items()))

    return {
        "kg": kg.to_dict(),
        "support": splits["support"],
        "calib": splits["calib"],
        "test_seen": splits["test_seen"],
        "test_unseen": splits["test_unseen"],
        "meta": {"seed": seed, "stats": stats},
    }
