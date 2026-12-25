# -*- coding: utf-8 -*-
"""知识图谱的数据结构与关系定义。"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

TYPES = ["Person", "Work", "Org", "Place", "Award", "Genre"]

# 关系名 -> (头实体类型, 尾实体类型)
RELATIONS: Dict[str, Tuple[str, str]] = {
    "导演": ("Person", "Work"),
    "主演": ("Person", "Work"),
    "编剧": ("Person", "Work"),
    "出生地": ("Person", "Place"),
    "创办": ("Person", "Org"),
    "获奖": ("Person", "Award"),
    "类型": ("Work", "Genre"),
    "出品公司": ("Work", "Org"),
    "作品获奖": ("Work", "Award"),
    "总部": ("Org", "Place"),
    "母公司": ("Org", "Org"),
    "位于": ("Place", "Place"),
}

ALL_RELATIONS: List[str] = list(RELATIONS.keys()) + ["^" + r for r in RELATIONS.keys()]


def is_inverse(rel: str) -> bool:
    return rel.startswith("^")


def base_relation(rel: str) -> str:
    return rel[1:] if rel.startswith("^") else rel


def rel_domain_range(rel: str) -> Tuple[str, str]:
    """返回关系（含逆关系）的头尾实体类型。"""
    base = base_relation(rel)
    d, r = RELATIONS[base]
    return (r, d) if is_inverse(rel) else (d, r)


class KG:
    """带类型信息的小规模知识图谱，邻接表同时保存正反两个方向。"""

    def __init__(self) -> None:
        self.entity_type: Dict[str, str] = {}
        self.adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.triples: List[Tuple[str, str, str]] = []

    def add_entity(self, name: str, typ: str) -> str:
        if name in self.entity_type:
            raise ValueError("duplicate entity: %s" % name)
        if typ not in TYPES:
            raise ValueError("unknown type: %s" % typ)
        self.entity_type[name] = typ
        return name

    def add_triple(self, h: str, rel: str, t: str) -> None:
        assert not rel.startswith("^")
        d, r = RELATIONS[rel]
        assert self.entity_type[h] == d, (h, rel, self.entity_type[h], d)
        assert self.entity_type[t] == r, (t, rel, self.entity_type[t], r)
        self.triples.append((h, rel, t))
        self.adj[h].append((rel, t))
        self.adj[t].append(("^" + rel, h))

    def neighbors(self, e: str) -> List[Tuple[str, str]]:
        return self.adj.get(e, [])

    def entities_of_type(self, typ: str) -> List[str]:
        return [e for e, t in self.entity_type.items() if t == typ]

    def to_dict(self) -> dict:
        return {
            "entities": [{"name": e, "type": t} for e, t in self.entity_type.items()],
            "triples": [list(x) for x in self.triples],
        }

    @classmethod
    def from_dict(cls, obj: dict) -> "KG":
        kg = cls()
        for x in obj["entities"]:
            kg.add_entity(x["name"], x["type"])
        for h, r, t in obj["triples"]:
            kg.add_triple(h, r, t)
        return kg
