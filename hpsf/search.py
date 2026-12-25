# -*- coding: utf-8 -*-
"""路径搜索组件：语义束搜索、A* 启发式搜索、MCTS 与遗传算法。"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .kg import KG

TRANS_WEIGHT = 0.15


@dataclass
class Candidate:
    entities: Tuple[str, ...]
    relations: Tuple[str, ...]
    rel_score: float
    trans_score: float
    freq_score: float
    retr_score: float = 0.0
    raw_score: float = 0.0
    source: str = ""
    visits: float = 0.0


def evaluate_path(kg: KG, prior, rels: Sequence[str], ents: Sequence[str], rel_scores: Dict[str, float]):
    h = len(rels)
    rel_score = sum(rel_scores.get(r, 0.0) for r in rels) / max(h, 1)
    if h > 1:
        trans_score = sum(prior.transition_prob(rels[i - 1], rels[i]) for i in range(1, h)) / (h - 1)
    else:
        trans_score = 1.0
    freq_score = prior.prior_score(list(rels))
    return rel_score, trans_score, freq_score


def make_candidate(kg, prior, rels, ents, rel_scores, source="", visits=0.0) -> Candidate:
    rel_score, trans_score, freq_score = evaluate_path(kg, prior, rels, ents, rel_scores)
    raw = rel_score + TRANS_WEIGHT * trans_score
    return Candidate(
        entities=tuple(ents),
        relations=tuple(rels),
        rel_score=rel_score,
        trans_score=trans_score,
        freq_score=freq_score,
        raw_score=raw,
        source=source,
        visits=visits,
    )


def _step_score(r, prev_r, rel_scores, prior) -> float:
    return rel_scores.get(r, 0.0) + TRANS_WEIGHT * prior.transition_prob(prev_r, r)


def greedy_beam(kg: KG, prior, topic: str, hop: int, rel_scores: Dict[str, float],
                beam: int = 4) -> List[Candidate]:
    """每一跳只保留语义得分最高的若干条路径。"""
    states = [((topic,), ())]
    for _ in range(hop):
        nxt = []
        for ents, rels in states:
            e = ents[-1]
            prev_r = rels[-1] if rels else None
            for r, n in kg.neighbors(e):
                s = _step_score(r, prev_r, rel_scores, prior)
                nxt.append((ents + (n,), rels + (r,), s))
        if not nxt:
            states = []
            break
        nxt.sort(key=lambda x: x[2], reverse=True)
        states = [(ents, rels) for ents, rels, _ in nxt[:beam]]
    cands = []
    for ents, rels in states:
        if len(rels) == hop:
            cands.append(make_candidate(kg, prior, rels, ents, rel_scores, "greedy"))
    cands.sort(key=lambda c: c.raw_score, reverse=True)
    return cands


def astar(kg: KG, prior, topic: str, hop: int, rel_scores: Dict[str, float],
          budget: int = 220, branch: int = 6, max_candidates: int = 25) -> List[Candidate]:
    """A* 风格的启发式最优搜索，返回得分最高的若干条完整路径。"""
    max_rel = max(rel_scores.values()) if rel_scores else 1.0
    max_step = max_rel + TRANS_WEIGHT

    counter = 0
    heap = []
    root = ((topic,), (), 0.0, 0)
    counter += 1
    heapq.heappush(heap, (-(hop * max_step), counter, root))
    expansions = 0
    goals: List[Candidate] = []
    seen_goal = set()

    while heap and expansions < budget:
        neg_bound, _, (ents, rels, score_so_far, depth) = heapq.heappop(heap)
        expansions += 1
        if depth == hop:
            key = (rels, ents[-1])
            if key not in seen_goal:
                seen_goal.add(key)
                cand = make_candidate(kg, prior, rels, ents, rel_scores, "astar")
                goals.append(cand)
            continue

        e = ents[-1]
        prev_r = rels[-1] if rels else None
        scored = []
        for r, n in kg.neighbors(e):
            s = _step_score(r, prev_r, rel_scores, prior)
            scored.append((s, r, n))
        if not scored:
            continue
        scored.sort(key=lambda x: x[0], reverse=True)
        for s, r, n in scored[:branch]:
            nents = ents + (n,)
            nrels = rels + (r,)
            nd = depth + 1
            nscore = score_so_far + s
            bound = nscore + (hop - nd) * max_step
            counter += 1
            heapq.heappush(heap, (-bound, counter, (nents, nrels, nscore, nd)))

    goals.sort(key=lambda c: c.raw_score, reverse=True)
    return goals[:max_candidates]


class _MCTSNode:
    __slots__ = ("entity", "ents", "rels", "depth", "score", "parent", "children",
                 "untried", "visits", "value", "hop", "prev_r")

    def __init__(self, entity, ents, rels, depth, score, parent, hop, prev_r):
        self.entity = entity
        self.ents = ents
        self.rels = rels
        self.depth = depth
        self.score = score
        self.parent = parent
        self.children: List["_MCTSNode"] = []
        self.untried: List[Tuple[float, str, str]] = []
        self.visits = 0
        self.value = 0.0
        self.hop = hop
        self.prev_r = prev_r


def _build_untried(kg, prior, node, rel_scores, branch):
    if node.depth >= node.hop:
        return []
    scored = []
    for r, n in kg.neighbors(node.entity):
        s = _step_score(r, node.prev_r, rel_scores, prior)
        scored.append((s, r, n))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:branch]


def mcts(kg: KG, prior, topic: str, hop: int, rel_scores: Dict[str, float],
         iterations: int = 120, branch: int = 8, max_candidates: int = 25,
         c_uct: float = 1.3, seed: int = 0) -> List[Candidate]:
    rng = random.Random(seed)
    root = _MCTSNode(topic, (topic,), (), 0, 0.0, None, hop, None)
    root.untried = _build_untried(kg, prior, root, rel_scores, branch)
    rollout_stats: Dict[Tuple[Tuple[str, ...], str], List[float]] = {}

    def uct(child, parent):
        if child.visits == 0:
            return float("inf")
        return child.value / child.visits + c_uct * math.sqrt(math.log(parent.visits + 1) / child.visits)

    for _ in range(iterations):
        node = root
        # 选择
        while node.depth < hop and not node.untried and node.children:
            node = max(node.children, key=lambda ch: uct(ch, node))
        # 扩展
        if node.depth < hop and node.untried:
            s, r, n = node.untried.pop(0)
            child = _MCTSNode(
                n, node.ents + (n,), node.rels + (r,), node.depth + 1,
                node.score + s, node, hop, r,
            )
            child.untried = _build_untried(kg, prior, child, rel_scores, branch)
            node.children.append(child)
            node = child
        # 模拟
        cur = node
        while cur.depth < hop:
            edges = kg.neighbors(cur.entity)
            if not edges:
                break
            scored = [(_step_score(r, cur.prev_r, rel_scores, prior), r, n) for r, n in edges]
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[:branch]
            if not top:
                break
            mx = top[0][0]
            weights = [math.exp((s - mx) / 0.15) for s, _, _ in top]
            tot = sum(weights)
            x = rng.random() * tot
            acc = 0.0
            pick = top[0]
            for w, item in zip(weights, top):
                acc += w
                if x <= acc:
                    pick = item
                    break
            s, r, n = pick
            cur = _MCTSNode(
                n, cur.ents + (n,), cur.rels + (r,), cur.depth + 1,
                cur.score + s, None, hop, r,
            )
        # 回传
        reward = min(1.0, cur.score / max(hop, 1))
        key = (cur.rels, cur.ents[-1]) if cur.depth == hop else None
        if key is not None:
            st = rollout_stats.setdefault(key, [0.0, 0.0])  # count, sum_score
            st[0] += 1.0
            st[1] += reward
        back = node
        while back is not None:
            back.visits += 1
            back.value += reward
            back = back.parent

    # 收集叶节点
    cands: List[Candidate] = []
    seen = set()
    stack = [root]
    while stack:
        nd = stack.pop()
        if nd.depth == hop:
            key = (nd.rels, nd.ents[-1])
            if key not in seen:
                seen.add(key)
                cand = make_candidate(kg, prior, nd.rels, nd.ents, rel_scores, "mcts", nd.visits)
                # 用 reward 均值作为排序修正
                st = rollout_stats.get(key)
                if st is not None:
                    cand.raw_score = min(1.0, cand.raw_score) * 0.5 + 0.5 * (st[1] / max(st[0], 1.0))
                cands.append(cand)
        else:
            stack.extend(nd.children)

    cands.sort(key=lambda c: c.raw_score, reverse=True)
    return cands[:max_candidates]


def _decode_genes(kg: KG, rng: random.Random, topic: str, genes: Sequence[str]):
    ents = [topic]
    rels = []
    g = list(genes)
    for i, gene in enumerate(g):
        e = ents[-1]
        edges = kg.neighbors(e)
        if not edges:
            return None
        same = [x for x in edges if x[0] == gene]
        if same:
            r, n = same[rng.randrange(len(same))]
        else:
            r, n = edges[rng.randrange(len(edges))]
            g[i] = r
        rels.append(r)
        ents.append(n)
    return tuple(rels), tuple(ents), tuple(g)


def genetic_search(kg: KG, prior, topic: str, hop: int, rel_scores: Dict[str, float],
                   seeds: Optional[Sequence[Tuple[str, ...]]] = None,
                   pop_size: int = 36, generations: int = 24,
                   max_candidates: int = 25, seed: int = 0) -> List[Candidate]:
    rng = random.Random(seed)
    all_rels = list(rel_scores.keys())

    def fitness(rels):
        rel_score = sum(rel_scores.get(r, 0.0) for r in rels) / max(len(rels), 1)
        if len(rels) > 1:
            trans = sum(prior.transition_prob(rels[i - 1], rels[i]) for i in range(1, len(rels))) / (len(rels) - 1)
        else:
            trans = 1.0
        return rel_score + TRANS_WEIGHT * trans

    # 初始化：种子 + 随机游走 + 随机关系序列
    population: List[Tuple[float, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = []
    seen_keys = set()
    seen_genes = set()

    def add_genes(genes, dedupe=True):
        genes = tuple(genes)
        if dedupe and genes in seen_genes:
            return False
        seen_genes.add(genes)
        dec = _decode_genes(kg, rng, topic, genes)
        if dec is None:
            return False
        rels, ents, g = dec
        key = (rels, ents)
        if dedupe and key in seen_keys:
            return False
        seen_keys.add(key)
        population.append((fitness(rels), rels, ents, g))
        return True

    if seeds:
        for rels in seeds:
            add_genes(rels)

    def random_walk_genes():
        e = topic
        walk = []
        for _ in range(hop):
            edges = kg.neighbors(e)
            if not edges:
                return None
            r, n = edges[rng.randrange(len(edges))]
            walk.append(r)
            e = n
        return walk

    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 30:
        attempts += 1
        walk = random_walk_genes()
        if walk is not None:
            add_genes(walk)

    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 30:
        attempts += 1
        add_genes([rng.choice(all_rels) for _ in range(hop)])

    # 兜底：直接允许重复，避免种群不满导致死循环
    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 10:
        attempts += 1
        walk = random_walk_genes()
        if walk is not None:
            add_genes(walk, dedupe=False)
    while len(population) < pop_size:
        walk = random_walk_genes()
        if walk is None:
            break
        add_genes(walk, dedupe=False)

    for _ in range(generations):
        population.sort(key=lambda x: x[0], reverse=True)
        elite = population[:4]
        new_pop = list(elite)

        def tournament():
            k = rng.sample(population, min(3, len(population)))
            return max(k, key=lambda x: x[0])

        while len(new_pop) < pop_size:
            p1 = tournament()
            p2 = tournament()
            g1, g2 = p1[3], p2[3]
            child = tuple(g1[i] if rng.random() < 0.5 else g2[i] for i in range(hop))
            child = list(child)
            for i in range(hop):
                if rng.random() < 0.25:
                    child[i] = rng.choice(all_rels)
            dec = _decode_genes(kg, rng, topic, child)
            if dec is None:
                continue
            rels, ents, g = dec
            new_pop.append((fitness(rels), rels, ents, g))
        population = new_pop

    population.sort(key=lambda x: x[0], reverse=True)
    cands = []
    seen = set()
    for fit, rels, ents, genes in population:
        key = (rels, ents)
        if key in seen:
            continue
        seen.add(key)
        cands.append(make_candidate(kg, prior, rels, ents, rel_scores, "ga"))
        if len(cands) >= max_candidates:
            break
    return cands


def enumerate_freq(kg: KG, prior, topic: str, hop: int, rel_scores: Dict[str, float],
                   budget: int = 300, beam: int = 60) -> List[Candidate]:
    """不利用问题语义的基线：枚举路径后按关系频次先验排序。"""
    states = [((topic,), ())]
    for _ in range(hop):
        nxt = []
        for ents, rels in states:
            for r, n in kg.neighbors(ents[-1]):
                nxt.append((ents + (n,), rels + (r,)))
                if len(nxt) >= budget:
                    break
            if len(nxt) >= budget:
                break
        if not nxt:
            states = []
            break
        nxt.sort(key=lambda x: prior.prior_score(list(x[1])), reverse=True)
        states = nxt[:beam]
    cands = [make_candidate(kg, prior, rels, ents, rel_scores, "freq")
             for ents, rels in states if len(rels) == hop]
    cands.sort(key=lambda c: c.freq_score, reverse=True)
    return cands


def merge_candidates(cands_lists: Sequence[Sequence[Candidate]], max_candidates: int = 40) -> List[Candidate]:
    best: Dict[Tuple[Tuple[str, ...], str], Candidate] = {}
    for cands in cands_lists:
        for c in cands:
            key = (c.relations, c.entities[-1])
            if key not in best or c.raw_score > best[key].raw_score:
                best[key] = c
    out = list(best.values())
    out.sort(key=lambda c: c.raw_score, reverse=True)
    return out[:max_candidates]
