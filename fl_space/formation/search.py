"""可穷举时搜索全部部署。规模过大时以确定性的生成树、环与换边搜索近似前沿。"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import combinations
import math
from typing import TYPE_CHECKING, Any

from .analysis import _components, _cut_elements
from .network import Edge

if TYPE_CHECKING:
    from .optimizer import TopologySettings

Topology = tuple[Edge, ...]
Metrics = dict[str, float]
Front = dict[Topology, Metrics]

# 预算由物理事件数决定，不依赖墙钟时间和机器负载。
MAX_SUBSETS = 20_000
EXACT_EVENT_BUDGET = 100_000
HEURISTIC_EVENT_BUDGET = 15_000
MAX_ALTERNATIVES = 8


def _vector(metrics: Metrics) -> tuple[float, ...]:
    return (
        metrics["connected_fraction"],
        metrics["redundant_fraction"],
        metrics["throughput_gbps"],
        -metrics["terminal_fraction"],
    )


def _rank(links: Topology, metrics: Metrics, objective: str) -> tuple:
    """最小化排序键。先保证全网连通时间，使用字典序避免不同量纲直接相加。"""
    connectivity, redundancy, flow, economy = _vector(metrics)
    if objective == "throughput":
        priorities = (flow, redundancy, economy)
    elif objective == "economy":
        priorities = (economy, redundancy, flow)
    else:
        priorities = (redundancy, flow, economy)
    return (
        -connectivity,
        *(-v for v in priorities),
        -metrics["worst_failure_fraction"],
        metrics["bridge_seconds"],
        len(links),
        links,
    )


def _record(front: Front, links: Topology, metrics: Metrics, original: Topology) -> None:
    """严格支配的方案不入前沿。四个指标相同时只保留稳定的代表。"""
    point = _vector(metrics)
    dominated = []
    for other, values in front.items():
        previous = _vector(values)
        if previous == point:
            # 性能、故障风险及边数相同时，优先保留原部署，减少不必要的改线。
            def tie_key(edges: Topology, scores: Metrics) -> tuple:
                return (
                    *_rank(edges, scores, "resilience")[:-1],
                    len(set(edges) ^ set(original)),
                    edges,
                )

            if tie_key(other, values) <= tie_key(links, metrics):
                return
            dominated.append(other)
        elif all(a >= b for a, b in zip(previous, point)):
            return
        elif all(a >= b for a, b in zip(point, previous)):
            dominated.append(other)
    for other in dominated:
        del front[other]
    front[links] = metrics


def choose_front(front: Front, objective: str) -> list[Topology]:
    """优先保留三种偏好各自的首选方案，再按当前偏好补齐展示名额。"""
    selected = []
    if not front:
        return selected
    for mode in (objective, "resilience", "throughput", "economy"):
        best = min(front, key=lambda item, mode=mode: _rank(item, front[item], mode))
        if best not in selected:
            selected.append(best)
    for links in sorted(front, key=lambda item: _rank(item, front[item], objective)):
        if links not in selected:
            selected.append(links)
        if len(selected) >= MAX_ALTERNATIVES:
            break
    return selected


def _seeds(
    nodes: tuple[int, ...], original: Topology, order: Topology, limit: int
) -> Iterator[Topology]:
    """从已有部署及不同顺序的生成树起步，先尝试闭合叶节点之间的边。"""
    pool = set(order)
    current = tuple(e for e in original if e in pool)
    if len(nodes) - 1 <= len(current) <= limit:
        yield current
    preferred = set(current)
    for edges in (order, sorted(order), sorted(order, key=lambda e: e not in preferred)):
        labels = {i: i for i in nodes}
        degree = dict.fromkeys(nodes, 0)
        tree: set[Edge] = set()
        # 第一遍优先构成路径，第二遍放宽度数以补全生成树。
        for max_degree in (2, len(nodes)):
            for a, b in edges:
                if labels[a] == labels[b] or max(degree[a], degree[b]) >= max_degree:
                    continue
                old, new = labels[b], labels[a]
                labels = {i: new if label == old else label for i, label in labels.items()}
                tree.add((a, b))
                degree[a] += 1
                degree[b] += 1
        yield tuple(sorted(tree))
        extra = sorted(
            (edge for edge in edges if edge not in tree),
            key=lambda e: (max(degree[e[0]], degree[e[1]]), degree[e[0]] + degree[e[1]]),
        )
        for edge in extra[: limit - len(tree)]:
            tree.add(edge)
            yield tuple(sorted(tree))


def _neighbors(links: Topology, order: Topology, limit: int, minimum: int) -> Iterator[Topology]:
    selected = set(links)
    if len(links) > minimum:
        for edge in links:
            yield tuple(sorted(selected - {edge}))
    for edge in order:
        if edge in selected:
            continue
        if len(links) < limit:
            yield tuple(sorted(selected | {edge}))
        for old in links:
            yield tuple(sorted((selected - {old}) | {edge}))


def search_deployments(
    *,
    nodes: tuple[int, ...],
    original: Topology,
    weights: dict[Edge, float],
    events: dict[Edge, list[tuple[float, float | None]]],
    settings: TopologySettings,
    terminals_per_satellite: int,
    score: Callable[[Topology], Metrics],
    ceiling: float,
    on_feasible: Callable[[Topology, Metrics], None] | None = None,
) -> tuple[Front, dict[str, Any]]:
    """至少存在正时长的全网连通。图不连通或低于冗余约束的方案不参与排名。"""
    edges = tuple(sorted(weights))
    minimum = len(nodes) - 1
    limit = min(settings.max_links, len(edges))
    total = sum(math.comb(len(edges), k) for k in range(minimum, limit + 1))
    event_cost = 1 + sum(sorted((len(events[e]) for e in edges), reverse=True)[:limit])
    exact = total <= MAX_SUBSETS and total * event_cost <= EXACT_EVENT_BUDGET
    budget = total if exact else max(8, min(512, HEURISTIC_EVENT_BUDGET // event_cost))
    search = {
        "candidate_count": len(edges),
        "total_subsets": str(total),
        "exact": exact,
        "evaluated": 0,
        "feasible": 0,
        "pareto_count": 0,
        "evaluation_budget": budget,
        "reason": "",
        "method": "enumeration" if exact else "tree_and_edge_exchange",
        "cold_start_ceiling": ceiling,
    }
    union = {i: set() for i in nodes}
    for a, b in edges:
        union[a].add(b)
        union[b].add(a)
    if settings.max_links < minimum:
        search["reason"] = f"{len(nodes)} 颗卫星全网连通至少需要 {minimum} 条边。"
    elif len(nodes) * terminals_per_satellite < 2 * minimum:
        search["reason"] = (
            f"{len(nodes)} 星全网连通至少需同时占用 {2 * minimum} 个终端，"
            f"当前只有 {len(nodes) * terminals_per_satellite} 个。"
        )
    elif len(_components(union)) != 1:
        search["reason"] = "整圈内所有可通信星对合并后仍不连通，请检查轨道、链路预算与候选范围。"
    elif settings.min_redundancy > ceiling:
        search["reason"] = "最低容错时间占比超过冷启动建链允许的整圈上限。"
    elif settings.min_redundancy > 0 and (limit < len(nodes) or _cut_elements(union)[0]):
        search["reason"] = "候选图存在必经桥边或部署边数不足，无法实现单链路容错。"
    if search["reason"]:
        search.update(exact=True, method="infeasibility_bound", evaluation_budget=0)
        return {}, search

    front: Front = {}
    visited: Front = {}

    def consider(links: Topology) -> None:
        if not exact and links in visited:
            return
        metrics = score(links)
        search["evaluated"] += 1
        if not exact:
            visited[links] = metrics
        if (
            metrics["connected_fraction"] > 0
            and metrics["redundant_fraction"] >= settings.min_redundancy
        ):
            search["feasible"] += 1
            if on_feasible:
                on_feasible(links, metrics)
            _record(front, links, metrics, original)

    if exact:
        for size in range(minimum, limit + 1):
            for subset in combinations(edges, size):
                consider(subset)
    else:
        order = tuple(sorted(edges, key=lambda e: (-weights[e], e)))
        for seed in _seeds(nodes, original, order, limit):
            consider(seed)
            if len(visited) >= budget:
                break
        expanded = set()
        while len(visited) < budget:
            pending = visited.keys() - expanded
            if not pending:
                break
            best = min(pending, key=lambda item: _rank(item, visited[item], settings.objective))
            expanded.add(best)
            for neighbor in _neighbors(best, order, limit, minimum):
                consider(neighbor)
                if len(visited) >= budget:
                    break
        search["exact"] = len(visited) == total
    search["pareto_count"] = len(front)
    if not front:
        search["reason"] = (
            "已穷举，在当前约束下没有满足连通和容错要求的方案。"
            if search["exact"]
            else "本次启发式搜索没有找到满足约束的方案，尚不能判定无解。"
        )
    return front, search
