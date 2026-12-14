"""单时刻有效星间图的连通性、桥边和单源宿最大流。

输入容量为已完成捕获的无向边的单向净速率（Gb/s）。允许理想分流和转发，
计算的是当前拓扑下的容量上限，未计入传播、排队、协议开销或跨时刻缓存。
"""

from __future__ import annotations

from collections import deque
import math

from .analysis import _cut_elements, _hop_distances
from .network import Edge

Residual = dict[int, dict[int, float]]


def _residual_graph(
    nodes: tuple[int, ...], capacity: dict[Edge, float], source: int, target: int
) -> Residual:
    """无向边初始双向剩余容量均为给定值，保留未连边的卫星。"""
    residual: Residual = {node: {} for node in nodes}
    if (
        len(residual) != len(nodes)
        or source == target
        or source not in residual
        or target not in residual
    ):
        raise ValueError("节点不能重复，源和宿必须指向图中不同的节点")
    # 固定遍历次序，使等价最大流之间的选择可复现。
    for first, second in sorted(capacity):
        if first >= second or first not in residual or second not in residual:
            raise ValueError("无向边需按从小到大的顺序连接两个已有节点")
        rate = capacity[first, second]
        if type(rate) not in (int, float) or rate <= 0 or not math.isfinite(rate):
            raise ValueError("有效边的容量需为有限正数（Gb/s）")
        residual[first][second] = residual[second][first] = rate
    return residual


def _augment(residual: Residual, source: int, target: int, limit: float = math.inf) -> float:
    """Edmonds–Karp 增广，重路由时只需检查到给定流量上限。"""
    increments = []
    while True:
        parent = {source: source}
        queue = deque([source])
        while queue and target not in parent:
            node = queue.popleft()
            for neighbor, remaining in residual[node].items():
                if remaining > 0 and neighbor not in parent:
                    parent[neighbor] = node
                    if neighbor == target:
                        break
                    queue.append(neighbor)
        if target not in parent:
            return math.fsum(increments)

        node = target
        delta = math.inf
        while node != source:
            previous = parent[node]
            delta = min(delta, residual[previous][node])
            node = previous
        if limit != math.inf and delta >= limit - math.fsum(increments):
            return limit
        increments.append(delta)
        node = target
        while node != source:
            previous = parent[node]
            # 若边的净流量为 f，两向剩余容量为 c-f、c+f，允许后续增广撤销旧流。
            residual[previous][node] -= delta
            residual[node][previous] += delta
            node = previous


def max_flow_gbps(
    nodes: tuple[int, ...], capacity: dict[Edge, float], source: int, target: int
) -> float:
    """返回源宿之间的瞬时最大流（Gb/s），两端不可达时返回零。"""
    return _augment(_residual_graph(nodes, capacity, source, target), source, target)


def flow_with_usage(
    nodes: tuple[int, ...], capacity: dict[Edge, float], source: int, target: int
) -> tuple[float, frozenset[Edge]]:
    """返回最大流及本次流量分配使用的无向边，端点按升序排列。

    在其余容量不变时，单独删除未使用的边仍可承载本次最大流。
    已使用的边也可能有替代路径，删除后的最大流需重新计算。
    """
    residual = _residual_graph(nodes, capacity, source, target)
    value = _augment(residual, source, target)
    used = frozenset(
        (first, second)
        for (first, second), rate in capacity.items()
        if residual[first][second] != rate or residual[second][first] != rate
    )
    return value, used


def graph_state(
    nodes: tuple[int, ...], capacity: dict[Edge, float], source: int, target: int
) -> tuple[bool, tuple[Edge, ...], float]:
    """分别返回全图是否连通、各分量内的全部桥边及指定源宿最大流（Gb/s）。"""
    residual = _residual_graph(nodes, capacity, source, target)
    connected, bridges, flow, _ = _analyze(residual, source, target)
    return connected, bridges, flow


def _analyze(
    residual: Residual, source: int, target: int
) -> tuple[bool, tuple[Edge, ...], float, tuple[int, ...]]:
    """计算拓扑指标和原图最大流，保留残量图用于逐边分析。"""
    adjacency = {node: set(neighbors) for node, neighbors in residual.items()}
    reachable = _hop_distances(adjacency, source)
    bridges, cuts = _cut_elements(adjacency)
    flow = _augment(residual, source, target) if target in reachable else 0.0
    edges = tuple((first, second) for first, second in bridges)
    return len(reachable) == len(residual), edges, flow, tuple(cuts)


def _reroute(residual: Residual, start: int, end: int, amount: float) -> float:
    """移除原边后在原最大流的残量图上求 start 到 end 的替代流。"""
    outgoing = residual[start]
    incoming = residual[end]
    # 端点处的割限制替代流。密图中各个两跳路径边不相交，常可直接达到上限。
    limit = min(
        amount,
        math.fsum(rate for node, rate in outgoing.items() if node != end),
        math.fsum(residual[node][end] for node in incoming if node != start),
    )
    if not limit:
        return 0.0
    routed = 0.0
    for node, available in outgoing.items():
        if available and node in incoming:
            routed += min(available, residual[node][end])
            if routed >= limit:
                return limit

    # 两跳不足时在独立副本上增广，先前的故障不改变下一次试验的初态。
    scratch = {node: neighbors.copy() for node, neighbors in residual.items()}
    del scratch[start][end], scratch[end][start]
    return _augment(scratch, start, end, limit)


def graph_with_failures(
    nodes: tuple[int, ...], capacity: dict[Edge, float], source: int, target: int
) -> tuple[bool, tuple[Edge, ...], float, tuple[int, ...], dict[Edge, float]]:
    """返回全网连通、桥、最大流、割点及单边失效导致的最大流损失（Gb/s）。

    每次仅删除一条边，允许即时改路，其他边的容量保持不变。零损失边省略。
    对原流量为 f 的有向边 u→v，删除后每个 u-v 残量割的容量等于该割
    剩余物理容量减去原净流出量再加 f。小于 f 的割必将源置于 u 侧、宿置于
    v 侧，因此最大流损失恰为 f 减去最多可重路由的流量。
    """
    residual = _residual_graph(nodes, capacity, source, target)
    connected, bridges, value, cuts = _analyze(residual, source, target)
    losses: dict[Edge, float] = {}
    if not value:
        return connected, bridges, value, cuts, losses
    source_full = not any(residual[source].values())
    target_full = not any(residual[node][target] for node in residual[target])
    for edge, rate in capacity.items():
        first, second = edge
        if residual[first][second] < rate:
            start, end = first, second
        elif residual[second][first] < rate:
            start, end = second, first
        else:
            continue
        amount = rate - residual[start][end]
        if (start == source and source_full) or (end == target and target_full):
            # 源的总出流或宿的总入流已饱和，失去该边没有替代容量。
            loss = amount
        else:
            loss = amount - _reroute(residual, start, end, amount)
        if loss > math.ulp(max(value, rate)) * 4:
            losses[edge] = min(value, loss)
    return connected, bridges, value, cuts, losses
