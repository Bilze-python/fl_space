"""固定轨道、动态可用图上的链路部署与单边故障分析。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import math
from typing import Any

from fl_space.environment import CelestialBody

from .analysis import _satellite_orbits
from .flow import graph_state, graph_with_failures
from .models import FormationPlan, _number
from .network import Edge, LinkSchedule
from .profiles import experiment_record
from .search import Front, Metrics, Topology, choose_front, search_deployments

OPTIMIZATION_VERSION = "topology-1.0"
MAX_DEPLOYED_LINKS = 64
METRIC_PRECISION = 12


@dataclass(frozen=True)
class TopologySettings:
    """单业务流及部署预算。min_redundancy 按整圈持续时间计，范围为 [0,1]。"""

    source: int
    target: int
    max_links: int
    candidate_scope: str = "all"
    min_redundancy: float = 0.0
    objective: str = "resilience"

    def __post_init__(self) -> None:
        if any(type(sat) is not int or sat < 1 for sat in (self.source, self.target)):
            raise ValueError("源星与宿星必须是有效卫星编号")
        if self.source == self.target:
            raise ValueError("源星与宿星不能相同")
        if type(self.max_links) is not int or not 1 <= self.max_links <= MAX_DEPLOYED_LINKS:
            raise ValueError("部署边数上限需为 1 至 64 之间的整数")
        if self.candidate_scope not in ("all", "configured"):
            raise ValueError("候选范围需为 all 或 configured")
        if self.objective not in ("resilience", "throughput", "economy"):
            raise ValueError("未知的优化偏好")
        _number(self.min_redundancy, "最低容错时间占比", 0, 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any, plan: FormationPlan) -> TopologySettings:
        if not isinstance(data, dict) or not data.keys() <= cls.__dataclass_fields__.keys():
            raise ValueError("优化配置需为对象且不能包含未知参数")
        nodes = sorted(s.id for s in plan.satellites)
        pairs = math.comb(len(nodes), 2)
        defaults = {"source": nodes[0], "target": nodes[-1], "max_links": min(len(nodes), pairs)}
        result = cls(**{**defaults, **data})
        if result.source not in nodes or result.target not in nodes:
            raise ValueError("源星与宿星必须属于当前编队")
        if result.max_links > pairs:
            raise ValueError(f"当前编队最多有 {pairs} 条不同的无向链路")
        return result


def _ratio(numerator: float, denominator: float) -> float:
    return round(min(1.0, max(0.0, numerator / denominator)), METRIC_PRECISION)


class _OrbitEvaluator:
    """只预计算与部署无关的物理可行窗口。每个候选均使用同一个终端调度器。"""

    def __init__(self, plan: FormationPlan, settings: TopologySettings):
        self.settings = settings
        self.original = plan.links
        self.nodes = tuple(sorted(sat.id for sat in plan.satellites))
        orbits = _satellite_orbits(plan, CelestialBody.earth())
        self.orbits = orbits
        self.duration = next(iter(orbits.values())).period_min * 60
        pool = (
            tuple(combinations(self.nodes, 2)) if settings.candidate_scope == "all" else plan.links
        )
        self.schedule = LinkSchedule(replace(plan, links=pool), orbits, self.duration)
        self.weights = {}
        for edge, changes in self.schedule.edge_events.items():
            # 孤立链路可提供的比特数（Gbit），只用于启发式排序与剔除全程无速率的边。
            total = 0.0
            for index, (start, rate) in enumerate(changes):
                stop = changes[index + 1][0] if index + 1 < len(changes) else self.duration
                if rate:
                    total += (stop - start) * rate
            if total > 0:
                self.weights[edge] = total

    def search(
        self,
        on_feasible: Callable[[Topology, Metrics], None] | None = None,
    ) -> tuple[Front, dict[str, Any]]:
        """允许联合实验收集所有已评估可行解，避免只重放前沿代表而漏掉低时延路径。"""
        hardware = self.schedule.config
        return search_deployments(
            nodes=self.nodes,
            original=self.original,
            weights=self.weights,
            events=self.schedule.edge_events,
            settings=self.settings,
            terminals_per_satellite=hardware.terminals_per_satellite,
            score=self.evaluate,
            ceiling=_ratio(self.duration - hardware.acquisition_s, self.duration),
            on_feasible=on_feasible,
        )

    def evaluate(self, links: Topology, *, detail: bool = False) -> dict[str, Any]:
        """按事件积分。移除故障边后允许重路由，终端保持原计划，不用冷备链路。"""
        schedule = self.schedule.subset(links)
        source, target = self.settings.source, self.settings.target
        connected_s = protected_s = terminal_s = volume_gbit = 0.0
        bridge_s: Counter[Edge] = Counter()
        disconnect_s: Counter[Edge] = Counter()
        loss_gbit: Counter[Edge] = Counter()
        node_disconnect_s: Counter[int] = Counter()
        node_safe_s = 0.0
        windows: list[dict[str, Any]] = []
        for start, end in schedule.intervals(self.duration):
            elapsed = end - start
            if elapsed <= 0:
                continue
            # 占用包括正在捕获的双端终端，无速率的时间不能记入吞吐。
            terminal_s += 2 * elapsed * len(schedule.ready)
            capacity = {
                e: schedule.rates[e] for e, ready in schedule.ready.items() if ready <= start
            }
            if not capacity and not detail:
                continue
            if detail:
                connected, bridges, flow, cuts, losses = graph_with_failures(
                    self.nodes, capacity, source, target
                )
                state = "disconnected" if not connected else ("bridges" if bridges else "protected")
                if windows and state == windows[-1]["state"]:
                    windows[-1]["end_s"] = end
                else:
                    windows.append({"start_s": start, "end_s": end, "state": state})
                for edge, loss in losses.items():
                    loss_gbit[edge] += loss * elapsed
            else:
                connected, bridges, flow = graph_state(self.nodes, capacity, source, target)
            volume_gbit += flow * elapsed
            if connected:
                connected_s += elapsed
                if not bridges:
                    protected_s += elapsed
                if detail and len(self.nodes) > 2:
                    # 故障前须全网连通。删除割点会分裂剩余网络，原图已断连时不给容错积分。
                    if not cuts:
                        node_safe_s += elapsed
                    for sat in cuts:
                        node_disconnect_s[sat] += elapsed
            for edge in bridges:
                bridge_s[edge] += elapsed
                if connected:
                    disconnect_s[edge] += elapsed

        available = self.duration * len(self.nodes) * schedule.config.terminals_per_satellite
        metrics = {
            "connected_fraction": _ratio(connected_s, self.duration),
            "redundant_fraction": _ratio(protected_s, self.duration),
            "throughput_gbps": round(volume_gbit / self.duration, METRIC_PRECISION),
            "terminal_fraction": _ratio(terminal_s, available),
            "terminal_seconds": round(terminal_s, METRIC_PRECISION),
            "bridge_seconds": round(math.fsum(bridge_s.values()), METRIC_PRECISION),
            "worst_failure_fraction": _ratio(
                connected_s - max(disconnect_s.values(), default=0), self.duration
            ),
        }
        if not detail:
            return metrics
        failures = [
            {
                "a": edge[0],
                "b": edge[1],
                "connected_fraction": _ratio(connected_s - disconnect_s[edge], self.duration),
                "bridge_duration_s": round(bridge_s[edge], METRIC_PRECISION),
                "throughput_gbps": round(
                    max(0.0, volume_gbit - loss_gbit[edge]) / self.duration, METRIC_PRECISION
                ),
            }
            for edge in links
        ]
        metrics["node_redundant_fraction"] = (
            _ratio(node_safe_s, self.duration) if len(self.nodes) > 2 else None
        )
        node_failures = (
            [
                {
                    "satellite": sat,
                    "connected_fraction": _ratio(
                        connected_s - node_disconnect_s[sat], self.duration
                    ),
                }
                for sat in self.nodes
            ]
            if len(self.nodes) > 2
            else []
        )
        return {
            "links": [list(edge) for edge in links],
            "metrics": metrics,
            "failures": failures,
            "node_failures": node_failures,
            "redundancy_intervals": windows,
        }


def optimize_formation(
    plan: FormationPlan, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    """对完整一圈的事件图优化允许建链的星对集合，保持轨道和硬件参数不变。"""
    if plan.communication is None:
        raise ValueError("优化需要终端和链路参数，请先选择 AsterMind 或 Clockwork")
    config = TopologySettings.from_dict({} if settings is None else settings, plan)
    evaluator = _OrbitEvaluator(plan, config)
    front, search = evaluator.search()
    representatives = choose_front(front, config.objective)
    baseline = evaluator.evaluate(plan.links, detail=True)
    results = [
        baseline if edges == plan.links else evaluator.evaluate(edges, detail=True)
        for edges in representatives
    ]
    record = experiment_record(
        plan,
        analysis="topology_optimization",
        optimization_version=OPTIMIZATION_VERSION,
        start_s=0,
        duration_s=evaluator.duration,
        optimization=config.to_dict(),
        precision_decimals=METRIC_PRECISION,
        throughput="time average of instantaneous single-commodity maximum flow, Gbit/s",
        failures="one unavailable undirected edge for the full orbit, reroute over active edges only",
        node_failures="single satellite removed, original and surviving graphs both connected, N>=3",
        terminal_use="both ends, including acquisition, divided by installed terminal seconds",
    )
    return {
        "optimization_version": OPTIMIZATION_VERSION,
        "plan": plan.to_dict(),
        "settings": config.to_dict(),
        "duration_s": evaluator.duration,
        "reproducibility": record,
        "search": search,
        "baseline": baseline,
        "recommendation": results[0] if results else None,
        "pareto": results,
    }
