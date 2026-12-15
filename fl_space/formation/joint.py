"""同高度圆轨道编队与链路部署联合搜索。业务层在仿真的建链窗口内检查限期交付。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import permutations, product
from typing import Any

from fl_space.communication import FlowMessage, Message
from fl_space.communication.models import Serializable

from .analysis import _closest_approaches
from .models import FormationPlan, _array, _number
from .network import within_distance
from .optimizer import TopologySettings, _OrbitEvaluator
from .profiles import experiment_record
from .search import Metrics, Topology, _rank
from .transport import OpticalNetwork

MAX_GRID_POINTS = 25
MAX_SERVICE_TRIALS_PER_POINT = 16
JOINT_VERSION = "joint-1.0"
POINTING_SCENARIOS_URAD = (0, 1, 2, 3, 4)


def run_joint_config(data: dict[str, Any], *, interactive: bool = False) -> dict[str, Any]:
    """只接受声明的四组输入，不信任存档里的结果或候选部署。"""
    keys = {"plan", "grid", "workload", "settings"}
    if (
        not isinstance(data, dict)
        or data.keys() != keys
        or not all(isinstance(data[k], dict) for k in keys)
    ):
        raise ValueError("联合实验需要 plan、grid、workload、settings 四个对象")
    try:
        grid = FormationGrid.from_dict(data["grid"])
        workload = Workload.from_dict(data["workload"])
    except TypeError as error:
        raise ValueError("请检查网格和业务的字段名及类型") from error
    plan = FormationPlan.from_dict(data["plan"])
    if interactive:
        settings = TopologySettings.from_dict(data["settings"], plan)
        if (
            len(plan.satellites) > 6
            or settings.max_links > 6
            or len(grid.phase_offsets_deg) * len(grid.raan_offsets_deg) > 9
            or max(len(workload.release_times_s), len(workload.validation_times_s)) > 4
        ):
            raise ValueError(
                "网页限 6 星、6 条部署边、9 个轨道组合、每组 4 个时刻，较大实验请使用 CLI"
            )
    return optimize_joint(plan, grid, workload, data["settings"])


@dataclass(frozen=True)
class FormationGrid(Serializable):
    """相位和升交点赤经相对输入的离散偏移，轨道面从零编号。"""

    phase_satellite: int
    raan_plane: int
    phase_offsets_deg: tuple[float, ...] = (-5, 0, 5)
    raan_offsets_deg: tuple[float, ...] = (-5, 0, 5)
    minimum_separation_km: float = 1.0

    def __post_init__(self) -> None:
        if type(self.phase_satellite) is not int or self.phase_satellite < 1:
            raise ValueError("相位目标需为正整数卫星编号")
        if type(self.raan_plane) is not int or self.raan_plane < 0:
            raise ValueError("轨道面索引须为非负整数")
        _number(self.minimum_separation_km, "最小间距（km）", 0, 20000)
        for field in ("phase_offsets_deg", "raan_offsets_deg"):
            offsets = getattr(self, field)
            _array(offsets, field, 1, MAX_GRID_POINTS)
            for offset in offsets:
                _number(offset, field, -180, 180)
            if 0 not in offsets or len({o % 360 for o in offsets}) != len(offsets):
                raise ValueError("角度偏移必须包含 0，且不能有等价或重复角度")
            object.__setattr__(self, field, tuple(sorted(offsets)))
        if len(self.phase_offsets_deg) * len(self.raan_offsets_deg) > MAX_GRID_POINTS:
            raise ValueError("联合搜索最多 25 个轨道组合")

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "phase_offsets_deg": list(self.phase_offsets_deg),
            "raan_offsets_deg": list(self.raan_offsets_deg),
        }

    def apply(self, plan: FormationPlan, phase: float, raan: float) -> FormationPlan:
        """只修改指定卫星初相位与指定轨道面 RAAN，不执行在轨机动。"""
        if self.phase_satellite not in {sat.id for sat in plan.satellites}:
            raise ValueError("指定的相位卫星不存在")
        if self.raan_plane not in {sat.plane for sat in plan.satellites}:
            raise ValueError("指定的轨道面不存在或没有卫星")
        planes = list(plan.planes)
        planes[self.raan_plane] = (planes[self.raan_plane] + raan) % 360
        sats = tuple(
            replace(sat, phase_deg=(sat.phase_deg + phase) % 360)
            if sat.id == self.phase_satellite
            else sat
            for sat in plan.satellites
        )
        return replace(plan, planes=tuple(planes), satellites=sats)


@dataclass(frozen=True)
class Workload(Serializable):
    """每个非宿星同时发往同一宿星的等长数据。参数为受控实验假设。"""

    release_times_s: tuple[float, ...] = (5, 1405, 2805, 4205)
    payload_bytes: int = 8_000_000
    budget_s: float = 0.03
    relay_s: float = 0.001
    validation_times_s: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _array(self.release_times_s, "业务释放时刻", 1, 16)
        previous = -1
        for t in self.release_times_s:
            _number(t, "业务释放时刻（s）", 0, 14400)
            if t <= previous:
                raise ValueError("业务释放时刻必须严格递增")
            previous = t
        object.__setattr__(self, "release_times_s", tuple(self.release_times_s))
        if type(self.payload_bytes) is not int or not 1 <= self.payload_bytes <= 10**12:
            raise ValueError("单条业务字节数必须在 1 至 10^12 之间")
        _number(self.budget_s, "接收期限（s）", 1e-6, 14400)
        _number(self.relay_s, "中继处理时间（s）", 0, 3600)
        _array(self.validation_times_s, "留出时刻", 0, 16)
        previous = -1
        for t in self.validation_times_s:
            _number(t, "留出时刻（s）", 0, 14400)
            if t <= previous or any(abs(t - s) < self.budget_s for s in self.release_times_s):
                raise ValueError("留出时刻必须严格递增且与搜索业务窗口分离")
            previous = t
        object.__setattr__(self, "validation_times_s", tuple(self.validation_times_s))

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "release_times_s": list(self.release_times_s),
            "validation_times_s": list(self.validation_times_s),
        }

    def messages(self, nodes: tuple[int, ...], target: int) -> list[FlowMessage]:
        return [
            FlowMessage(
                f"sat-{sat}",
                f"sat-{sat}",
                f"sat-{target}",
                Message(f"batch-{i}-sat-{sat}", self.payload_bytes, t, t + self.budget_s),
            )
            for i, t in enumerate(self.release_times_s)
            for sat in nodes
            if sat != target
        ]


def audit_priority(report: dict[str, Any]) -> dict[str, Any]:
    """冻结方案，枚举留出时刻的同批优先顺序。每种顺序贯穿全部批次。"""
    workload = Workload.from_dict(report["workload"])
    if not workload.validation_times_s or len(report["plan"]["satellites"]) > 6:
        raise ValueError("优先顺序检查需要留出时刻，且最多 6 星")
    held = replace(workload, release_times_s=workload.validation_times_s, validation_times_s=())
    target = report["settings"]["target"]
    clients = sorted(sat["id"] for sat in report["plan"]["satellites"] if sat["id"] != target)
    audit = {}
    for label in ("baseline", "topology_only", "joint_service"):
        if label not in report["cases"]:
            continue
        plan = FormationPlan.from_dict(report["cases"][label]["plan"])
        network = OpticalNetwork(plan, held.relay_s)
        counts: Counter[tuple[int, int]] = Counter()
        for order in permutations(clients):
            messages = held.messages(order, target)
            received = [
                network.run(messages, {}, network.duration_s, failed_edge=edge).metrics[
                    "unique_delivered_bytes"
                ]
                // held.payload_bytes
                for edge in (None, *plan.links)
            ]
            counts[received[0], min(received[1:], default=received[0])] += 1
        audit[label] = [
            {"normal": n, "worst_failure": worst, "permutations": number}
            for (n, worst), number in sorted(counts.items())
        ]
    return audit


def _workload_result(
    plan: FormationPlan, workload: Workload, messages: list[FlowMessage], detail: bool = False
) -> dict[str, Any]:
    network = OpticalNetwork(plan, workload.relay_s)
    normal = network.run(messages, {}, network.duration_s)
    latencies = [
        normal.messages[item.message.message_id]["arrival_s"] - item.message.created_s
        for item in messages
        if normal.messages[item.message.message_id]["arrival_s"] is not None
    ]
    failures = []
    for edge in plan.links:
        trial = network.run(messages, {}, network.duration_s, failed_edge=edge)
        failures.append(
            {"edge": list(edge), "delivered_bytes": trial.metrics["unique_delivered_bytes"]}
        )
    delivered = normal.metrics["unique_delivered_bytes"]
    summary = {
        "offered_bytes": len(messages) * workload.payload_bytes,
        "delivered_bytes": delivered,
        "worst_failure_bytes": min((row["delivered_bytes"] for row in failures), default=delivered),
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else None,
        "hop_payload_bytes": normal.metrics["hop_payload_bytes"],
    }
    if detail:
        summary.update(
            failures=failures,
            normal=normal.to_dict(),
            period_fingerprint=network.period["reproducibility"]["config_sha256"],
        )
    return summary


def _pointing_control(
    plan: FormationPlan,
    config: TopologySettings,
    held: Workload,
    messages: list[FlowMessage],
) -> dict[str, Any]:
    """冻结已选部署。各档为绝对固定误差假设，不代表实测抖动或发生概率。"""
    hardware = plan.communication
    assert hardware is not None and hardware.profile == "astermind"
    rows = []
    for error in sorted({*POINTING_SCENARIOS_URAD, hardware.pointing_error_urad}):
        variant = replace(plan, communication=replace(hardware, pointing_error_urad=error))
        evaluator = _OrbitEvaluator(variant, replace(config, candidate_scope="configured"))
        metrics = evaluator.evaluate(variant.links)
        rows.append(
            {
                "pointing_error_urad": error,
                "connected_fraction": metrics["connected_fraction"],
                "redundant_fraction": metrics["redundant_fraction"],
                "meets_network_constraint": (
                    metrics["connected_fraction"] > 0
                    and metrics["redundant_fraction"] >= config.min_redundancy
                ),
                "validation": _workload_result(variant, held, messages),
            }
        )
    return {
        "scope": "synthetic constant absolute pointing error, frozen deployment, held-out traffic",
        "nominal_urad": hardware.pointing_error_urad,
        "rows": rows,
    }


@dataclass(frozen=True)
class _Candidate:
    plan: FormationPlan
    offsets: tuple[float, float]
    metrics: Metrics
    service: dict[str, Any]
    closest: dict[str, Any]

    def network_key(self, objective: str) -> tuple:
        rank = _rank(self.plan.links, self.metrics, objective)
        return (*rank[:-1], sum(map(abs, self.offsets)), self.offsets, rank[-1])

    def service_key(self, objective: str) -> tuple:
        return (
            -self.service["worst_failure_bytes"],
            -self.service["delivered_bytes"],
            self.service["mean_latency_s"]
            if self.service["mean_latency_s"] is not None
            else float("inf"),
            *self.network_key(objective),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "phase_offset_deg": self.offsets[0],
            "raan_offset_deg": self.offsets[1],
            "links": [list(edge) for edge in self.plan.links],
            "metrics": self.metrics,
            "service": self.service,
        }


def optimize_joint(
    plan: FormationPlan,
    grid: FormationGrid,
    workload: Workload,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """报告原始、仅拓扑、仅编队、联合网络及联合业务五种决策，分别标注搜索覆盖。"""
    if plan.communication is None or len(plan.satellites) > 8:
        raise ValueError("联合实验需要通信模型，首版支持 2 至 8 星")
    config = TopologySettings.from_dict({} if settings is None else settings, plan)
    nodes = tuple(sorted(s.id for s in plan.satellites))
    messages = workload.messages(nodes, config.target)
    trials = []
    winners: dict[str, _Candidate] = {}
    network_exact = service_exact = True
    tested = admitted = replayed = 0

    def keep(label: str, candidate: _Candidate) -> None:
        key = _Candidate.network_key if label == "joint_network" else _Candidate.service_key
        if label not in winners or key(candidate, config.objective) < key(
            winners[label], config.objective
        ):
            winners[label] = candidate

    for phase, raan in product(grid.phase_offsets_deg, grid.raan_offsets_deg):
        variant = grid.apply(plan, phase, raan)
        evaluator = _OrbitEvaluator(variant, config)
        duration = evaluator.duration
        if (
            max(*workload.release_times_s, *workload.validation_times_s, 0) + workload.budget_s
            > duration
        ):
            raise ValueError("业务的接收期限不能超过整圈时长")
        closest = _closest_approaches(evaluator.orbits, 0, duration)[0]
        unsafe = within_distance(closest["distance_km"] * 1000, grid.minimum_separation_km * 1000)
        row: dict[str, Any] = {
            "phase_offset_deg": phase,
            "raan_offset_deg": raan,
            "closest_approach": closest,
            "separation_ok": not unsafe,
        }
        trials.append(row)
        original = phase == raan == 0
        if unsafe and not original:
            continue
        initial_metrics = evaluator.evaluate(variant.links)
        cache: dict[Topology, _Candidate] = {}

        def candidate(
            edges: Topology,
            metrics: Metrics,
            *,
            orbit=variant,
            offset=(phase, raan),
            approach=closest,
            memo=cache,
        ) -> _Candidate:
            if edges not in memo:
                deployment = replace(orbit, links=edges)
                memo[edges] = _Candidate(
                    deployment,
                    offset,
                    metrics,
                    _workload_result(deployment, workload, messages),
                    approach,
                )
            return memo[edges]

        if original:
            winners["baseline"] = candidate(variant.links, initial_metrics)
        if unsafe:
            continue
        if (
            len(variant.links) <= config.max_links
            and initial_metrics["connected_fraction"] > 0
            and initial_metrics["redundant_fraction"] >= config.min_redundancy
        ):
            keep("formation_only", candidate(variant.links, initial_metrics))

        feasible: dict[Topology, Metrics] = {}
        front, search = evaluator.search(feasible.__setitem__)
        row["search"] = search
        network_exact &= search["exact"]
        tested += search["evaluated"]
        admitted += search["feasible"]
        if not feasible:
            continue
        # 优先包含纯网络目标的首选。保留非前沿部署，避免仅凭最大流排除短路径。
        best_network = min(front, key=lambda e, f=front: _rank(e, f[e], config.objective))
        ordered = sorted(feasible, key=lambda e, f=feasible: _rank(e, f[e], config.objective))
        selected = [best_network, *(e for e in ordered if e != best_network)][
            :MAX_SERVICE_TRIALS_PER_POINT
        ]
        service_exact &= len(selected) == len(feasible)
        replayed += len(selected)
        keep("joint_network", candidate(best_network, front[best_network]))
        choices = [candidate(edges, feasible[edges]) for edges in selected]
        best = min(choices, key=lambda c: c.service_key(config.objective))
        if original:
            keep("topology_only", best)
        keep("joint_service", best)
        row["service_evaluated"] = len(choices)
        row["best"] = best.summary()

    cases = {}
    for name, winner in winners.items():
        report = {
            **winner.summary(),
            "plan": winner.plan.to_dict(),
            "closest_approach": winner.closest,
            "service": _workload_result(winner.plan, workload, messages, detail=True),
            "feasible": (
                not within_distance(
                    winner.closest["distance_km"] * 1000, grid.minimum_separation_km * 1000
                )
                and len(winner.plan.links) <= config.max_links
                and winner.metrics["connected_fraction"] > 0
                and winner.metrics["redundant_fraction"] >= config.min_redundancy
            ),
        }
        if workload.validation_times_s:
            holdout = replace(
                workload, release_times_s=workload.validation_times_s, validation_times_s=()
            )
            held_messages = holdout.messages(nodes, config.target)
            report["validation"] = _workload_result(winner.plan, holdout, held_messages)
            if plan.communication.profile == "astermind" and name in (
                "topology_only",
                "joint_service",
            ):
                report["pointing_control"] = _pointing_control(
                    winner.plan, config, holdout, held_messages
                )
        cases[name] = report
    inputs = {"settings": config.to_dict(), "grid": grid.to_dict(), "workload": workload.to_dict()}
    return {
        "joint_version": JOINT_VERSION,
        "plan": plan.to_dict(),
        **inputs,
        "reproducibility": experiment_record(
            plan,
            **inputs,
            joint_version=JOINT_VERSION,
            analysis="joint",
            service="store and forward, one reservation per undirected edge until arrival",
            order="worst single edge bytes, normal bytes, mean latency, topology rank",
            service_limit_per_grid_point=MAX_SERVICE_TRIALS_PER_POINT,
        ),
        "messages": [item.to_dict() for item in messages],
        "search": {
            "points": len(trials),
            "evaluated": tested,
            "feasible": admitted,
            "service_evaluated": replayed,
            "network_exact": network_exact,
            "service_exact": network_exact and service_exact,
            "rejected_separation": sum(not trial["separation_ok"] for trial in trials),
        },
        "trials": trials,
        "cases": cases,
    }
