"""用星间几何可用性构造当前时刻的通信图。"""

from __future__ import annotations

from collections import Counter, deque
import heapq
from itertools import combinations
import math
from typing import Any

from fl_space.communication import line_of_sight, orbit_position_provider
from fl_space.communication.rf_channel import LIGHT_SPEED_MPS
from fl_space.environment import CelestialBody
from fl_space.orbit import KeplerOrbit, create_circular_orbit

from .models import PLAN_VERSION, FormationPlan, _number
from .network import (
    COINCIDENCE_TOLERANCE_M,
    Edge,
    LinkSchedule,
    position_coefficients,
    within_distance,
)
from .profiles import experiment_record

Adjacency = dict[int, set[int]]
Vector = tuple[float, ...]
PERIOD_SAMPLE_COUNT = 144


def _hop_distances(adjacency: Adjacency, origin: int) -> dict[int, int]:
    distances = {origin: 0}
    pending = deque([origin])
    while pending:
        node = pending.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                pending.append(neighbor)
    return distances


def _core_numbers(adjacency: Adjacency) -> dict[int, int]:
    remaining_degree = {node: len(neighbors) for node, neighbors in adjacency.items()}
    candidates = [(degree, node) for node, degree in remaining_degree.items()]
    heapq.heapify(candidates)
    core = {}
    while candidates:
        degree, node = heapq.heappop(candidates)
        if node in core or remaining_degree[node] != degree:
            continue
        core[node] = degree
        for neighbor in adjacency[node]:
            if neighbor not in core and remaining_degree[neighbor] > degree:
                remaining_degree[neighbor] -= 1
                heapq.heappush(candidates, (remaining_degree[neighbor], neighbor))
    return dict(sorted(core.items()))


def _cut_elements(adjacency: Adjacency) -> tuple[list[list[int]], list[int]]:
    """用 DFS 的访问次序和回边检测桥与割点。"""
    discovered: dict[int, int] = {}
    bridges = []
    articulation_points = set()

    def visit(node: int, parent: int | None = None) -> int:
        discovered[node] = low = len(discovered)
        children = 0
        for neighbor in adjacency[node]:
            if neighbor == parent:
                continue
            if neighbor in discovered:
                low = min(low, discovered[neighbor])
                continue

            children += 1
            child_low = visit(neighbor, node)
            low = min(low, child_low)
            if child_low > discovered[node]:
                bridges.append([min(node, neighbor), max(node, neighbor)])
            if parent is not None and child_low >= discovered[node]:
                articulation_points.add(node)
        if parent is None and children > 1:
            articulation_points.add(node)
        return low

    for node in adjacency:
        if node not in discovered:
            visit(node)
    return sorted(bridges), sorted(articulation_points)


def _components(adjacency: Adjacency) -> list[list[int]]:
    components = []
    unvisited = set(adjacency)
    while unvisited:
        distances = _hop_distances(adjacency, min(unvisited))
        components.append(sorted(distances))
        unvisited.difference_update(distances)
    return components


def _graph_summary(adjacency: Adjacency, active_links: int) -> dict[str, Any]:
    components = _components(adjacency)
    diameter = None
    if len(components) == 1:
        diameter = max(max(_hop_distances(adjacency, vertex).values()) for vertex in adjacency)
    core_numbers = _core_numbers(adjacency)
    bridges, articulation_points = _cut_elements(adjacency)
    return {
        "active_links": active_links,
        "components": components,
        "core_numbers": core_numbers,
        "max_core": max(core_numbers.values()),
        "bridges": bridges,
        "articulation_points": articulation_points,
        "diameter_hops": diameter,
    }


def _plane_orbit(
    plan: FormationPlan, index: int, phase_deg: float, earth: CelestialBody
) -> KeplerOrbit:
    return create_circular_orbit(
        plan.altitude_km,
        plan.inclination_for_plane(index),
        plan.planes[index],
        phase_deg,
        earth,
    )


def _satellite_orbits(plan: FormationPlan, earth: CelestialBody) -> dict[int, KeplerOrbit]:
    return {sat.id: _plane_orbit(plan, sat.plane, sat.phase_deg, earth) for sat in plan.satellites}


def _link_status(a_m: Vector, b_m: Vector, distance_m: float, max_distance_km: float) -> str:
    if distance_m < COINCIDENCE_TOLERANCE_M:
        return "coincident"
    if not line_of_sight(a_m, b_m):
        return "earth_occluded"
    if not within_distance(distance_m, max_distance_km * 1000):
        return "out_of_range"
    return "available"


def analyze_formation(plan: FormationPlan) -> dict[str, Any]:
    """计算编队在给定时刻的链路几何状态和可用通信图。

    圆轨道通过现有 Kepler 模型传播至同一时刻，用米制 ECEF 坐标判定
    WGS84 地球遮挡。无向边可用性取决于遮挡、端点重合和假设的距离上限。
    距离和单程 d/c 分别以 km 与 ms 返回。启用通信配置后从历元恢复捕获与占用。
    """
    earth = CelestialBody.earth()
    orbits = _satellite_orbits(plan, earth)
    positions_m = {
        sat: orbit_position_provider(orbit)(plan.time_s) for sat, orbit in orbits.items()
    }
    adjacency = {sat: set() for sat in positions_m}

    links = []
    for a, b in plan.links:
        start_m, end_m = positions_m[a], positions_m[b]
        distance_m = math.dist(start_m, end_m)
        status = _link_status(start_m, end_m, distance_m, plan.max_link_distance_km)
        links.append(
            {
                "a": a,
                "b": b,
                "status": status,
                "distance_km": distance_m / 1000,
                "propagation_ms": 1000 * distance_m / LIGHT_SPEED_MPS,
            }
        )

    if plan.communication:
        LinkSchedule(plan, orbits, plan.time_s).snapshot(links, plan.time_s)
    active_links = 0
    for link in links:
        if link["status"] == "available":
            adjacency[link["a"]].add(link["b"])
            adjacency[link["b"]].add(link["a"])
            active_links += 1

    planes = []
    for index in range(len(plan.planes)):
        orbit = _plane_orbit(plan, index, 0, earth)
        x_axis, y_axis = orbit.plane_axes_ecef_at_time(plan.time_s / 60)
        planes.append(
            {
                "index": index,
                "radius_m": orbit.orbit_radius_km * 1000,
                "x_axis_ecef": x_axis,
                "y_axis_ecef": y_axis,
            }
        )

    return {
        "schema_version": PLAN_VERSION,
        "plan": plan.to_dict(),
        "fidelity": "kepler",
        "source": "paper_parameters_and_assumptions" if plan.communication else "assumption",
        "reproducibility": experiment_record(plan, analysis="snapshot"),
        "links": links,
        "graph": _graph_summary(adjacency, active_links),
        "scene": {
            "reference_frame": "ECEF",
            "period_s": next(iter(orbits.values())).period_min * 60,
            "positions_m": positions_m,
            "planes": planes,
        },
    }


def _closest_approaches(
    orbits: dict[int, KeplerOrbit], start_s: float, duration_s: float
) -> list[dict[str, Any]]:
    # 同高度的圆轨道有共同角速度。任意星对的相对位置可写作 a*cos(θ)+b*sin(θ)，
    # 其中 θ 自报告起点累加。用共同的起点坐标轴即可求距离，无需追踪地球自转。
    coefficients = {
        sat: position_coefficients(orbit, start_s / 60) for sat, orbit in orbits.items()
    }
    approaches = []
    for a, b in combinations(sorted(coefficients), 2):
        p_a, q_a = coefficients[a]
        p_b, q_b = coefficients[b]
        u = tuple(x - y for x, y in zip(p_a, p_b))
        v = tuple(x - y for x, y in zip(q_a, q_b))
        uu = sum(x * x for x in u)
        vv = sum(y * y for y in v)
        uv = sum(x * y for x, y in zip(u, v))
        # 最小值相位以 π 为周期，取报告起点后的第一次。直接计算距离以避免近接消减误差。
        spread = math.hypot(uu - vv, 2 * uv)
        theta = 0.0
        # spread = d_max² - d_min²。距离变化小于数值容差时取报告起点。
        if spread > COINCIDENCE_TOLERANCE_M * math.sqrt(max(uu, vv)):
            theta = ((math.atan2(2 * uv, uu - vv) + math.pi) / 2) % math.pi
        co, si = math.cos(theta), math.sin(theta)
        distance_m = math.hypot(*(x * co + y * si for x, y in zip(u, v)))
        approaches.append(
            {
                "a": a,
                "b": b,
                "distance_km": distance_m / 1000,
                "time_s": start_s + theta / math.tau * duration_s,
            }
        )
    return sorted(
        approaches, key=lambda pair: (pair["distance_km"], pair["time_s"], pair["a"], pair["b"])
    )


def _network_period(
    plan: FormationPlan, orbits: dict[int, KeplerOrbit], duration_s: float
) -> dict[str, Any]:
    """对事件区间积分；144 个中点只用于画图，不将捕获时间取整为采样步长。"""
    end_s = plan.time_s + duration_s
    schedule = LinkSchedule(plan, orbits, end_s)
    step_s = duration_s / PERIOD_SAMPLE_COUNT
    samples = []
    counters: dict[Edge, Counter[str]] = {edge: Counter() for edge in plan.links}
    rate_intervals: dict[Edge, list[dict[str, float]]] = {edge: [] for edge in plan.links}
    connectivity: list[dict[str, Any]] = []
    connected_s = geometric_s = 0.0
    min_core = len(orbits)
    max_components = 1
    acquisitions = 0
    previous: dict[Edge, float] = {}
    for start, stop in schedule.intervals(end_s):
        left = max(start, plan.time_s)
        elapsed = stop - left
        if elapsed <= 0:
            previous = schedule.ready.copy()
            continue
        geometric = {sat: set() for sat in orbits}
        active = {sat: set() for sat in orbits}
        active_count = 0
        for edge, rate in schedule.rates.items():
            first, second = edge
            geometric[first].add(second)
            geometric[second].add(first)
            stats = counters[edge]
            stats["geometry_duration_s"] += elapsed
            if not rate:
                stats["below_sensitivity_duration_s"] += elapsed
                continue
            if edge not in schedule.ready:
                stats["terminal_busy_duration_s"] += elapsed
                continue
            ready = schedule.ready[edge]
            if previous.get(edge) != ready and start >= plan.time_s:
                acquisitions += 1
            if ready > start:
                stats["acquisition_duration_s"] += elapsed
                continue
            active_count += 1
            active[first].add(second)
            active[second].add(first)
            stats["available_duration_s"] += elapsed
            stats["capacity_gb"] += elapsed * rate / 8
            # 其他链路的事件不截断本链路的连续等速窗口。
            windows = rate_intervals[edge]
            if windows and windows[-1]["end_s"] == left and windows[-1]["rate_gbps"] == rate:
                windows[-1]["end_s"] = stop
            else:
                windows.append({"start_s": left, "end_s": stop, "rate_gbps": rate})
        previous = schedule.ready.copy()
        if len(_components(geometric)) == 1:
            geometric_s += elapsed
        components = len(_components(active))
        if connectivity and connectivity[-1]["connected"] == (components == 1):
            connectivity[-1]["end_s"] = stop
        else:
            connectivity.append({"start_s": left, "end_s": stop, "connected": components == 1})
        if components == 1:
            connected_s += elapsed
        core = max(_core_numbers(active).values())
        min_core = min(min_core, core)
        max_components = max(max_components, components)
        for first, second in _cut_elements(active)[0]:
            counters[first, second]["bridge_duration_s"] += elapsed
        while len(samples) < PERIOD_SAMPLE_COUNT:
            time_s = plan.time_s + (len(samples) + 0.5) * step_s
            if time_s >= stop:
                break
            samples.append(
                {
                    "time_s": time_s,
                    "active_links": active_count,
                    "components": components,
                    "max_core": core,
                }
            )
    fields = (
        "geometry_duration_s",
        "below_sensitivity_duration_s",
        "terminal_busy_duration_s",
        "acquisition_duration_s",
        "available_duration_s",
        "bridge_duration_s",
        "capacity_gb",
    )
    return {
        "graph": {
            "connected_duration_s": connected_s,
            "min_max_core": min_core,
            "max_components": max_components,
        },
        "communication_summary": {
            "capacity_gb": math.fsum(stats["capacity_gb"] for stats in counters.values()),
            "acquisition_count": acquisitions,
            "geometric_connected_duration_s": geometric_s,
            "connectivity_intervals": connectivity,
        },
        "links": [
            {
                "a": a,
                "b": b,
                **{key: stats[key] for key in fields},
                "rate_intervals": rate_intervals[a, b],
            }
            for (a, b), stats in counters.items()
        ],
        "samples": samples,
    }


def analyze_formation_period(
    plan: FormationPlan, minimum_separation_km: float = 1.0
) -> dict[str, Any]:
    """评估所选时刻起的一圈轨道，近距解析求解，通信图按等间隔中点展示。

    所有星对均参与近距筛查，链路统计仅使用已配置且几何可用的无向边。
    近距阈值以 km 计。纯几何模式按样本统计，通信模式按事件区间积分。
    """
    _number(minimum_separation_km, "最小间距阈值（km）", 0, 20_000)
    orbits = _satellite_orbits(plan, CelestialBody.earth())
    duration_s = next(iter(orbits.values())).period_min * 60
    step_s = duration_s / PERIOD_SAMPLE_COUNT
    approaches = _closest_approaches(orbits, plan.time_s, duration_s)
    common = {
        "schema_version": PLAN_VERSION,
        "plan": plan.to_dict(),
        "fidelity": "kepler",
        "source": "paper_parameters_and_assumptions" if plan.communication else "assumption",
        "reproducibility": experiment_record(
            plan,
            analysis="period",
            minimum_separation_km=minimum_separation_km,
            samples=PERIOD_SAMPLE_COUNT,
        ),
        "sampling": "uniform_midpoint",
        "integration": "link_events" if plan.communication else "uniform_midpoint",
        "start_s": plan.time_s,
        "duration_s": duration_s,
        "step_s": step_s,
        "closest_approach": approaches[0],
        "minimum_separation_km": minimum_separation_km,
        "close_pairs": [
            pair
            for pair in approaches
            if within_distance(pair["distance_km"] * 1000, minimum_separation_km * 1000)
        ],
    }
    if plan.communication:
        return {**common, **_network_period(plan, orbits, duration_s)}
    providers = {sat: orbit_position_provider(orbit) for sat, orbit in orbits.items()}
    available_counts: Counter[tuple[int, int]] = Counter()
    bridge_counts: Counter[tuple[int, int]] = Counter()
    samples = []
    for index in range(PERIOD_SAMPLE_COUNT):
        time_s = plan.time_s + (index + 0.5) * step_s
        positions_m = {sat: provider(time_s) for sat, provider in providers.items()}
        adjacency = {sat: set() for sat in positions_m}
        active_links = 0
        for a, b in plan.links:
            start_m, end_m = positions_m[a], positions_m[b]
            status = _link_status(
                start_m, end_m, math.dist(start_m, end_m), plan.max_link_distance_km
            )
            if status == "available":
                adjacency[a].add(b)
                adjacency[b].add(a)
                available_counts[(a, b)] += 1
                active_links += 1
        bridges, _ = _cut_elements(adjacency)
        bridge_counts.update((a, b) for a, b in bridges)
        samples.append(
            {
                "time_s": time_s,
                "active_links": active_links,
                "components": len(_components(adjacency)),
                "max_core": max(_core_numbers(adjacency).values()),
            }
        )

    return {
        **common,
        "graph": {
            "connected_duration_s": duration_s
            * (sum(sample["components"] == 1 for sample in samples) / PERIOD_SAMPLE_COUNT),
            "min_max_core": min(sample["max_core"] for sample in samples),
            "max_components": max(sample["components"] for sample in samples),
        },
        "links": [
            {
                "a": a,
                "b": b,
                "available_duration_s": duration_s
                * (available_counts[(a, b)] / PERIOD_SAMPLE_COUNT),
                "bridge_duration_s": duration_s * (bridge_counts[(a, b)] / PERIOD_SAMPLE_COUNT),
            }
            for a, b in plan.links
        ],
        "samples": samples,
    }
