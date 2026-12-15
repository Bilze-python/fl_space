"""同高度圆轨道上的链路窗口、双端终端占用与捕获事件。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from copy import copy
from functools import cached_property, lru_cache
import math
from typing import Any

import numpy as np

from fl_space.communication import line_of_sight
from fl_space.communication.geometry import LOS_SURFACE_THRESHOLD, WGS84_A_M, WGS84_B_M
from fl_space.communication.optical import OpticalTerminal
from fl_space.orbit import KeplerOrbit

from .models import FormationPlan

Edge = tuple[int, int]
Vector = tuple[float, ...]
Coefficients = tuple[Vector, Vector]
Waveforms = tuple[OpticalTerminal, ...]
COINCIDENCE_TOLERANCE_M = 1e-6
EVENT_TIME_DECIMALS = 6


def within_distance(distance_m: float, limit_m: float) -> bool:
    """统一米制门限，吸收由地心坐标相减造成的亚微米舍入误差。"""
    return distance_m <= limit_m + COINCIDENCE_TOLERANCE_M


def position_coefficients(orbit: KeplerOrbit, time_min: float) -> Coefficients:
    """位置与沿轨切向量（m）。共同绕地轴旋转不改变距离和 WGS84 遮挡。"""
    x, y = orbit.plane_axes_ecef_at_time(time_min)
    phase = orbit.true_anomaly_at_time(time_min)
    co, si = math.cos(phase), math.sin(phase)
    radius_m = orbit.orbit_radius_km * 1000
    return (
        tuple(radius_m * (axis_x * co + axis_y * si) for axis_x, axis_y in zip(x, y)),
        tuple(radius_m * (-axis_x * si + axis_y * co) for axis_x, axis_y in zip(x, y)),
    )


def _position(coeff: Coefficients, angle: float) -> Vector:
    co, si = math.cos(angle), math.sin(angle)
    return tuple(x * co + y * si for x, y in zip(*coeff))


def _crossings(first: Coefficients, second: Coefficients, limits_m: list[float]) -> set[float]:
    """在半圈内解析求所有距离门限的交点，角度单位 rad。"""
    # 同角速度的圆轨道满足 d² = mean + amplitude * cos(2θ - offset)。
    delta_position = tuple(x - y for x, y in zip(first[0], second[0]))
    delta_tangent = tuple(x - y for x, y in zip(first[1], second[1]))
    pos_sq = sum(x * x for x in delta_position)
    tan_sq = sum(x * x for x in delta_tangent)
    product = sum(x * y for x, y in zip(delta_position, delta_tangent))
    mean = (pos_sq + tan_sq) / 2
    amplitude = math.hypot((pos_sq - tan_sq) / 2, product)
    roots = {0.0, math.pi}
    if amplitude <= 16 * math.ulp(mean):
        return roots
    offset = math.atan2(product, (pos_sq - tan_sq) / 2)
    # 让极值落在区间端点，避免恰在中点过极重合时误删整段可见窗口。
    # 不占时长的接触由快照单独标记，极值两侧同速的区间会合并。
    roots.update(((offset + delta) / 2) % math.pi for delta in (0, math.pi))
    for limit in limits_m:
        ratio = (limit * limit - mean) / amplitude
        if -1 < ratio < 1:
            angle = math.acos(ratio)
            roots.update(((offset + sign * angle) / 2) % math.pi for sign in (-1, 1))
    return roots


def _limb_crossings(first: Coefficients, second: Coefficients) -> list[float]:
    """求 WGS84 相切事件，保留短于绘图采样步长的掠边窗口。"""
    axes = np.array([WGS84_A_M, WGS84_A_M, WGS84_B_M])
    a, b = np.asarray(first) / axes
    c, d = np.asarray(second) / axes
    # 按半轴归一化后，原点到两星连线的距离平方为 |p×q|² / |p-q|²。
    # 设 x=tan(θ)，p=(a+bx)cosθ，q=(c+dx)cosθ。消去分母得到四次多项式。
    u = np.cross(a, c)
    v = np.cross(a, d) + np.cross(b, c)
    w = np.cross(b, d)
    s, t = a - c, b - d
    cross_sq = np.array([u @ u, 2 * (u @ v), v @ v + 2 * (u @ w), 2 * (v @ w), w @ w])
    delta_sq = np.array([s @ s, 2 * (s @ t), t @ t])
    coeff = cross_sq - LOS_SURFACE_THRESHOLD * np.convolve(delta_sq, [1.0, 0.0, 1.0])
    # 在正切与余切各自的 [-1,1] 内求根，避免半圈中点的正切奇点。
    # 直线相切只提供候选边界，是否遮挡仍由区间内的线段视线判断。
    roots = []
    for reciprocal, polynomial in ((False, coeff), (True, coeff[::-1])):
        for root in np.polynomial.polynomial.polyroots(polynomial):
            if abs(root.imag) < 1e-8 and abs(root.real) <= 1 + 1e-8:
                angle = math.atan(float(root.real))
                roots.append((math.pi / 2 - angle if reciprocal else angle) % math.pi)
    return roots


def _optical_budget(
    waveforms: Waveforms,
    distance_m: float,
    rate_cap_gbps: float,
) -> dict[str, float | int | bool]:
    """对同一个终端选择限速后容量最高的波形。同速先取物理容量高者，再取低 BER。"""
    if len(waveforms) == 1:
        return waveforms[0].budget(distance_m, rate_cap_gbps)
    candidates = (item.budget(distance_m, rate_cap_gbps) for item in waveforms)
    return max(
        candidates, key=lambda item: (item["rate_gbps"], item["physical_rate_gbps"], -item["ber"])
    )


def physical_rate(
    start: Vector, end: Vector, range_m: float, rate_cap_gbps: float, waveforms: Waveforms
) -> float | None:
    """单星对在终端分配前的物理速率（Gb/s）。位置在同一地心坐标系下，单位米。"""
    distance_m = math.dist(start, end)
    if (
        distance_m < COINCIDENCE_TOLERANCE_M
        or not within_distance(distance_m, range_m)
        or not line_of_sight(start, end)
    ):
        return None
    if waveforms:
        return _optical_budget(waveforms, distance_m, rate_cap_gbps)["rate_gbps"]
    return rate_cap_gbps


@lru_cache(maxsize=4096)
def _half_orbit(
    first: Coefficients,
    second: Coefficients,
    range_m: float,
    rate_cap_gbps: float,
    waveforms: Waveforms,
    ranges_m: tuple[float, ...],
) -> tuple[tuple[float, float | None], ...]:
    """每个区间返回起始相位、单向 Gb/s。None 为不可见，0 为未通过光预算。"""
    roots = _crossings(first, second, [range_m, *ranges_m])
    radius_m = math.hypot(*first[0])
    # 小于地球外接球对应的地平弦长时，范围内的同高度链路全程无遮挡。
    if range_m >= 2 * math.sqrt(radius_m**2 - WGS84_A_M**2):
        roots.update(_limb_crossings(first, second))
    boundaries = sorted(roots)
    windows: list[tuple[float, float | None]] = []
    for left, right in zip(boundaries, boundaries[1:]):
        angle = (left + right) / 2
        start, end = _position(first, angle), _position(second, angle)
        rate = physical_rate(start, end, range_m, rate_cap_gbps, waveforms)
        if not windows or windows[-1][1] != rate:
            windows.append((left, rate))
    return tuple(windows)


class LinkSchedule:
    """自模拟零时刻起保留可用终端，释放后优先为距离近的链路分配双端终端。"""

    def __init__(self, plan: FormationPlan, orbits: dict[int, KeplerOrbit], end_s: float):
        config = plan.communication
        if config is None:
            raise ValueError("计算终端占用需要通信模型")
        self.config = config
        self.period_s = next(iter(orbits.values())).period_min * 60
        self.coefficients = {sat: position_coefficients(orbit, 0) for sat, orbit in orbits.items()}
        self.waveforms = tuple(
            OpticalTerminal(pointing_error_urad=config.pointing_error_urad, symbol_rate_gbaud=rate)
            for rate in config.symbol_rates_gbaud
        )
        ranges_m = tuple(
            distance for item in self.waveforms for distance in item.modulation_ranges_m().values()
        )
        self.events: dict[float, dict[Edge, float | None]] = defaultdict(dict)
        self.events[0.0] = {}
        for edge in plan.links:
            first, second = (self.coefficients[sat] for sat in edge)
            windows = _half_orbit(
                first,
                second,
                plan.max_link_distance_km * 1000,
                config.rate_cap_gbps,
                self.waveforms,
                ranges_m,
            )
            for half in range(math.floor(2 * end_s / self.period_s) + 1):
                for angle, rate in windows:
                    if half and angle == 0 and rate == windows[-1][1]:
                        continue
                    # 微秒级合并同一轨道几何产生的数值近似事件。
                    time_s = round(
                        (half / 2 + angle / math.tau) * self.period_s, EVENT_TIME_DECIMALS
                    )
                    if time_s <= end_s:
                        self.events[time_s][edge] = rate
        self.rates: dict[Edge, float] = {}
        self.ready: dict[Edge, float] = {}

    @cached_property
    def edge_events(self) -> dict[Edge, list[tuple[float, float | None]]]:
        """倒排一次物理事件，供同一轨道上不同候选边集复用。"""
        indexed: dict[Edge, list[tuple[float, float | None]]] = defaultdict(list)
        for instant, changes in sorted(self.events.items()):
            for edge, rate in changes.items():
                indexed[edge].append((instant, rate))
        return dict(indexed)

    def subset(self, edges: tuple[Edge, ...]) -> LinkSchedule:
        """共享轨道与链路预算，独立从冷启动重放每种部署的双端分配与建链。"""
        result = copy(self)
        result.events = defaultdict(dict, {0.0: {}})
        result.__dict__.pop("edge_events", None)
        for edge in edges:
            for instant, rate in self.edge_events[edge]:
                result.events[instant][edge] = rate
        result.rates = {}
        result.ready = {}
        return result

    def _allocate(self, time_s: float) -> None:
        free = dict.fromkeys(self.coefficients, self.config.terminals_per_satellite)
        for edge in list(self.ready):
            if not self.rates.get(edge):
                del self.ready[edge]
                continue
            for sat in edge:
                free[sat] -= 1
        pending = [
            edge
            for edge, rate in self.rates.items()
            if rate and edge not in self.ready and free[edge[0]] and free[edge[1]]
        ]
        if not pending:
            return
        angle = math.tau * time_s / self.period_s
        positions = {sat: _position(coeff, angle) for sat, coeff in self.coefficients.items()}

        def priority(edge: Edge) -> tuple[float, Edge]:
            distance = math.dist(positions[edge[0]], positions[edge[1]])
            return round(distance, 6), edge

        for edge in sorted(pending, key=priority):
            first, second = edge
            if free[first] and free[second]:
                self.ready[edge] = time_s + self.config.acquisition_s
                free[first] -= 1
                free[second] -= 1

    def intervals(self, end_s: float) -> Iterator[tuple[float, float]]:
        """按时间推进事件，在每个区间内保持 rates 与 ready，末尾包含查询时刻。"""
        times = sorted(self.events)
        for index, now in enumerate(times):
            for edge, rate in self.events[now].items():
                if rate is None:
                    self.rates.pop(edge, None)
                else:
                    self.rates[edge] = rate
            self._allocate(now)
            stop = times[index + 1] if index + 1 < len(times) else end_s
            for captured in sorted({t for t in self.ready.values() if now < t < stop}):
                yield now, captured
                now = captured
            yield now, stop

    def snapshot(self, links: list[dict[str, Any]], time_s: float) -> None:
        """叠加时刻 t 的终端和预算状态，传输时间为孤立载荷的快照估计。"""
        for _ in self.intervals(time_s):
            pass
        for link in links:
            link.update(rate_gbps=0.0, transfer_ms=None)
            if link["status"] != "available":
                continue
            edge = (link["a"], link["b"])
            rate = self.config.rate_cap_gbps
            if self.waveforms:
                budget = _optical_budget(self.waveforms, link["distance_km"] * 1000, rate)
                link["optical_budget"] = budget
                rate = budget["rate_gbps"]
            if not rate:
                link["status"] = "below_sensitivity"
            elif edge not in self.ready:
                link["status"] = "terminal_busy"
            elif self.ready[edge] > time_s:
                link["status"] = "acquiring"
                link["ready_at_s"] = self.ready[edge]
            else:
                link["rate_gbps"] = rate
                link["transfer_ms"] = link["propagation_ms"] + 8 * self.config.payload_mb / rate
