"""在仿真的建链区间内，按已知接触计划预约多跳整消息传输。

一条无向边按半双工串行使用，保留至最后一比特到达。中继收到完整消息后
才能发送。允许等待、跨相邻速率段，不允许拼接相互断开的窗口。
"""

from __future__ import annotations

from bisect import insort
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
import heapq
from itertools import count
import math
from typing import Any

from fl_space.communication import (
    FlowMessage,
    GeometrySample,
    PacketNetworkResult,
    orbit_position_provider,
)
from fl_space.communication.rf_channel import LIGHT_SPEED_MPS
from fl_space.environment import CelestialBody

from .analysis import _satellite_orbits, analyze_formation_period
from .models import FormationPlan, _number
from .network import Edge

Window = tuple[float, float, float]
Calendar = dict[Edge, list[tuple[float, float]]]


@dataclass(frozen=True)
class _Hop:
    edge: Edge
    start: float
    sent: float
    arrival: float


def _gaps(
    reserved: list[tuple[float, float]], start: float, stop: float
) -> Iterator[tuple[float, float]]:
    """扣除已预约区间，保留较早的可插入空隙。"""
    for busy_start, busy_stop in reserved:
        if busy_start >= stop:
            break
        if start < busy_start:
            yield start, busy_start
        start = max(start, busy_stop)
    if start < stop:
        yield start, stop


class OpticalNetwork:
    """单圈、确定性、接触计划已知的星间业务网络，与分组网络共用交付事件接口。"""

    def __init__(
        self, plan: FormationPlan, relay_s: float = 0.0, *, failed_edge: Edge | None = None
    ):
        if plan.communication is None:
            raise ValueError("星间传输需要通信模型")
        _number(relay_s, "中继处理时长（s）", 0, 3600)
        self.relay_s = relay_s
        if failed_edge is not None and failed_edge not in plan.links:
            raise ValueError("故障边必须属于当前部署")
        self.failed_edge = failed_edge
        self.period = analyze_formation_period(replace(plan, time_s=0))
        self.duration_s = self.period["duration_s"]
        self.positions = {
            sat: orbit_position_provider(orbit)
            for sat, orbit in _satellite_orbits(plan, CelestialBody.earth()).items()
        }
        self.ids = {f"sat-{sat}": sat for sat in self.positions}
        self.adjacent: dict[int, list[tuple[int, Edge]]] = {sat: [] for sat in self.positions}
        self.windows: dict[Edge, list[Window]] = {}
        for link in self.period["links"]:
            a, b = link["a"], link["b"]
            edge = (a, b)
            self.adjacent[a].append((b, edge))
            self.adjacent[b].append((a, edge))
            self.windows[edge] = [
                (part["start_s"], part["end_s"], part["rate_gbps"] * 1e9)
                for part in link["rate_intervals"]
            ]

    def _next_hop(
        self, edge: Edge, ready: float, stop: float, bits: int, calendar: Calendar
    ) -> _Hop | None:
        windows = self.windows[edge]
        for left, right in _gaps(calendar[edge], ready, stop):
            end = -1.0
            remaining = bits
            for i, (start, finish, bps) in enumerate(windows):
                if finish <= left:
                    continue
                if start >= right:
                    break
                begin = max(start, left)
                if begin != end:
                    # 新窗口内重新尝试发送完整消息，之前的短窗口不预订、不发射。
                    first = begin
                    remaining = bits
                end = min(finish, right)
                sent = begin + remaining / bps
                if sent > end:
                    remaining -= (end - begin) * bps
                    continue
                a, b = edge
                distance_m = math.dist(self.positions[a](sent), self.positions[b](sent))
                arrival = sent + distance_m / LIGHT_SPEED_MPS
                # 接收端也要保持指向到最后一个比特到达。
                while end < arrival and end < right and i + 1 < len(windows):
                    i += 1
                    if windows[i][0] != end:
                        break
                    end = min(windows[i][1], right)
                if arrival <= end:
                    return _Hop(edge, first, sent, arrival)
                # 跳过本段剩余的连续区间，下一次尝试必须重新计量。
                end = -1.0
        return None

    def _route(
        self,
        source: int,
        target: int,
        now: float,
        deadline: float,
        bits: int,
        calendar: Calendar,
        failed: Edge | None,
    ) -> list[_Hop] | None:
        """沿时间向前搜索最早到达路径，固定已有预约，等时按节点编号打破并列。"""
        best = {source: now}
        queue = [(now, source)]
        paths: dict[int, list[_Hop]] = {source: []}
        while queue:
            arrival, node = heapq.heappop(queue)
            if node == target:
                return paths[node]
            if arrival != best[node]:
                continue
            ready = arrival + (0 if node == source else self.relay_s)
            for other, edge in self.adjacent[node]:
                if edge == failed or best.get(other, math.inf) <= ready:
                    continue
                hop = self._next_hop(edge, ready, deadline, bits, calendar)
                if hop and hop.arrival < best.get(other, math.inf):
                    best[other] = hop.arrival
                    paths[other] = [*paths[node], hop]
                    heapq.heappush(queue, (hop.arrival, other))
        return None

    def run(
        self,
        messages: Sequence[FlowMessage],
        geometry: Mapping[str, Sequence[GeometrySample]],
        until_s: float,
        *,
        application_times_s: Sequence[float] = (),
        on_application_event: Callable[[str, float, str | None], Sequence[FlowMessage]]
        | None = None,
        failed_edge: Edge | None = None,
    ) -> PacketNetworkResult:
        """按到达次序整路预订，失败时不占用链路。故障边屏蔽一整圈，不重分终端。"""
        if geometry:
            raise ValueError("星间网络使用编队自身的窗口，不能同时传入其他几何序列")
        _number(until_s, "模拟时长（s）", 0, self.duration_s)
        if not until_s or (application_times_s and on_application_event is None):
            raise ValueError("需要正的模拟时长，应用时钟必须绑定回调")
        if failed_edge is None:
            failed_edge = self.failed_edge
        elif self.failed_edge is not None and failed_edge != self.failed_edge:
            raise ValueError("单链路故障实验不能叠加多条故障边")
        if failed_edge is not None and failed_edge not in self.windows:
            raise ValueError("故障边必须属于当前部署")
        calendar: Calendar = {edge: [] for edge in self.windows}
        events: list[dict[str, Any]] = []
        output: dict[str, dict[str, Any]] = {}
        agenda = []
        order = count()
        delivered = transmitted = 0
        previous = -1.0
        for t in application_times_s:
            _number(t, "应用时钟（s）", 0, until_s)
            if t <= previous:
                raise ValueError("应用时钟必须严格递增")
            previous = t
            heapq.heappush(agenda, (t, 1, next(order), None))

        def submit(items: Sequence[FlowMessage], now: float) -> None:
            for item in items:
                msg = item.message
                key = msg.message_id
                if item.sender_id not in self.ids or item.receiver_id not in self.ids:
                    raise ValueError("业务端点必须是编队内的 sat-编号")
                if not isinstance(key, str) or key in output:
                    raise ValueError("消息 ID 必须是唯一字符串")
                if msg.created_s < now or msg.created_s > until_s:
                    raise ValueError("提交时刻超过模拟区间或早于当前时钟")
                if msg.deadline_s is None or msg.deadline_s > until_s:
                    raise ValueError("必须指定模拟区间内的接收期限")
                output[key] = {
                    "flow_id": item.flow_id,
                    "status": "pending",
                    "arrival_s": None,
                    "delivered_bytes": 0,
                    "path": [],
                }
                heapq.heappush(agenda, (msg.created_s, 2, next(order), item))

        submit(messages, 0)
        while agenda:
            now, priority, _, item = heapq.heappop(agenda)
            if priority == 1:
                assert on_application_event is not None
                submit(on_application_event("clock", now, None), now)
                continue
            msg = item.message
            key = msg.message_id
            result = output[key]
            if priority == 0:
                result.update(status="delivered", arrival_s=now, delivered_bytes=msg.size_bytes)
                delivered += msg.size_bytes
                events.append(
                    {"kind": "delivered", "time_s": now, "message_id": key, "bytes": msg.size_bytes}
                )
                if on_application_event:
                    submit(on_application_event("delivered", now, key), now)
                continue
            node = self.ids[item.sender_id]
            route = self._route(
                node,
                self.ids[item.receiver_id],
                now,
                msg.deadline_s,
                msg.size_bytes * 8,
                calendar,
                failed_edge,
            )
            if not route:
                result["status"] = "no_route_before_deadline"
                events.append({"kind": "rejected", "time_s": now, "message_id": key})
                continue
            result["path"] = [node]
            for hop in route:
                insort(calendar[hop.edge], (hop.start, hop.arrival))
                a, b = hop.edge
                other = a if b == node else b
                events.append(
                    {
                        "kind": "hop",
                        "message_id": key,
                        "source": node,
                        "target": other,
                        "time_s": hop.start,
                        "sent_s": hop.sent,
                        "arrival_s": hop.arrival,
                        "bytes": msg.size_bytes,
                    }
                )
                transmitted += msg.size_bytes
                result["path"].append(other)
                node = other
            heapq.heappush(agenda, (route[-1].arrival, 0, next(order), item))
        events.sort(key=lambda e: e["time_s"])
        return PacketNetworkResult(
            output,
            events,
            {
                "observed_until_s": until_s,
                "unique_delivered_bytes": delivered,
                "hop_payload_bytes": transmitted,
                "goodput_bps": delivered * 8 / until_s,
                "failed_edge": list(failed_edge) if failed_edge else None,
                "backend": "optical_contact_reservation_v1",
                "relay_s": self.relay_s,
            },
        )
