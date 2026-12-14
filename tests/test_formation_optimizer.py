"""用原始整圈窗口和独立的删边、删点、割容量计算复核动态优化。"""

from dataclasses import replace
from itertools import combinations
import json
import math
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from fl_space.formation import (
    FormationPlan,
    FormationSatellite,
    TopologySettings,
    analyze_formation_period,
    example_plan,
    optimize_formation,
)
from web.formation_routes import MAX_PLAN_BODY_BYTES, router


@pytest.fixture
def six():
    path = Path(__file__).resolve().parents[1] / "web/assets/formation-bridge.json"
    return FormationPlan.from_dict(json.loads(path.read_text(encoding="utf-8"))["plan"])


def _connected(nodes, edges):
    seen = {min(nodes)}
    while True:
        size = len(seen)
        for a, b in edges:
            if a in seen or b in seen:
                seen.update((a, b))
        if len(seen) == size:
            return seen == nodes


def _min_cut(nodes, capacities, source, target):
    others = nodes - {source, target}
    best = math.inf
    for k in range(len(others) + 1):
        for group in combinations(others, k):
            left = {source, *group}
            best = min(
                best, sum(v for (a, b), v in capacities.items() if (a in left) != (b in left))
            )
    return best


def _check_failures(plan, scenario, source, target):
    """按原始链路可用区间枚举任一链路和任一卫星失效后的图。"""
    deployed = replace(plan, links=scenario["links"], time_s=0)
    period = analyze_formation_period(deployed)
    duration = period["duration_s"]
    nodes = {sat.id for sat in plan.satellites}
    windows = {(link["a"], link["b"]): link["rate_intervals"] for link in period["links"]}
    boundaries = {0, duration}
    for intervals in windows.values():
        for win in intervals:
            boundaries.update((win["start_s"], win["end_s"]))
    per_edge = dict.fromkeys(windows, 0.0)
    per_flow = dict.fromkeys(windows, 0.0)
    per_node = dict.fromkeys(nodes, 0.0)
    safe = node_safe = normal_flow = 0.0
    times = sorted(boundaries)
    for t, end in zip(times, times[1:]):
        active = {
            edge: w["rate_gbps"]
            for edge, intervals in windows.items()
            for w in intervals
            if w["start_s"] <= t < w["end_s"]
        }
        weight = (end - t) / duration
        normal_flow += weight * _min_cut(nodes, active, source, target)
        connected = _connected(nodes, active)
        secure = node_secure = connected
        for edge in windows:
            remaining = {e: v for e, v in active.items() if e != edge}
            ok = _connected(nodes, remaining)
            secure = secure and ok
            per_edge[edge] += weight * ok
            per_flow[edge] += weight * _min_cut(nodes, remaining, source, target)
        for node in nodes:
            ok = connected and _connected(nodes - {node}, [e for e in active if node not in e])
            node_secure = node_secure and ok
            per_node[node] += weight * ok
        safe += weight * secure
        node_safe += weight * node_secure
    m = scenario["metrics"]
    assert m["connected_fraction"] == pytest.approx(
        period["graph"]["connected_duration_s"] / duration
    )
    assert m["redundant_fraction"] == pytest.approx(safe)
    assert m["node_redundant_fraction"] == pytest.approx(node_safe)
    intervals = scenario["redundancy_intervals"]
    assert intervals[0]["start_s"] == 0 and intervals[-1]["end_s"] == duration
    for left, right in zip(intervals, intervals[1:]):
        assert left["end_s"] == right["start_s"] and left["state"] != right["state"]
    assert sum(
        (w["end_s"] - w["start_s"]) / duration for w in intervals if w["state"] == "protected"
    ) == pytest.approx(safe)
    assert m["throughput_gbps"] == pytest.approx(normal_flow)
    assert m["worst_failure_fraction"] == pytest.approx(min(per_edge.values()))
    assert m["bridge_seconds"] == pytest.approx(
        sum(link["bridge_duration_s"] for link in period["links"])
    )
    assert m["terminal_seconds"] == pytest.approx(
        2
        * sum(
            link["available_duration_s"] + link["acquisition_duration_s"]
            for link in period["links"]
        )
    )
    assert 0 <= m["terminal_fraction"] <= 1
    assert len(scenario["failures"]) == len(windows)
    for fault in scenario["failures"]:
        edge = (fault["a"], fault["b"])
        assert fault["connected_fraction"] == pytest.approx(per_edge[edge])
        assert fault["throughput_gbps"] == pytest.approx(per_flow[edge])
    for fault in scenario["node_failures"]:
        assert fault["connected_fraction"] == pytest.approx(per_node[fault["satellite"]])


def test_six_satellite_optimum_and_time_varying_alternatives(six):
    original = six.to_dict()
    result = optimize_formation(six)
    assert original == six.to_dict()
    assert result["search"]["candidate_count"] == 10
    assert result["search"]["evaluated"] == sum(math.comb(10, k) for k in (5, 6))
    assert result["search"]["exact"]
    assert result["search"]["feasible"] == 75
    assert result["search"]["pareto_count"] == len(result["pareto"]) == 4
    assert result["recommendation"] == result["pareto"][0]
    # 两个终端限制下，任何满足单边容错的六星连通图必为环。
    best = result["recommendation"]
    fraction = 1 - 2 / result["duration_s"]
    assert best["metrics"]["redundant_fraction"] == pytest.approx(fraction)
    assert best["metrics"]["terminal_fraction"] == 1
    assert best["metrics"]["bridge_seconds"] == 0
    assert best["metrics"]["throughput_gbps"] == pytest.approx(272 * fraction)
    assert result["baseline"]["metrics"]["redundant_fraction"] == 0
    assert any(0 < s["metrics"]["redundant_fraction"] < 0.9 for s in result["pareto"])
    for scenario in [result["baseline"], *result["pareto"]]:
        _check_failures(six, scenario, 1, 6)


def test_constraints_and_lexicographic_choice(six):
    eco = optimize_formation(six, {"objective": "economy"})
    assert eco["recommendation"] == eco["baseline"]
    assert eco["recommendation"]["metrics"]["terminal_fraction"] == pytest.approx(5 / 6)
    limited = optimize_formation(six, {"objective": "economy", "min_redundancy": 0.95})
    assert len(limited["pareto"]) == 1
    assert len(limited["recommendation"]["links"]) == 6
    fixed = optimize_formation(six, {"candidate_scope": "configured"})
    assert fixed["recommendation"] == fixed["baseline"]
    for option in (
        {"candidate_scope": "configured", "min_redundancy": 0.01},
        {"max_links": 4},
        {"min_redundancy": 1},
        {"min_redundancy": 0.1, "max_links": 5},
    ):
        report = optimize_formation(six, option)
        assert report["search"]["exact"] and report["search"]["reason"]
        assert report["recommendation"] is None and not report["pareto"]


def test_port_limit_cannot_be_bypassed_and_no_spare_ports_on_fault(six):
    busy = replace(six, links=(*six.links, (1, 2)))
    baseline = optimize_formation(busy)["baseline"]
    assert baseline["metrics"]["connected_fraction"] == 0
    _check_failures(busy, baseline, 1, 6)
    single = replace(six, communication=replace(six.communication, terminals_per_satellite=1))
    report = optimize_formation(single)
    assert report["recommendation"] is None
    assert report["search"]["method"] == "infeasibility_bound"
    assert report["search"]["evaluated"] == 0
    assert "10 个终端" in report["search"]["reason"]


def test_two_nodes_and_disjoint_physical_windows():
    plan = replace(
        example_plan("clockwork"),
        satellites=(FormationSatellite(10, 0, 0), FormationSatellite(20, 0, 5)),
        links=(),
    )
    best = optimize_formation(plan)["recommendation"]
    assert best["metrics"]["node_redundant_fraction"] is None
    assert best["metrics"]["redundant_fraction"] == 0
    assert best["metrics"]["throughput_gbps"] == 100
    assert best["failures"][0]["throughput_gbps"] == 0
    blocked = replace(plan, satellites=(plan.satellites[0], FormationSatellite(20, 0, 180)))
    assert optimize_formation(blocked)["recommendation"] is None


def test_directed_business_pair_does_not_change_physical_constraints(six):
    config = {"source": 2, "target": 4, "objective": "throughput", "max_links": 7}
    settings = TopologySettings.from_dict(config, six)
    assert TopologySettings.from_dict(settings.to_dict(), six) == settings
    result = optimize_formation(six, config)
    _check_failures(six, result["recommendation"], 2, 4)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == optimize_formation(FormationPlan.from_dict(result["plan"]), result["settings"])


@pytest.mark.parametrize(
    "bad",
    [
        {"source": True},
        {"target": 1},
        {"target": 40},
        {"max_links": 1.5},
        {"max_links": 16},
        {"min_redundancy": math.nan},
        {"min_redundancy": False},
        {"min_redundancy": 1.01},
        {"candidate_scope": "free"},
        {"objective": "max"},
        {"unknown": "bad"},
    ],
)
def test_reject_malformed_settings(six, bad):
    with pytest.raises(ValueError):
        optimize_formation(six, bad)


def test_api_constraints_and_result(six):
    app = FastAPI()
    app.include_router(router)
    path = "/api/formation/optimize"
    plan = six.to_dict()
    with TestClient(app) as client:
        response = client.post(path, json={"plan": plan})
        assert response.status_code == 200
        assert response.json() == optimize_formation(six)
        for invalid in (
            {},
            {"plan": FormationPlan.default().to_dict()},
            {"plan": plan, "settings": {"target": 99}},
            {"plan": plan, "settings": None},
            {"plan": plan, "extra": 1},
        ):
            assert client.post(path, json=invalid).status_code == 422
        assert client.post(path, content=b"x" * (MAX_PLAN_BODY_BYTES + 1)).status_code == 413
