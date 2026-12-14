"""用独立穷举最小割与删边检查校验星间有效图的流量和桥。"""

from dataclasses import replace
from itertools import combinations
import math
import random

import pytest

from fl_space.formation import analyze_formation, example_plan
from fl_space.formation.flow import flow_with_usage, graph_state, graph_with_failures, max_flow_gbps


def _min_cut(nodes, capacity, source, target):
    """枚举包含源而不含宿的点集，每条跨割无向边仅计容量一次。"""
    rest = [node for node in nodes if node not in (source, target)]
    best = math.inf
    for mask in range(1 << len(rest)):
        left = {source, *(node for i, node in enumerate(rest) if mask & (1 << i))}
        cut = math.fsum(
            rate
            for (first, second), rate in capacity.items()
            if (first in left) != (second in left)
        )
        best = min(best, cut)
    return best


def _component_count(nodes, edges):
    groups = {node: node for node in nodes}
    for first, second in edges:
        old, new = groups[first], groups[second]
        for node in nodes:
            if groups[node] == old:
                groups[node] = new
    return len(set(groups.values()))


def test_all_four_node_topologies_including_isolates_and_empty_graph():
    nodes = (2, 9, 17, 180)
    edges = list(combinations(nodes, 2))
    for mask in range(1 << len(edges)):
        capacity = {edge: (i + 1) / 10 for i, edge in enumerate(edges) if mask & (1 << i)}
        count = _component_count(nodes, capacity)
        expected_bridges = tuple(
            edge for edge in capacity if _component_count(nodes, set(capacity) - {edge}) > count
        )
        cuts = tuple(
            failed
            for failed in nodes
            if _component_count(
                set(nodes) - {failed}, [edge for edge in capacity if failed not in edge]
            )
            > count
        )
        for source, target in edges:
            expected = _min_cut(nodes, capacity, source, target)
            connected, bridges, flow = graph_state(nodes, capacity, source, target)
            assert connected == (count == 1)
            assert bridges == expected_bridges
            assert flow == pytest.approx(expected)
            assert max_flow_gbps(nodes, capacity, target, source) == pytest.approx(expected)
            state = graph_with_failures(nodes, capacity, target, source)
            assert state[:2] == (connected, bridges)
            assert state[2] == pytest.approx(expected)
            assert state[3] == cuts
            for failed in capacity:
                surviving = capacity.copy()
                del surviving[failed]
                loss = expected - _min_cut(nodes, surviving, source, target)
                assert state[4].get(failed, 0) == pytest.approx(loss)


def test_nontrivial_networks_reach_min_cut_even_after_single_edge_removal():
    rng = random.Random(20261214)
    nodes = tuple(range(1, 9))
    for _ in range(24):
        capacity = {
            edge: rng.choice((0.001, 0.01, 13.7, 100.0, 136.0, 400.0))
            for edge in combinations(nodes, 2)
            if rng.random() < 0.45
        }
        source, target = rng.sample(nodes, 2)
        original = capacity.copy()
        value, used = flow_with_usage(nodes, capacity, source, target)
        state = graph_with_failures(nodes, capacity, source, target)
        assert state[:3] == graph_state(nodes, capacity, source, target)
        losses = state[4]
        assert losses.keys() <= used
        assert capacity == original
        assert value == pytest.approx(_min_cut(nodes, capacity, source, target))
        assert used <= capacity.keys()
        support = {edge: capacity[edge] for edge in used}
        assert _min_cut(nodes, support, source, target) == pytest.approx(value)
        for failed in capacity:
            surviving = capacity.copy()
            del surviving[failed]
            expected = _min_cut(nodes, surviving, source, target)
            if failed not in used:
                assert expected == pytest.approx(value)
            assert max_flow_gbps(nodes, surviving, source, target) == pytest.approx(expected)
            assert value - losses.get(failed, 0) == pytest.approx(expected)


def test_net_usage_cancels_an_earlier_path_and_preserves_reverse_flow():
    nodes = (1, 2, 3, 4, 5, 6)
    # 首条最短路 1-2-4-6 的 2-4 后来由残量路 1-3-4-2-5-6 抵消。
    capacity = dict.fromkeys([(1, 2), (1, 3), (2, 4), (2, 5), (3, 4), (4, 6), (5, 6)], 1)
    support = frozenset(capacity) - {(2, 4)}
    assert flow_with_usage(nodes, capacity, 1, 6) == (2, support)
    assert flow_with_usage(nodes, dict(reversed(capacity.items())), 6, 1) == (2, support)
    assert flow_with_usage(nodes, {(2, 3): 1}, 2, 6) == (0, frozenset())


def test_partial_rerouting_with_long_detour_and_fractional_rates():
    nodes = (1, 2, 3, 4, 5, 6)
    capacity = {
        (1, 2): 100.0,
        (2, 3): 100.0,
        (3, 6): 100.0,
        (2, 4): 100.0,
        (4, 5): 100.0,
        (3, 5): 99.999,
    }
    # 反向穿过 3→2 的旧流在失效后可由 3→5→4→2 分担 99.999 Gb/s。
    connected, bridges, value, cuts, losses = graph_with_failures(nodes, capacity, 6, 1)
    assert connected and bridges == ((1, 2), (3, 6)) and value == 100
    assert cuts == (2, 3)
    assert losses == pytest.approx({(1, 2): 100.0, (3, 6): 100.0, (2, 3): 0.001})
    assert graph_with_failures(nodes, dict(reversed(capacity.items())), 6, 1)[4] == losses


def test_dense_fully_saturated_source_and_target_cuts():
    nodes = tuple(range(1, 33))
    capacity = dict.fromkeys(combinations(nodes, 2), 0.001)
    connected, bridges, value, cuts, losses = graph_with_failures(nodes, capacity, 32, 1)
    assert connected and not bridges and not cuts
    assert value == pytest.approx(0.031)
    assert losses == {edge: 0.001 for edge in capacity if 1 in edge or 32 in edge}


@pytest.mark.parametrize(("profile", "rate"), [("astermind", 400), ("clockwork", 100)])
def test_orbital_ring_capacity_before_and_after_one_failure(profile, rate):
    plan = example_plan(profile)
    nodes = tuple(sat.id for sat in plan.satellites)
    source, target = nodes[0], nodes[len(nodes) // 2]
    snapshot = analyze_formation(plan)
    capacity = {
        (edge["a"], edge["b"]): edge["rate_gbps"]
        for edge in snapshot["links"]
        if edge["status"] == "available"
    }
    assert graph_state(nodes, capacity, source, target) == (True, (), 2 * rate)
    del capacity[1, 2]
    assert graph_state(nodes, capacity, source, target) == (True, tuple(sorted(capacity)), rate)
    if profile == "astermind":
        cold = analyze_formation(replace(plan, time_s=0))
        assert all(link["status"] == "acquiring" for link in cold["links"])
        assert graph_state(nodes, {}, source, target) == (False, (), 0)


@pytest.mark.parametrize(
    ("capacity", "source", "target"),
    [
        ({}, 1, 1),
        ({}, 1, 3),
        ({(2, 1): 1}, 1, 2),
        ({(2, 2): 1}, 1, 2),
        ({(1, 3): 1}, 1, 2),
        ({(1, 2): 0}, 1, 2),
        ({(1, 2): -5}, 1, 2),
        ({(1, 2): math.inf}, 1, 2),
        ({(1, 2): math.nan}, 1, 2),
        ({(1, 2): True}, 1, 2),
    ],
)
def test_reject_invalid_active_graph(capacity, source, target):
    with pytest.raises(ValueError):
        graph_state((1, 2), capacity, source, target)
