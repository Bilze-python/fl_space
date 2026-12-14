"""编队三维快照、独立轨道面和整圈分析的回归。"""

from dataclasses import replace
import math

import pytest

from fl_space.formation import (
    FormationPlan,
    FormationSatellite,
    analyze_formation,
    analyze_formation_period,
)


def test_plane_inclinations_extend_legacy_json_without_changing_defaults():
    default = FormationPlan.default().to_dict()
    assert "plane_inclinations_deg" not in default
    assert FormationPlan.from_dict(default).inclination_for_plane(2) == 53
    updated = {**default, "plane_inclinations_deg": [0, 90, 120]}
    plan = FormationPlan.from_dict(updated)
    assert plan.to_dict() == updated
    assert [plan.inclination_for_plane(i) for i in range(3)] == [0, 90, 120]


@pytest.mark.parametrize("inclinations", [None, [53], [53, 90, 190], [53, 90, math.nan]])
def test_rejects_mismatched_or_invalid_plane_inclinations(inclinations):
    with pytest.raises(ValueError, match="倾角"):
        FormationPlan.from_dict(
            {**FormationPlan.default().to_dict(), "plane_inclinations_deg": inclinations}
        )


def test_scene_positions_and_ring_basis_share_snapshot_epoch():
    plan = replace(FormationPlan.default(), time_s=714.25, plane_inclinations_deg=(0, 90, 120))
    report = analyze_formation(plan)
    scene = report["scene"]
    assert scene["reference_frame"] == "ECEF"
    for sat in plan.satellites:
        plane = scene["planes"][sat.plane]
        phase = math.radians(sat.phase_deg) + math.tau * plan.time_s / scene["period_s"]
        axes = zip(plane["x_axis_ecef"], plane["y_axis_ecef"])
        position = [
            plane["radius_m"] * (x * math.cos(phase) + y * math.sin(phase)) for x, y in axes
        ]
        assert scene["positions_m"][sat.id] == pytest.approx(position, abs=1e-7)
    for link in report["links"]:
        assert link["distance_km"] == pytest.approx(
            math.dist(scene["positions_m"][link["a"]], scene["positions_m"][link["b"]]) / 1000
        )


def test_period_finds_unlinked_pole_conjunction_between_samples():
    plan = replace(
        FormationPlan.default(),
        inclination_deg=90,
        planes=(0, 10),
        satellites=(FormationSatellite(1, 0, 0), FormationSatellite(2, 1, 0)),
        links=(),
        time_s=10,
    )
    report = analyze_formation_period(plan)
    approach = report["closest_approach"]
    assert (approach["a"], approach["b"]) == (1, 2)
    assert approach["distance_km"] < 1e-8
    assert approach["time_s"] == pytest.approx(report["duration_s"] / 4)
    assert min(abs(sample["time_s"] - approach["time_s"]) for sample in report["samples"]) > 1
    assert report["close_pairs"] == [approach]
    assert report["links"] == []
    assert report["graph"] == {"connected_duration_s": 0, "min_max_core": 0, "max_components": 2}


def test_coplanar_bridge_remains_available_over_full_period():
    plan = replace(
        FormationPlan.default(),
        inclination_deg=120,
        planes=(0,),
        satellites=(FormationSatellite(1, 0, 90), FormationSatellite(2, 0, 95)),
        links=((1, 2),),
        time_s=311.6,
    )
    report = analyze_formation_period(plan, minimum_separation_km=4)
    duration_s = report["duration_s"]
    assert report["start_s"] == plan.time_s
    assert report["samples"][0]["time_s"] == pytest.approx(plan.time_s + report["step_s"] / 2)
    assert report["graph"]["connected_duration_s"] == pytest.approx(duration_s)
    assert report["graph"]["max_components"] == report["graph"]["min_max_core"] == 1
    assert report["links"][0]["available_duration_s"] == pytest.approx(duration_s)
    assert report["links"][0]["bridge_duration_s"] == pytest.approx(duration_s)
    assert report["close_pairs"] == []
    assert report["closest_approach"]["distance_km"] == pytest.approx(
        analyze_formation(plan)["links"][0]["distance_km"]
    )


def test_period_topology_matches_snapshots_and_rotating_link_has_mixed_availability():
    plan = replace(FormationPlan.default(), max_link_distance_km=2600, links=((1, 3),), time_s=122)
    report = analyze_formation_period(plan)
    link = report["links"][0]
    assert 0 < link["available_duration_s"] < report["duration_s"]
    assert link["bridge_duration_s"] == link["available_duration_s"]
    for sample in report["samples"]:
        snapshot = analyze_formation(replace(plan, time_s=sample["time_s"]))["graph"]
        assert sample["active_links"] == snapshot["active_links"]
        assert sample["components"] == len(snapshot["components"])
        assert sample["max_core"] == snapshot["max_core"]


@pytest.mark.parametrize("threshold", [True, -1, math.inf, 20_001])
def test_rejects_invalid_separation_threshold(threshold):
    with pytest.raises(ValueError, match="最小间距阈值"):
        analyze_formation_period(FormationPlan.default(), threshold)
