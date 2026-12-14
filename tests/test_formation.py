"""编队相位、可用星间链路和图分解的回归。"""

from dataclasses import replace
import json
import math

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from fl_space.environment import CelestialBody
from fl_space.formation import FormationPlan, FormationSatellite, analyze_formation
from web.formation_routes import MAX_PLAN_BODY_BYTES, router


def test_default_plan_round_trip_normalizes_edges_and_recovers_known_core():
    plan = FormationPlan.default()
    data = json.loads(json.dumps(plan.to_dict()))
    data["links"] = [list(reversed(edge)) for edge in reversed(data["links"])]
    assert FormationPlan.from_dict(data) == plan

    result = analyze_formation(plan)
    assert all(link["status"] == "available" for link in result["links"])
    assert result["fidelity"] == "kepler"
    assert result["source"] == "assumption"
    assert result["graph"] == {
        "active_links": 6,
        "components": [[1, 2, 3, 4, 5, 6]],
        "core_numbers": {1: 2, 2: 2, 3: 2, 4: 1, 5: 1, 6: 1},
        "max_core": 2,
        "bridges": [[2, 4], [4, 5], [5, 6]],
        "articulation_points": [2, 4, 5],
        "diameter_hops": 4,
    }


@pytest.mark.parametrize(
    ("phase_deg", "distance_limit_km", "expected_status"),
    [
        (5, 3500, "available"),
        (5, 500, "out_of_range"),
        (180, 20_000, "earth_occluded"),
        (0, 500, "coincident"),
    ],
)
def test_only_available_links_enter_graph(phase_deg, distance_limit_km, expected_status):
    plan = replace(
        FormationPlan.default(),
        max_link_distance_km=distance_limit_km,
        planes=(0,),
        satellites=(FormationSatellite(1, 0, 0), FormationSatellite(2, 0, phase_deg)),
        links=((1, 2),),
    )
    result = analyze_formation(plan)
    link = result["links"][0]
    radius_km = CelestialBody.earth().radius_km + plan.altitude_km
    expected_distance_km = 2 * radius_km * math.sin(math.radians(phase_deg / 2))
    assert link["status"] == expected_status
    assert link["distance_km"] == pytest.approx(expected_distance_km)
    assert link["propagation_ms"] == pytest.approx(expected_distance_km / 299.792458)
    if expected_status == "available":
        assert result["graph"]["components"] == [[1, 2]]
        assert result["graph"]["diameter_hops"] == 1
    else:
        assert result["graph"]["components"] == [[1], [2]]
        assert result["graph"]["core_numbers"] == {1: 0, 2: 0}
        assert result["graph"]["diameter_hops"] is None


def test_propagation_changes_cross_plane_connectivity_at_requested_time():
    plan = replace(FormationPlan.default(), max_link_distance_km=2600, links=((1, 3),))
    first = analyze_formation(plan)
    later = analyze_formation(replace(plan, time_s=900))
    assert first["links"][0]["status"] == "available"
    assert later["links"][0]["status"] == "out_of_range"
    assert first["graph"]["components"][0] == [1, 3]
    assert later["graph"]["components"] == [[1], [2], [3], [4], [5], [6]]


@pytest.mark.parametrize(
    ("field", "invalid_value", "message"),
    [
        ("schema_version", True, "版本"),
        ("altitude_km", "550", "轨道高度"),
        ("time_s", math.nan, "观测时刻"),
        ("planes", [360], "升交点赤经"),
        ("planes", [0], "不存在的轨道面"),
        ("links", [[1, 2], [2, 1]], "链路重复"),
        ("links", [[1, 1]], "自身"),
        ("links", [[True, 2]], "编号"),
        ("links", [[1, 99]], "编号"),
    ],
)
def test_rejects_malformed_plan(field, invalid_value, message):
    plan = FormationPlan.default().to_dict()
    plan[field] = invalid_value
    with pytest.raises(ValueError, match=message):
        FormationPlan.from_dict(plan)


def test_api_analyzes_json_and_bounds_malformed_or_oversize_requests():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        default = client.get("/api/formation/default")
        assert default.status_code == 200
        plan = default.json()
        report = client.post("/api/formation/analyze", json=plan)
        assert report.status_code == 200
        assert report.json()["plan"] == plan
        assert report.json()["graph"]["core_numbers"]["2"] == 2

        malformed = client.post("/api/formation/analyze", content="[")
        assert malformed.status_code == 422
        invalid = client.post("/api/formation/analyze", json={**plan, "links": [[1, 1]]})
        assert invalid.status_code == 422
        assert "自身" in invalid.json()["detail"]
        oversized = client.post("/api/formation/analyze", content=b" " * (MAX_PLAN_BODY_BYTES + 1))
        assert oversized.status_code == 413
