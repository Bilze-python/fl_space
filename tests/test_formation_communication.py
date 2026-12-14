"""论文参数编队预设、双端建链、事件积分与跨入口复算。"""

from dataclasses import replace
import json
import math
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from fl_space.cli import main
from fl_space.communication import OpticalTerminal
from fl_space.environment import CelestialBody
from fl_space.formation import (
    FormationPlan,
    FormationSatellite,
    analyze_formation,
    analyze_formation_period,
    example_plan,
)
from web.formation_routes import router


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "other"),
        ("rate_cap_gbps", math.nan),
        ("terminals_per_satellite", True),
        ("terminals_per_satellite", 0),
        ("acquisition_s", -1),
        ("payload_mb", 0),
        ("pointing_error_urad", 3),
        ("symbol_rate_mode", "adaptive"),
        ("symbol_rate_mode", "other"),
        ("unknown", 1),
    ],
)
def test_fixed_profile_rejects_ambiguous_inputs(field, value):
    data = example_plan("clockwork").to_dict()
    data["communication"][field] = value
    with pytest.raises(ValueError):
        FormationPlan.from_dict(data)


def test_configuration_hash_survives_browser_round_trip_and_tracks_overrides():
    plan = example_plan("astermind")
    data = json.loads(json.dumps(plan.to_dict()))
    data["satellites"].reverse()
    data["communication"]["pointing_error_urad"] = 0
    record = analyze_formation(plan)["reproducibility"]
    assert record == analyze_formation(FormationPlan.from_dict(data))["reproducibility"]
    assert record["overrides"] == {}
    data["communication"]["payload_mb"] = 16
    updated = analyze_formation(FormationPlan.from_dict(data))["reproducibility"]
    assert updated["overrides"] == {"payload_mb": 16}
    assert updated["config_sha256"] != record["config_sha256"]
    assert (
        analyze_formation_period(plan, 2)["reproducibility"]
        != analyze_formation_period(plan, 1)["reproducibility"]
    )


def test_cold_start_counted_exactly_once_and_not_restarted_at_report_epoch():
    plan = example_plan("astermind")
    before = analyze_formation(replace(plan, time_s=1.999))
    assert before["graph"]["active_links"] == 0
    for link in before["links"]:
        assert link["status"] == "acquiring"
        assert link["ready_at_s"] == 2
        assert link["transfer_ms"] is None
    ready = analyze_formation(replace(plan, time_s=2))
    assert ready["graph"]["active_links"] == 4
    assert ready["graph"]["max_core"] == 2
    first, closing = ready["links"][:2]
    assert first["optical_budget"]["physical_rate_gbps"] == 816
    assert first["rate_gbps"] == 400
    assert first["distance_km"] == pytest.approx(1)
    assert closing["distance_km"] == pytest.approx(3)
    assert first["transfer_ms"] == pytest.approx(1 / 299.792458 + 64 / 400)
    for epoch, lost, acquisitions in [(0, 2, 4), (0.25, 1.75, 0), (5, 0, 0)]:
        result = analyze_formation_period(replace(plan, time_s=epoch))
        duration = result["duration_s"]
        assert result["integration"] == "link_events"
        assert result["graph"]["connected_duration_s"] == pytest.approx(duration - lost)
        summary = result["communication_summary"]
        assert summary["acquisition_count"] == acquisitions
        assert summary["geometric_connected_duration_s"] == pytest.approx(duration)
        assert summary["capacity_gb"] == pytest.approx((duration - lost) * 4 * 400 / 8)


def test_dual_ended_terminal_limit_and_power_loss_each_exclude_edges():
    plan = example_plan("astermind")
    one = replace(plan, communication=replace(plan.communication, terminals_per_satellite=1))
    snapshot = analyze_formation(one)
    assert snapshot["graph"]["components"] == [[1, 2], [3, 4]]
    assert [edge["status"] for edge in snapshot["links"]].count("terminal_busy") == 2
    period = analyze_formation_period(one)
    assert sum(edge["terminal_busy_duration_s"] for edge in period["links"]) == pytest.approx(
        2 * period["duration_s"]
    )
    dark = replace(plan, communication=replace(plan.communication, pointing_error_urad=100))
    assert all(link["status"] == "below_sensitivity" for link in analyze_formation(dark)["links"])
    result = analyze_formation_period(dark)
    assert result["communication_summary"]["capacity_gb"] == 0
    assert all(
        link["below_sensitivity_duration_s"] == pytest.approx(result["duration_s"])
        for link in result["links"]
    )


def test_cross_plane_reacquisition_and_bridge_accounting_match_snapshots():
    plan = replace(
        FormationPlan.default(),
        communication=replace(example_plan("clockwork").communication, acquisition_s=2),
        links=((1, 3),),
        max_link_distance_km=2600,
    )
    report = analyze_formation_period(plan)
    edge = report["links"][0]
    assert report["communication_summary"]["acquisition_count"] == 3
    assert edge["acquisition_duration_s"] == 6
    assert 0 < edge["geometry_duration_s"] < report["duration_s"]
    assert edge["geometry_duration_s"] == pytest.approx(edge["available_duration_s"] + 6)
    assert edge["bridge_duration_s"] == edge["available_duration_s"]
    assert edge["capacity_gb"] == pytest.approx(edge["available_duration_s"] * 100 / 8)
    assert len(report["samples"]) == 144
    for sample in report["samples"]:
        snapshot = analyze_formation(replace(plan, time_s=sample["time_s"]))
        assert sample["active_links"] == snapshot["graph"]["active_links"]


@pytest.mark.parametrize("profile", ["clockwork", "astermind"])
def test_polar_conjunction_does_not_invalidate_entire_window(profile):
    plan = replace(
        example_plan(profile),
        inclination_deg=90,
        planes=(0, 5),
        satellites=(FormationSatellite(1, 0, 0), FormationSatellite(2, 1, 0)),
        links=((1, 2),),
    )
    result = analyze_formation_period(plan)
    assert result["links"][0]["available_duration_s"] == pytest.approx(result["duration_s"])
    assert analyze_formation(plan)["graph"]["active_links"] == 1
    at_pole = analyze_formation(replace(plan, time_s=result["duration_s"] / 4))
    assert at_pole["links"][0]["status"] == "coincident"
    identical = replace(plan, planes=(0, 0))
    assert analyze_formation_period(identical)["links"][0]["geometry_duration_s"] == 0


def test_constant_chord_at_range_limit_remains_visible():
    angle = math.degrees(2 * math.asin(1 / (2 * (CelestialBody.earth().radius_km + 550))))
    plan = replace(
        example_plan("clockwork"),
        altitude_km=550,
        inclination_deg=53,
        satellites=(FormationSatellite(1, 0, 140), FormationSatellite(2, 0, 140 + angle)),
        max_link_distance_km=1,
        links=((1, 2),),
    )
    period = analyze_formation_period(plan)
    assert period["graph"]["connected_duration_s"] == pytest.approx(period["duration_s"])
    assert period["close_pairs"][0]["time_s"] == plan.time_s
    for time_s in (0, 5, 110, 5000):
        assert analyze_formation(replace(plan, time_s=time_s))["graph"]["active_links"] == 1


def test_grazing_polar_window_survives_even_when_no_timeline_sample_hits_it():
    # 两星弦的中点在极区短暂越过扁球地平线，两个窗口均落在绘图样本之间。
    half_angle = 23.296024994912074
    plan = replace(
        example_plan("clockwork"),
        altitude_km=550,
        inclination_deg=90,
        time_s=0,
        max_link_distance_km=20_000,
        satellites=(
            FormationSatellite(1, 0, 90 - half_angle),
            FormationSatellite(2, 0, 90 + half_angle),
        ),
        links=((1, 2),),
    )
    report = analyze_formation_period(plan)
    assert not any(sample["active_links"] for sample in report["samples"])
    assert analyze_formation(plan)["graph"]["active_links"] == 1
    assert analyze_formation(replace(plan, time_s=20))["links"][0]["status"] == "earth_occluded"
    # 独立地以瞬时视线二分搜索极点至第一个遮挡时刻，每圈两段对称窗口。
    low, high = 0.0, 20.0
    for _ in range(32):
        middle = (low + high) / 2
        geometric = replace(plan, time_s=middle, communication=None)
        if analyze_formation(geometric)["graph"]["active_links"]:
            low = middle
        else:
            high = middle
    assert report["graph"]["connected_duration_s"] == pytest.approx(low * 4, abs=3e-6)
    segments = report["communication_summary"]["connectivity_intervals"]
    assert [item["connected"] for item in segments] == [True, False, True, False, True]
    assert segments[0]["start_s"] == 0
    assert segments[-1]["end_s"] == report["duration_s"]
    assert all(a["end_s"] == b["start_s"] for a, b in zip(segments, segments[1:]))


def test_adaptive_waveform_events_follow_distance_without_restarting_acquisition():
    base = example_plan("astermind")
    # 两轨道面同一升交点，星间距为 D |sin θ|，令 D=2900 km。
    radius = CelestialBody.earth().radius_km + base.altitude_km
    tilt = math.degrees(2 * math.asin(2900 / (2 * radius)))
    plan = replace(
        base,
        time_s=0,
        planes=(0, 0),
        plane_inclinations_deg=(0, tilt),
        satellites=(FormationSatellite(1, 0, 0), FormationSatellite(2, 1, 0)),
        links=((1, 2),),
        communication=replace(base.communication, symbol_rate_mode="adaptive"),
    )
    report = analyze_formation_period(plan)
    assert report["communication_summary"]["acquisition_count"] == 1
    assert report["links"][0]["acquisition_duration_s"] == 2
    assert report["links"][0]["available_duration_s"] == pytest.approx(report["duration_s"] - 2)
    far = analyze_formation(replace(plan, time_s=report["duration_s"] / 4))["links"][0]
    assert far["rate_gbps"] == 136
    assert far["optical_budget"]["symbol_rate_gbaud"] == 20
    assert far["optical_budget"]["modulation_order"] == 4
    # 独立以固定步长和解析间距校核每段容量，含 2 秒冷启动损耗。
    choices = [OpticalTerminal(symbol_rate_gbaud=n) for n in (20, 30, 40, 50, 60)]
    steps = 4000
    total = 0.0
    for index in range(steps):
        distance = 2_900_000 * math.sin((index + 0.5) * math.pi / (2 * steps))
        total += max(item.budget(distance, 400)["rate_gbps"] for item in choices)
    expected_gb = (total * report["duration_s"] / steps - 2 * 400) / 8
    assert report["links"][0]["capacity_gb"] == pytest.approx(expected_gb, rel=5e-4)
    intervals = report["links"][0]["rate_intervals"]
    assert intervals[0]["start_s"] == 2
    assert intervals[-1]["end_s"] == report["duration_s"]
    assert len({entry["rate_gbps"] for entry in intervals}) > 2
    reconstructed = sum(
        (entry["end_s"] - entry["start_s"]) * entry["rate_gbps"] / 8 for entry in intervals
    )
    assert reconstructed == pytest.approx(report["links"][0]["capacity_gb"])


def test_bridge_example_changes_one_edge_and_restores_connectivity(tmp_path):
    source = Path(__file__).resolve().parents[1] / "web/assets/formation-bridge.json"
    output = tmp_path / "bridge.json"
    assert main(["run", "formation", "--input", str(source), "-o", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf8"))
    plan = FormationPlan.from_dict(result["period"]["plan"])
    baseline = FormationPlan.from_dict(result["comparison_baseline"]["plan"])
    assert replace(plan, links=(*plan.links, (1, 2))) == baseline
    assert result["comparison_baseline"]["graph"]["connected_duration_s"] == 0
    assert result["period"]["graph"]["connected_duration_s"] == pytest.approx(
        result["period"]["duration_s"] - 2
    )
    assert result["graph"]["active_links"] == len(result["graph"]["bridges"]) == 5
    original = analyze_formation(replace(baseline, time_s=5))
    assert original["graph"]["active_links"] == 5
    assert (
        next(link for link in original["links"] if (link["a"], link["b"]) == (2, 4))["status"]
        == "terminal_busy"
    )
    fixed = replace(baseline.communication, symbol_rate_mode="fixed")
    assert (
        analyze_formation(replace(baseline, time_s=5, communication=fixed))["graph"]["active_links"]
        == 2
    )
    assert main(["run", "formation", "--input", str(output), "--verify"]) == 0


def test_profile_api_cli_and_web_reports_are_interchangeable(tmp_path):
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        profiles = client.get("/api/formation/profiles").json()["profiles"]
        assert [p["id"] for p in profiles] == ["astermind", "clockwork"]
        for spec in profiles:
            plan = spec["example_plan"]
            assert plan["communication"] == spec["communication"]
            snapshot = client.post("/api/formation/analyze", json=plan).json()
            assert snapshot["reproducibility"]["source_url"] == spec["source_url"]
            assert snapshot["graph"]["active_links"] == len(plan["links"])
            period = client.post("/api/formation/period", json={**plan, "time_s": 0}).json()
            output = tmp_path / (spec["id"] + ".json")
            assert main(["run", "formation", "--profile", spec["id"], "-o", str(output)]) == 0
            assert json.loads(output.read_text(encoding="utf8")) == {**snapshot, "period": period}
        bad = {**plan, "communication": {**plan["communication"], "payload_mb": -1}}
        assert client.post("/api/formation/analyze", json=bad).status_code == 422
    args = ["run", "formation", "--input", str(output)]
    assert main([*args, "-o", str(output)]) == 1
    assert main([*args, "--verify"]) == 0
    snapshot["comparison_baseline"] = period
    output.write_text(json.dumps(snapshot), encoding="utf8")
    assert main([*args, "--verify"]) == 0
    snapshot["comparison_baseline"]["communication_summary"]["capacity_gb"] = 0
    output.write_text(json.dumps(snapshot), encoding="utf8")
    assert main([*args, "--verify"]) == 1
