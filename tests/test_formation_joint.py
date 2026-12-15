"""从已发布的实验输入贯通网格、链路、交付、故障重放与 CLI 验证。"""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from fl_space.cli import main
from fl_space.communication import assess_wetlinks
from fl_space.formation import (
    FormationGrid,
    FormationPlan,
    Workload,
    analyze_formation,
    analyze_formation_period,
    audit_priority,
    run_joint_config,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "experiments/joint-six.json"


def sample():
    return json.loads(INPUT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def joint():
    return run_joint_config(sample())


def test_grid_exhaustion_and_held_out_comparison(joint):
    search = joint["search"]
    assert search["points"] == 9
    assert search["network_exact"] and search["service_exact"]
    assert search["evaluated"] == 2268
    assert search["service_evaluated"] == search["feasible"] == 6
    cases = joint["cases"]
    assert not cases["baseline"]["feasible"]
    assert "formation_only" not in cases
    assert cases["topology_only"]["plan"]["planes"] == joint["plan"]["planes"]
    assert (
        cases["joint_network"]["metrics"]["throughput_gbps"]
        == cases["joint_service"]["metrics"]["throughput_gbps"]
    )
    for name, received, worst_failure in (
        ("baseline", 8, 0),
        ("topology_only", 16, 8),
        ("joint_service", 20, 12),
    ):
        case = cases[name]
        assert case["service"]["worst_failure_bytes"] == min(
            row["delivered_bytes"] for row in case["service"]["failures"]
        )
        for field in ["service", "validation"]:
            assert case[field]["delivered_bytes"] == 8_000_000 * received
            assert case[field]["worst_failure_bytes"] == 8_000_000 * worst_failure
    best = cases["joint_service"]
    assert best["plan"]["planes"] == [0, 10, 15]
    assert best["plan"]["satellites"][-1]["phase_deg"] == 172
    assert json.loads(json.dumps(joint, allow_nan=False)) == joint
    data = sample()
    data["workload"]["validation_times_s"] = [0.1]
    alternate = run_joint_config(data)
    assert alternate["trials"] == joint["trials"]
    assert alternate["cases"]["joint_service"]["plan"] == best["plan"]
    assert alternate["cases"]["joint_service"]["validation"]["delivered_bytes"] == 0


def test_held_out_priority_sweep_keeps_comparison_honest(joint):
    audit = audit_priority(joint)
    assert sum(row["permutations"] for row in audit["baseline"]) == 120
    assert {row["normal"] for row in audit["baseline"]} == {8, 10, 12}
    assert audit["topology_only"] == [{"normal": 16, "worst_failure": 8, "permutations": 120}]
    assert audit["joint_service"] == [{"normal": 20, "worst_failure": 12, "permutations": 120}]


def test_pointing_control_freezes_deployments_and_recomputes_the_physical_windows(joint):
    for name, nominal, received, worst in (
        ("topology_only", 16, 13, 6),
        ("joint_service", 20, 19, 10),
    ):
        case = joint["cases"][name]
        control = case["pointing_control"]
        assert control["nominal_urad"] == 0
        rows = control["rows"]
        assert [row["pointing_error_urad"] for row in rows] == list(range(5))
        assert rows[0]["validation"] == case["validation"]
        assert rows[0]["redundant_fraction"] == case["metrics"]["redundant_fraction"]
        assert rows[2]["meets_network_constraint"]
        assert rows[2]["validation"]["delivered_bytes"] == nominal * 8_000_000
        assert not rows[3]["meets_network_constraint"]
        assert rows[3]["validation"]["delivered_bytes"] == received * 8_000_000
        assert rows[3]["validation"]["worst_failure_bytes"] == worst * 8_000_000
        assert rows[4]["redundant_fraction"] == 0
    assert joint["cases"]["joint_service"]["pointing_control"]["rows"][3][
        "redundant_fraction"
    ] == pytest.approx(0.8511, abs=0.0001)


def test_pointing_control_needs_holdout_and_optical_budget():
    data = sample()
    data["grid"].update(phase_offsets_deg=[0], raan_offsets_deg=[0])
    config = data["plan"]["communication"]
    config["pointing_error_urad"] = 0.5
    case = run_joint_config(data)["cases"]["joint_service"]
    control = case["pointing_control"]
    assert control["nominal_urad"] == 0.5
    assert control["rows"][1]["validation"] == case["validation"]
    config.update(profile="clockwork", pointing_error_urad=0, symbol_rate_mode="fixed")
    assert "pointing_control" not in run_joint_config(data)["cases"]["joint_service"]
    config.update(profile="astermind", symbol_rate_mode="adaptive")
    data["workload"]["validation_times_s"] = []
    assert "pointing_control" not in run_joint_config(data)["cases"]["joint_service"]


def test_independent_snapshot_checks_every_hop(joint):
    best = joint["cases"]["joint_service"]
    plan = FormationPlan.from_dict(best["plan"])
    traffic = best["service"]["normal"]
    jobs = {job["message"]["message_id"]: job["message"] for job in joint["messages"]}
    previous = {}
    busy = {}
    for event in traffic["events"]:
        key = event["message_id"]
        if event["kind"] == "delivered":
            assert previous[key] == event["time_s"] <= jobs[key]["deadline_s"]
            continue
        edge = tuple(sorted((event["source"], event["target"])))
        assert event["time_s"] >= busy.get(edge, 0)
        assert event["time_s"] >= (
            previous[key] + joint["workload"]["relay_s"]
            if key in previous
            else jobs[key]["created_s"]
        )
        snapshot = analyze_formation(replace(plan, time_s=event["sent_s"]))
        link = next(row for row in snapshot["links"] if (row["a"], row["b"]) == edge)
        assert link["status"] == "available"
        assert event["sent_s"] - event["time_s"] == pytest.approx(
            8 * event["bytes"] / link["rate_gbps"] / 1e9, abs=1e-10
        )
        assert event["arrival_s"] - event["sent_s"] == pytest.approx(
            link["propagation_ms"] / 1000, abs=1e-10
        )
        previous[key] = busy[edge] = event["arrival_s"]
    assert len(previous) == 20
    period = analyze_formation_period(replace(plan, time_s=0))
    assert period["closest_approach"] == best["closest_approach"]
    assert period["reproducibility"]["config_sha256"] == best["service"]["period_fingerprint"]


def test_limits_and_empty_search():
    data = sample()
    data["grid"]["minimum_separation_km"] = 150
    report = run_joint_config(data)
    assert report["search"]["rejected_separation"] > 0
    assert "topology_only" not in report["cases"]
    assert report["cases"]["joint_service"]["closest_approach"]["distance_km"] > 150
    data["grid"]["minimum_separation_km"] = 10000
    excluded = run_joint_config(data)
    assert excluded["search"]["evaluated"] == 0
    assert set(excluded["cases"]) == {"baseline"}
    data["grid"].update(minimum_separation_km=1, phase_offsets_deg=[0], raan_offsets_deg=[0])
    data["settings"]["min_redundancy"] = 0
    report = run_joint_config(data)
    assert report["search"]["network_exact"] and not report["search"]["service_exact"]
    assert "formation_only" in report["cases"]


def test_config_round_trip_and_guardrails():
    data = sample()
    for name, cls in [("grid", FormationGrid), ("workload", Workload)]:
        assert cls.from_dict(data[name]).to_dict() == data[name]
    for kind, key, value in [
        ("grid", "phase_satellite", True),
        ("grid", "raan_plane", 99),
        ("grid", "phase_offsets_deg", [-180, 0, 180]),
        ("grid", "raan_offsets_deg", [1, 2]),
        ("grid", "phase_offsets_deg", list(range(10))),
        ("workload", "release_times_s", [9000]),
        ("workload", "payload_bytes", False),
        ("workload", "relay_s", -0.1),
        ("workload", "validation_times_s", [5]),
        ("workload", "unknown", 99),
    ]:
        bad = sample()
        bad[kind][key] = value
        with pytest.raises(ValueError):
            run_joint_config(bad)


def test_cli_with_independent_trace_and_tamper_detection(tmp_path):
    dest = tmp_path / "report.json"
    args = ["run", "joint", "--input"]
    assert main([*args, str(INPUT), "--wetlinks", "-o", str(dest)]) == 0
    original = json.loads(dest.read_text(encoding="utf-8"))
    access = original["access_control"]
    assert access["sites"]["enschede"]["test_n"] == 29
    assert access["sites"]["osnabrueck"]["missing_upload"] == 3
    assert main([*args, str(dest), "--verify"]) == 0
    original["cases"]["joint_service"]["validation"]["delivered_bytes"] += 1
    dest.write_text(json.dumps(original), encoding="utf-8")
    assert main([*args, str(dest), "--verify"]) == 1
    assert main([*args, str(INPUT), "--verify"]) == 1


def test_trace_zero_is_not_missing_and_validation_does_not_leak():
    trace = json.loads((ROOT / "deploy/demo_data/wetlinks-replay.json").read_text(encoding="utf-8"))
    baseline = assess_wetlinks(trace, 8000000)["sites"]["enschede"]
    trace["sites"][0]["samples"][-1]["upload_bps"] = 0
    actual = assess_wetlinks(trace, 8000000)["sites"]["enschede"]
    assert actual["fit_median_bps"] == baseline["fit_median_bps"]
    assert actual["missing_upload"] == baseline["missing_upload"]
    assert actual["test_zero_rate"] == 1
    trace["sites"][0]["samples"].reverse()
    with pytest.raises(ValueError):
        assess_wetlinks(trace, 8000000)
