"""编队拓扑搜索与存档的命令行回归。"""

import json
from pathlib import Path

import pytest

from fl_space.cli import main
from fl_space.formation import example_plan, optimize_formation

BRIDGE = Path(__file__).resolve().parents[1] / "web/assets/formation-bridge.json"


def _run(*args: str) -> int:
    return main(["run", "formation", *args])


def test_bridge_search_is_reproducible_and_keeps_the_prior_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _run("--input", str(BRIDGE)) == 0
    prior = tmp_path / "output/formation.json"
    untouched = prior.read_bytes()

    assert _run("--input", str(BRIDGE), "--optimize") == 0
    output = tmp_path / "output/formation-optimization.json"
    original = output.read_bytes()
    result = json.loads(original)
    assert result["search"]["exact"] is True
    assert result["search"]["evaluated"] == 462
    assert result["baseline"]["metrics"]["redundant_fraction"] == 0
    best = result["recommendation"]
    assert len(best["links"]) == len(best["failures"]) == 6
    assert best["metrics"]["redundant_fraction"] > 0.99
    assert _run("--input", str(output), "--verify") == 0
    assert _run("--input", str(output), "-o", str(output)) == 1
    assert _run("--input", str(output), "--verify", "--objective", "economy") == 1
    assert output.read_bytes() == original
    assert prior.read_bytes() == untouched


def test_optimizer_settings_round_trip_and_explicit_override(tmp_path):
    report = tmp_path / "first.json"
    flags = [
        "--profile=astermind",
        "--optimize",
        "--source=2",
        "--target=4",
        "--candidate-scope=configured",
        "--max-links=4",
        "--min-redundancy=0.8",
        "--objective=throughput",
    ]
    assert _run(*flags, "-o", str(report)) == 0
    saved = json.loads(report.read_text(encoding="utf8"))
    options = {
        "source": 2,
        "target": 4,
        "candidate_scope": "configured",
        "max_links": 4,
        "min_redundancy": 0.8,
        "objective": "throughput",
    }
    assert saved["settings"] == options
    assert _run("--input", str(report), "--verify") == 0
    rerun = tmp_path / "second.json"
    update = ["--objective=economy", "--min-redundancy=0"]
    assert _run("--input", str(report), *update, "-o", str(rerun)) == 0
    changed = json.loads(rerun.read_text(encoding="utf8"))
    assert changed["settings"] == {**options, "objective": "economy", "min_redundancy": 0}
    assert changed["reproducibility"]["config_sha256"] != saved["reproducibility"]["config_sha256"]


def test_api_report_requires_no_command_line_overrides_and_detects_tampering(tmp_path):
    # 直接使用网页接口的计算函数产生报告，复算时不传 --optimize 或任意配置参数。
    result = optimize_formation(example_plan("clockwork"), {"candidate_scope": "configured"})
    report = tmp_path / "api.json"
    report.write_text(json.dumps(result), encoding="utf8")
    assert _run("--input", str(report), "--verify") == 0
    result["search"]["exact"] = int(result["search"]["exact"])
    report.write_text(json.dumps(result), encoding="utf8")
    assert _run("--input", str(report), "--verify") == 1
    result["search"]["exact"] = bool(result["search"]["exact"])
    result["recommendation"]["failures"][0]["throughput_gbps"] += 1
    report.write_text(json.dumps(result), encoding="utf8")
    assert _run("--input", str(report), "--verify") == 1


def test_infeasibility_has_a_verifiable_report(tmp_path, capsys):
    report = tmp_path / "infeasible.json"
    flags = ["--optimize", "--candidate-scope=configured", "--min-redundancy=0.9"]
    assert _run("--input", str(BRIDGE), *flags, "-o", str(report)) == 0
    result = json.loads(report.read_text(encoding="utf8"))
    assert result["recommendation"] is None
    assert result["search"]["reason"] in capsys.readouterr().out
    assert _run("--input", str(report), "--verify") == 0


def test_bounded_search_identifies_heuristic_result_and_replays_it(tmp_path, capsys):
    # 将八颗卫星放在同一段轨迹内，所有星对都可通信，组合数超出穷举预算。
    plan = example_plan("clockwork").to_dict()
    plan["satellites"] = [
        {"id": index + 1, "phase_deg": 2 * index, "plane": 0} for index in range(8)
    ]
    plan["links"] = []
    source = tmp_path / "dense.json"
    source.write_text(json.dumps(plan), encoding="utf8")
    report = tmp_path / "bounded.json"
    assert _run("--input", str(source), "--optimize", "-o", str(report)) == 0
    result = json.loads(report.read_text(encoding="utf8"))
    assert result["search"]["exact"] is False
    assert "未证明全局最优" in capsys.readouterr().out
    assert _run("--input", str(report), "--verify") == 0


@pytest.mark.parametrize(
    "flags",
    [
        ["--source", "2"],
        ["--optimize", "--source", "2", "--target", "2"],
        ["--optimize", "--source", "99"],
        ["--optimize", "--max-links", "7"],
        ["--optimize", "--min-redundancy", "nan"],
        ["--optimize", "--min-redundancy", "1.01"],
        ["--optimize", "--verify"],
    ],
)
def test_invalid_cli_settings_do_not_replace_existing_output(tmp_path, flags):
    report = tmp_path / "protected.json"
    report.write_bytes(b"untouched")
    assert _run("--profile", "astermind", *flags, "-o", str(report)) == 1
    assert report.read_bytes() == b"untouched"
