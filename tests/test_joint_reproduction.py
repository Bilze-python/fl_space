"""跨层报告可复算，训练与数据版本异常必须可见。无需下载数据。"""

import json
from pathlib import Path

import pytest

from fl_space.formation import FormationPlan, compare_propagators, run_joint_config
from scripts.reproduce_joint import differences, paired_rows, require_commit

ROOT = Path(__file__).resolve().parents[1]


def test_replication_gate_detects_wrong_commit_dependencies_and_legacy_changes():
    state = {
        "runtime": {"python": "3.14.3"},
        "packages": {"numpy": "2.5.2"},
        "mnist": {"a": "digest"},
    }
    require_commit("a" * 40, "a" * 7)
    for ref in ["a" * 6, "HEAD", "b" * 7, "a" * 41]:
        with pytest.raises(ValueError):
            require_commit("a" * 40, ref)
    assert not differences(state, state)
    assert differences(state, {**state, "mnist": {"a": "changed"}}) == ["mnist.a"]
    assert differences(state, {**state, "packages": {}}) == ["packages.numpy"]
    assert differences(state, {**state, "runtime": {"python": "3.13"}}) == ["runtime.python"]


def test_synthetic_orbit_control_checks_units_and_avoids_reusing_kepler():
    pytest.importorskip("sgp4")
    data = json.loads((ROOT / "experiments/joint-six.json").read_text(encoding="utf-8"))
    plan = FormationPlan.from_dict(data["plan"])
    report = compare_propagators(plan, samples=36)
    assert report["pair_samples"] == 36 * 15
    assert report["deployed_pair_samples"] == 36 * 5
    assert 50_000 < report["sgp4_sampled_minimum_m"] < 250_000
    assert 100 < report["distance_rmse_m"] < report["max_abs_distance_delta_m"] < 25_000
    assert 0 <= report["eligibility_changes"] <= report["rate_changes"] <= 36 * 15
    assert report["source"] == "synthetic_mean_elements_not_flight_data"
    with pytest.raises(ValueError):
        compare_propagators(plan, samples=1)


def test_fixed_update_delivery_with_paired_torch_and_callback_audit(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    datasets = pytest.importorskip("torchvision.datasets")
    from fl_space.fl.joint_trial import _assert_delivery, run_joint_trial

    class FakeMNIST:
        def __init__(self, root, *, train, download):
            assert not download
            samples = 1280 if train else 1024
            self.targets = torch.arange(samples) % 10
            self.data = torch.zeros(samples, 28, 28, dtype=torch.uint8)

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr(datasets, "MNIST", FakeMNIST)
    config = json.loads((ROOT / "experiments/joint-six.json").read_text(encoding="utf-8"))
    original = run_joint_config(config)
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trial = run_joint_trial(original, [42], tmp_path)
    finally:
        torch.set_num_threads(before)
    rows = paired_rows({"30": trial})
    assert len(rows) == 6
    assert len({row["partition_sha256"] for row in rows}) == 1
    assert trial["outage"] == [5, 6]
    assert trial["runs"]["42/baseline/outage"]["summary"]["aggregations"] == 0
    best = trial["runs"]["42/joint_service/normal"]
    assert best["summary"]["delivered"] == best["summary"]["aggregated_updates"] == 20
    assert {update["payload_bytes"] for update in best["updates"]} == {2000}
    assert all(update["path"][-1] == 6 for update in best["updates"])
    assert all(
        row["accuracy_delta_pp_vs_topology"] == 0 for row in rows if row["case"] == "joint_service"
    )
    best["history"][1]["message_ids"].append(best["history"][1]["message_ids"][0])
    with pytest.raises(ValueError, match="聚合"):
        _assert_delivery(best)
