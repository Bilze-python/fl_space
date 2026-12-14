from __future__ import annotations

from dataclasses import replace
import json
import math

import pytest

from fl_space.local_cluster import (
    DATASET_PROFILES,
    LocalClusterConfig,
    OpticalLinkConfig,
    profile_to_fedleo_overrides,
    run_local_cluster,
)


def test_paper_reference_is_disabled_and_serializable() -> None:
    config = LocalClusterConfig.paper_reference()
    restored = LocalClusterConfig.from_dict(config.to_dict())

    assert config.enabled is False
    assert restored.num_satellites == 81
    assert restored.altitude_km == pytest.approx(650.0)
    assert restored.link.aperture_diameter_cm == pytest.approx(10.0)
    assert restored.link.nominal_bandwidth_gbps == pytest.approx(9.6)
    assert restored.visual.to_dict()["telescope_scale_m_per_cm"] == pytest.approx(0.01)


def test_local_cluster_run_is_deterministic_and_has_explicit_profile() -> None:
    config = LocalClusterConfig(
        enabled=True,
        num_satellites=9,
        cluster_radius_km=1.0,
        altitude_km=650.0,
        compute_gflops=20.0,
        samples_per_satellite=100,
        rounds=3,
        link=OpticalLinkConfig(parallel_links=2),
    )

    first = run_local_cluster(config).to_dict()
    second = run_local_cluster(config).to_dict()

    assert first == second
    assert first["schema_version"] == "local_cluster_result_v1"
    assert first["cluster_score"] >= 0.0
    assert first["cluster_score"] <= 100.0
    assert first["federated_profile"]["schema_version"] == "local_cluster_profile_v1"
    assert first["federated_profile"]["bandwidth_mbps"] > 0
    assert first["profile"]["visual"]["telescope_diameter_m"] == pytest.approx(0.1)


def test_parallel_links_scale_nominal_bandwidth() -> None:
    one = run_local_cluster(
        LocalClusterConfig(num_satellites=4, samples_per_satellite=10, rounds=1)
    )
    four = run_local_cluster(
        LocalClusterConfig(
            num_satellites=4,
            samples_per_satellite=10,
            rounds=1,
            link=OpticalLinkConfig(parallel_links=4),
        )
    )

    assert four.nominal_bandwidth_gbps == pytest.approx(one.nominal_bandwidth_gbps * 4)


def test_global_override_is_explicit_and_narrow() -> None:
    overrides = profile_to_fedleo_overrides(
        {
            "num_planes": 2,
            "sats_per_plane": 8,
            "bandwidth_mbps": 123.0,
            "cluster_score": 99.0,
            "unrelated": "ignored",
        }
    )

    assert overrides == {
        "num_planes": 2,
        "sats_per_plane": 8,
        "bandwidth_mbps": 123.0,
    }


def test_custom_dataset_requires_workload_parameters() -> None:
    with pytest.raises(ValueError):
        LocalClusterConfig(dataset="my_dataset")
    with pytest.raises(ValueError, match="模型大小"):
        LocalClusterConfig(dataset="my_dataset", model_size_mb=0, flops_per_sample=2_000_000)
    result = run_local_cluster(
        LocalClusterConfig(
            dataset="imported:sample",
            model_size_mb=1.2,
            flops_per_sample=2_000_000,
            num_satellites=4,
            rounds=1,
        )
    )
    assert result.dataset == "imported:sample"
    assert result.training_time_per_round_s > 0


def test_astermind_ring_serializes_reproducible_optical_result() -> None:
    config = LocalClusterConfig.astermind_reference(model_size_mb=1, seed=47)
    result = run_local_cluster(config).to_dict()
    saved = json.loads(json.dumps(result, allow_nan=False))
    assert run_local_cluster(LocalClusterConfig.from_dict(saved["config"])).to_dict() == saved
    assert result["link_available"]
    assert result["effective_bandwidth_gbps"] == 600
    assert result["federated_profile"]["bandwidth_mbps"] == 600_000
    budget = result["profile"]["optical"]
    assert budget["terminal"]["wavelength_channels"] == 2
    assert budget["physical_rate_gbps"] == pytest.approx(816)
    assert budget["collection_capped"]
    assert result["received_power_mw"] == pytest.approx(budget["received_power_w"] * 2_000)
    communication = result["profile"]["communication"]
    assert communication["round_trip_hops"] == 8
    assert communication["model_bits"] == 8 * 1024**2
    propagation = 8 * 1000 / 299_792_458
    serialization = 8 * (8 * 1024**2) / 600e9
    assert communication["propagation_per_round_s"] == pytest.approx(propagation)
    assert communication["serialization_per_round_s"] == pytest.approx(serialization)
    assert result["aggregation_time_per_round_s"] == pytest.approx(propagation + serialization)


@pytest.mark.parametrize(("topology", "hops"), [("mesh", 8), ("ring", 12), ("grid", 12)])
def test_astermind_topology_and_parallel_links(topology: str, hops: int) -> None:
    config = LocalClusterConfig.astermind_reference(num_satellites=5, topology=topology)
    one = run_local_cluster(config)
    two = run_local_cluster(replace(config, link=replace(config.link, parallel_links=2)))
    assert two.profile["communication"]["round_trip_hops"] == hops
    assert two.effective_bandwidth_gbps == 2 * one.effective_bandwidth_gbps
    single = one.profile["communication"]
    parallel = two.profile["communication"]
    assert parallel["propagation_per_round_s"] == single["propagation_per_round_s"]
    assert parallel["serialization_per_round_s"] == pytest.approx(
        single["serialization_per_round_s"] / 2
    )


@pytest.mark.parametrize("model", ["astermind", "friis"])
def test_unavailable_link_produces_no_training_profile(model: str) -> None:
    link = OpticalLinkConfig.from_dict({"budget_model": model, "pointing_accuracy_urad": 500})
    result = run_local_cluster(LocalClusterConfig(link=link)).to_dict()
    assert not result["link_available"]
    assert result["federated_profile"] is None
    assert result["total_time_s"] is None
    assert result["aggregation_time_per_round_s"] is None
    assert result["samples_per_second"] == result["cluster_score"] == 0
    json.dumps(result, allow_nan=False)


def test_budget_input_validation_and_legacy_default() -> None:
    assert OpticalLinkConfig.from_dict({}).budget_model == "friis"
    with pytest.raises(ValueError, match="链路预算"):
        OpticalLinkConfig(budget_model="unknown")
    with pytest.raises(ValueError, match="有限数值"):
        OpticalLinkConfig(link_distance_km=math.nan)
    with pytest.raises(ValueError, match="正整数"):
        OpticalLinkConfig(channels_per_link=True)
    with pytest.raises(ValueError, match="模型大小"):
        LocalClusterConfig(model_size_mb=True)
    with pytest.raises(ValueError, match="视觉原语"):
        LocalClusterConfig.from_dict({"visual": {"primitive": None}})


def test_saved_configuration_pins_workload_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    report = run_local_cluster(LocalClusterConfig.astermind_reference()).to_dict()
    saved = json.loads(json.dumps(report["config"]))
    monkeypatch.setitem(DATASET_PROFILES["mnist"], "model_size_mb", 4.0)
    monkeypatch.setitem(DATASET_PROFILES["mnist"], "flops_per_sample", 1_000_000.0)
    assert run_local_cluster(LocalClusterConfig.from_dict(saved)).to_dict() == report


def test_optical_aperture_controls_beam_waist_and_pointing_loss() -> None:
    reference = LocalClusterConfig.astermind_reference()
    link = replace(reference.link, pointing_accuracy_urad=2, aperture_diameter_cm=10)
    wide = run_local_cluster(replace(reference, link=link))
    narrow = run_local_cluster(replace(reference, link=replace(link, aperture_diameter_cm=5)))
    assert narrow.profile["optical"]["terminal"]["beam_waist_m"] == pytest.approx(0.025)
    assert narrow.profile["optical"]["pointing_loss_db"] * 4 == pytest.approx(
        wide.profile["optical"]["pointing_loss_db"]
    )
