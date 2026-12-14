"""Deterministic local satellite-cluster benchmark."""

from __future__ import annotations

import math
from typing import Any

from fl_space.communication.optical import OpticalTerminal
from fl_space.communication.rf_channel import LIGHT_SPEED_MPS

from .models import LocalClusterConfig, LocalClusterResult, OpticalLinkConfig


def _dbm_to_watts(dbm: float) -> float:
    return 1e-3 * 10.0 ** (dbm / 10.0)


def _link_budget(config: LocalClusterConfig) -> dict[str, float]:
    """Estimate optical power with a Friis-style far-field approximation.

    The paper's 5 km example is near-field sensitive, so this is a bounded
    comparison metric, not a replacement for an optical propagation solver.
    """
    link = config.link
    diameter_m = link.aperture_diameter_cm / 100.0
    wavelength_m = link.wavelength_um * 1e-6
    distance_m = link.link_distance_km * 1e3
    aperture_gain = link.aperture_efficiency * (math.pi * diameter_m / wavelength_m) ** 2
    free_space_factor = (wavelength_m / (4.0 * math.pi * distance_m)) ** 2
    loss_factor = 10.0 ** (-(link.other_loss_db + link.wdm_loss_db) / 10.0)
    collection = min(1.0, aperture_gain**2 * free_space_factor)
    received_w = link.transmit_power_w * collection * loss_factor
    required_w = _dbm_to_watts(link.required_receive_power_dbm_per_channel) * link.channels_per_link
    divergence_urad = wavelength_m / (math.pi * diameter_m / 2.0) * 1e6
    pointing_loss_db = 4.343 * (link.pointing_accuracy_urad / max(divergence_urad, 1e-9)) ** 2
    received_w *= 10.0 ** (-pointing_loss_db / 10.0)
    margin_db = 10.0 * math.log10(max(received_w, 1e-30) / max(required_w, 1e-30))
    budget_factor = min(1.0, max(0.0, 1.0 + margin_db / 20.0))
    return {
        "received_power_mw": received_w * 1e3,
        "link_margin_db": margin_db,
        "pointing_loss_db": pointing_loss_db,
        "effective_gbps": link.nominal_bandwidth_gbps * budget_factor,
        "divergence_urad": divergence_urad,
        "fresnel_number": diameter_m**2 / (wavelength_m * distance_m),
    }


def _astermind_budget(link: OpticalLinkConfig) -> dict[str, Any]:
    """以同型并行终端计算每波长收光和整条链路的单向净速率。"""
    terminal = OpticalTerminal(
        transmit_power_w=link.transmit_power_w,
        tx_aperture_m=link.aperture_diameter_cm / 100,
        rx_aperture_m=link.aperture_diameter_cm / 100,
        beam_waist_m=link.aperture_diameter_cm / 200,
        wavelength_m=link.wavelength_um * 1e-6,
        optical_efficiency=link.aperture_efficiency,
        pointing_error_urad=link.pointing_accuracy_urad,
        margin_db=link.other_loss_db,
        wdm_loss_db=link.wdm_loss_db,
        wavelength_channels=link.channels_per_link,
    )
    rate_cap_gbps = link.channels_per_link * link.rate_per_channel_gbps
    budget = terminal.budget(link.link_distance_km * 1000, rate_cap_gbps)
    return {
        "effective_gbps": budget["rate_gbps"] * link.parallel_links,
        "received_power_mw": budget["received_power_w"] * link.channels_per_link * 1000,
        "link_margin_db": budget["snr_margin_db"],
        "pointing_loss_db": budget["pointing_loss_db"],
        "optical": {
            "source": "https://arxiv.org/html/2611.35599v1#S4.SS4",
            "topology_reference": "https://arxiv.org/html/2611.35599v1#S7.SS1.SSS3",
            "terminal": terminal.to_dict(),
            "rate_cap_gbps": rate_cap_gbps,
            **budget,
        },
    }


def _round_trip_hops(config: LocalClusterConfig) -> int:
    """以图中首星为聚合点，沿最短路逐星上传和下发，累计双向跳数。"""
    n = config.num_satellites
    if config.topology == "mesh":
        return 2 * (n - 1)
    if config.topology == "ring":
        return 2 * (n**2 // 4)
    # 网格按行填充，首星位于左上角，可沿顶行及所在列走曼哈顿最短路。
    columns = math.isqrt(n - 1) + 1
    rows, tail = divmod(n, columns)
    vertical = columns * rows * (rows - 1) // 2 + tail * rows
    horizontal = rows * columns * (columns - 1) // 2 + tail * (tail - 1) // 2
    return 2 * (vertical + horizontal)


def _topology_hops(config: LocalClusterConfig) -> float:
    n = config.num_satellites
    if config.topology == "mesh":
        return 1.0
    if config.topology == "grid":
        return max(1.0, math.sqrt(n) / 2.0)
    return max(1.0, n / 4.0)


class LocalClusterSimulator:
    """Run a local cluster without touching the global FL session or state."""

    def __init__(self, config: LocalClusterConfig | None = None):
        self.config = config or LocalClusterConfig.paper_reference()

    def run(self) -> LocalClusterResult:
        config = self.config
        workload = config.workload_profile()
        optical = config.link.budget_model == "astermind"
        budget = _astermind_budget(config.link) if optical else _link_budget(config)
        nominal_gbps = config.link.nominal_bandwidth_gbps
        effective_gbps = budget["effective_gbps"]
        training_s = (
            config.samples_per_satellite
            * config.local_epochs
            * float(workload["flops_per_sample"])
            / (config.compute_gflops * 1e9)
        )
        model_bytes = float(workload["model_size_mb"]) * 1024.0**2
        model_bits = 8 * (math.ceil(model_bytes) if optical else model_bytes)
        if optical:
            hops = _round_trip_hops(config)
            propagation_s = hops * config.link.link_distance_km * 1000 / LIGHT_SPEED_MPS
        else:
            hops = 2 * (config.num_satellites - 1) * _topology_hops(config)
            propagation_s = 0.0
        serialization_s = aggregation_s = round_s = total_s = None
        samples_per_second = 0.0
        components = {}
        if effective_gbps > 0:
            serialization_s = hops * model_bits / (effective_gbps * 1e9)
            aggregation_s = serialization_s + propagation_s
            round_s = training_s + aggregation_s
            total_s = round_s * config.rounds
            samples_per_second = (
                config.num_satellites * config.samples_per_satellite * config.local_epochs
            ) / round_s
            components = self._score_components(
                config,
                effective_gbps,
                nominal_gbps,
                training_s,
                aggregation_s,
                budget["link_margin_db"],
            )
        score = round(sum(components.values()), 3)
        profile = {
            "num_satellites": config.num_satellites,
            "num_planes": 1,
            "sats_per_plane": config.num_satellites,
            "topology": config.topology,
            "cluster_radius_km": config.cluster_radius_km,
            "altitude_km": config.altitude_km,
            "parallel_links": config.link.parallel_links,
            "workload": workload,
            "communication": {
                "model": config.link.budget_model,
                "fidelity": "first_order",
                "model_bits": model_bits,
                "round_trip_hops": hops,
                "propagation_per_round_s": propagation_s if effective_gbps > 0 else None,
                "serialization_per_round_s": serialization_s,
            },
            "visual": {
                **config.visual.to_dict(),
                "telescope_diameter_m": (
                    config.link.aperture_diameter_cm * config.visual.telescope_scale_m_per_cm
                ),
                "beam_count": config.link.parallel_links,
            },
            "effective_bandwidth_mbps": effective_gbps * 1000.0,
            "cluster_efficiency_score": score,
        }
        assumptions = [
            "解析式联邦训练负载，模型大小以 MiB 计，速率使用十进制 Gbit/s。",
            "固定等长链路，假设持续可见且已捕获。高度与星簇半径仅作场景记录。",
            "cluster_score 为本平台的实验排序指标。",
        ]
        if optical:
            profile["optical"] = budget["optical"]
            assumptions.extend(
                [
                    "按 AsterMind 表 1 和式 (4)–(8) 估计每波长功率、BER 和净速率。短距收光率上限为 1。",
                    "束腰取发射口径的一半。四星初始参数组合表 1 的终端预算和图 11 的单向速率上限。",
                    "以首星为聚合点，逐星沿最短路串行传送完整模型，每跳计传播和序列化。并行终端独立供电。",
                    "链路余量相对最低调制阶数的信噪比门限。计算负载来自 SpaceFL。",
                ]
            )
        else:
            assumptions.append("Friis 近似和经验平均跳数，收光比例封顶为 1，仅计传输序列化时间。")
        if effective_gbps == 0:
            assumptions.append("链路不可用，聚合无法完成，吞吐为零。")
        return LocalClusterResult(
            name=config.name,
            dataset=config.dataset,
            num_satellites=config.num_satellites,
            effective_bandwidth_gbps=effective_gbps,
            nominal_bandwidth_gbps=nominal_gbps,
            received_power_mw=round(budget["received_power_mw"], 9),
            link_margin_db=round(budget["link_margin_db"], 4),
            pointing_loss_db=round(budget["pointing_loss_db"], 4),
            training_time_per_round_s=training_s,
            aggregation_time_per_round_s=aggregation_s,
            per_round_latency_s=round_s,
            total_time_s=total_s,
            samples_per_second=round(samples_per_second, 6),
            cluster_score=score,
            score_components=components,
            profile=profile,
            assumptions=assumptions,
            config={
                **config.to_dict(),
                "model_size_mb": workload["model_size_mb"],
                "flops_per_sample": workload["flops_per_sample"],
            },
        )

    @staticmethod
    def _score_components(
        config: LocalClusterConfig,
        effective_gbps: float,
        nominal_gbps: float,
        training_s: float,
        aggregation_s: float,
        margin_db: float,
    ) -> dict[str, float]:
        link_score = 25.0 * min(1.0, effective_gbps / max(nominal_gbps, 1e-9))
        latency_score = 25.0 * min(1.0, 10.0 / max(training_s + aggregation_s, 1e-9))
        scale_score = 25.0 * min(1.0, config.num_satellites / 81.0)
        margin_score = 25.0 * min(1.0, max(0.0, margin_db / 20.0))
        return {
            "link_utilization": round(link_score, 3),
            "round_latency": round(latency_score, 3),
            "cluster_scale": round(scale_score, 3),
            "link_margin": round(margin_score, 3),
        }


def run_local_cluster(config: LocalClusterConfig | None = None) -> LocalClusterResult:
    """Convenience entry point for scripts, Web, and future plugins."""
    return LocalClusterSimulator(config).run()


def profile_to_fedleo_overrides(profile: dict[str, Any]) -> dict[str, Any]:
    """Extract only explicit local-cluster inputs accepted by global FedLEO."""
    allowed = {"num_planes", "sats_per_plane", "bandwidth_mbps", "timeslot_duration_sec"}
    return {key: profile[key] for key in allowed if key in profile}
