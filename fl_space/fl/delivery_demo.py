"""MNIST CPU 实验，用同一初始权重和采样比较交付策略。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from fl_space.communication import (
    AntiJammingConfig,
    InterferenceBurst,
    InterferenceEnvironment,
    PacketNetwork,
    PacketNetworkConfig,
    RFConfig,
    orbit_position_provider,
    sample_geometry,
)
from fl_space.environment import CelestialBody
from fl_space.fl.delivery import DeliveryConfig, train_with_delivery
from fl_space.fl.fedavg import FixedEpochTrainer, StandardEvaluator
from fl_space.orbit import KeplerOrbit, OrbitalElements


def run_delivery_demo(
    *,
    data_dir: Path,
    rounds: int = 3,
    round_s: float = 6.0,
    seed: int = 42,
    buffer_size: int = 2,
    modes: tuple[str, ...] = ("sync", "buffered"),
    scenarios: tuple[str, ...] = ("clear", "interference"),
    download: bool = False,
) -> dict[str, Any]:
    """同一星地场景和真实 MNIST 上的同步/缓冲聚合对照。"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    base = DeliveryConfig(rounds=rounds, round_s=round_s, buffer_size=buffer_size)
    horizon_s = rounds * round_s
    if not 0 < horizon_s <= 600 or round_s <= 1:
        raise ValueError("演示总时长须在 600 秒内，且每批次长于 1 秒")
    if not modes or not set(modes) <= {"sync", "buffered"}:
        raise ValueError("聚合方式必须为 sync 或 buffered")
    if not scenarios or not set(scenarios) <= {"clear", "interference"}:
        raise ValueError("场景必须为 clear 或 interference")
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(data_dir, train=True, download=download, transform=transform)
    test_data = datasets.MNIST(data_dir, train=False, download=download, transform=transform)
    sample_generator = torch.Generator().manual_seed(seed)
    train_indices = torch.randperm(len(train_data), generator=sample_generator)[:768].tolist()
    test_indices = torch.randperm(len(test_data), generator=sample_generator)[:1024].tolist()
    test_loader = DataLoader(Subset(test_data, test_indices), batch_size=128)

    earth = CelestialBody.earth()
    orbit_elements = [
        OrbitalElements(semi_major_axis_km=6928.137, inclination_deg=0, true_anomaly_deg=phase_deg)
        for phase_deg in (-7.0, 0.0, 7.0)
    ]
    compute_s = {0: 0.25, 1: 0.5, 2: 0.75}
    ground_m = (6378137.0, 0.0, 0.0)
    boundaries = [time for time in range(0, int(horizon_s) + 1) if time < horizon_s] + [horizon_s]
    geometry = {
        f"sat-{client_id}": sample_geometry(
            orbit_position_provider(KeplerOrbit(elements, earth)),
            lambda _time: ground_m,
            boundaries,
            link_id=f"sat-{client_id}-ground",
        )
        for client_id, elements in enumerate(orbit_elements)
    }
    rf = RFConfig(acquisition_s=0.002)
    protocol = PacketNetworkConfig(slot_s=0.5, ack_timeout_s=0.2, seed=seed)
    # 使用公开文档中已有的合成压力场景参数，统一用固定信道隔离干扰影响。
    anti = AntiJammingConfig(policy="fixed", seed=seed)
    burst = InterferenceBurst("scenario-source", "ground", 0, horizon_s * 0.5, 20e9, 10e6, 1e-8)
    trainer = FixedEpochTrainer(local_epochs=1, learning_rate=0.5)
    evaluator = StandardEvaluator()
    runs = {}
    for scenario in scenarios:
        environment = InterferenceEnvironment((burst,) if scenario == "interference" else ())
        for mode in modes:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = nn.Sequential(nn.AvgPool2d(4), nn.Flatten(), nn.Linear(49, 10))
            train_loaders = {
                index: DataLoader(
                    Subset(train_data, train_indices[index * 256 : (index + 1) * 256]),
                    batch_size=32,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(seed + index + 1),
                )
                for index in compute_s
            }
            network = PacketNetwork(rf, protocol, anti, environment)
            runs[f"{scenario}/{mode}"] = train_with_delivery(
                model,
                train_loaders,
                test_loader,
                trainer,
                evaluator,
                network,
                geometry,
                replace(base, mode=mode),
                compute_s=compute_s,
            )
    return {
        "schema_version": 1,
        "dataset": "MNIST",
        "partition": {"seed": seed, "train_samples_per_client": 256, "test_samples": 1024},
        "model": "avg_pool_4x4_linear_49_to_10",
        "training": {"local_epochs": 1, "batch_size": 32, "learning_rate": 0.5},
        "fidelity": {"orbit": "kepler", "rf": "first_order", "local_training": "pytorch_cpu"},
        "source": "assumption",
        "orbit_elements": [element.to_dict() for element in orbit_elements],
        "ground_ecef_m": ground_m,
        "geometry": {
            key: [sample.to_dict() for sample in trace] for key, trace in geometry.items()
        },
        "rf_config": rf.to_dict(),
        "protocol": protocol.to_dict(),
        "channel_strategy": anti.to_dict(),
        "scenario_inputs": {
            "clear": {"bursts": []},
            "interference": {"bursts": [burst.to_dict()]},
        },
        "runs": runs,
    }
