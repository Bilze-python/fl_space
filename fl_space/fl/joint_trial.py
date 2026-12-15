"""在预先选定的编队上执行配对 MNIST 实验，训练结果不反馈给选边过程。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import mean
from typing import Any

from fl_space.formation import FormationPlan, OpticalNetwork

from .delivery import DeliveryConfig, train_with_delivery
from .fedavg import FixedEpochTrainer, StandardEvaluator


def _assert_delivery(result: dict[str, Any]) -> None:
    """实验运行时检查每次聚合有唯一可追溯的完整交付。"""
    events = [e for e in result["communication"]["events"] if e["kind"] == "delivered"]
    receipts = {e["message_id"]: e for e in events}
    updates = {row["message_id"]: row for row in result["updates"]}
    if len(receipts) != len(events) or len(updates) != len(result["updates"]):
        raise ValueError("交付或训练更新 ID 重复")
    if set(receipts) != {key for key, job in updates.items() if job["status"] == "delivered"}:
        raise ValueError("交付事件和传输结果不一致")
    if (
        sum(e["bytes"] for e in events)
        != result["communication"]["metrics"]["unique_delivered_bytes"]
    ):
        raise ValueError("交付字节汇总与逐条回执不一致")
    for key, event in receipts.items():
        row = updates[key]
        if (
            event["bytes"] != row["payload_bytes"]
            or row["delivered_bytes"] != event["bytes"]
            or event["time_s"] != row["arrival_s"]
            or not row["ready_s"] <= event["time_s"] <= row["deadline_s"]
            or row["path"][0] != row["client_id"]
            or f"sat-{row['path'][-1]}" != result["receiver_id"]
        ):
            raise ValueError("交付时间或载荷不守恒")
    used = set()
    for version, step in enumerate(result["history"][1:], 1):
        if (
            version != step["version"]
            or len(step["message_ids"]) != len(step["clients"])
            or len(step["message_ids"]) != len(step["delivery_times_s"])
        ):
            raise ValueError("聚合版本或回执数量不一致")
        for index, key in enumerate(step["message_ids"]):
            if (
                key in used
                or key not in receipts
                or receipts[key]["time_s"] > step["time_s"]
                or updates[key]["aggregated_version"] != step["version"]
                or step["clients"][index] != updates[key]["client_id"]
                or step["delivery_times_s"][index] != receipts[key]["time_s"]
                or updates[key]["base_version"] != version - 1
            ):
                raise ValueError("聚合与交付链不一致")
            used.add(key)
    if used != {key for key, job in updates.items() if job["aggregated_version"] is not None}:
        raise ValueError("存在未登记的聚合更新")
    if used != set(receipts):
        raise ValueError("本实验的同步聚合没有纳入所有按时到达的更新")


def run_joint_trial(
    report: dict[str, Any],
    seeds: list[int],
    data_dir: Path,
    *,
    download: bool = False,
    upload_budget_s: float | None = None,
) -> dict[str, Any]:
    """比较原始、只选链路和联合设计在相同训练与故障条件下的表现。"""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.datasets import MNIST

    if (
        not seeds
        or len(seeds) > 32
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("请指定 1 至 32 个互异的非负 32 位训练种子")
    labels = ("baseline", "topology_only", "joint_service")
    if not all(name in report["cases"] for name in labels):
        raise ValueError("配对训练需要原始、仅拓扑和联合业务方案均存在")
    plans = {name: FormationPlan.from_dict(report["cases"][name]["plan"]) for name in labels}
    target = report["settings"]["target"]
    clients = sorted(s.id for s in plans["baseline"].satellites if s.id != target)
    common = set.intersection(*(set(p.links) for p in plans.values()))
    faults = {"normal": None}
    if common:
        # 预先约定同一故障。优先选择宿星的公共边，避免按训练结果挑选故障。
        faults["outage"] = min(common, key=lambda e: (target not in e, e))
    relay_s = report["workload"]["relay_s"]
    networks = {
        f"{name}/{scenario}": OpticalNetwork(plan, relay_s, failed_edge=edge)
        for name, plan in plans.items()
        for scenario, edge in faults.items()
    }
    # 冷启动后 5 秒释放首批，之后每 1400 秒释放，第四批截止时未超过一圈。
    config = DeliveryConfig(rounds=4, round_s=1400)
    compute_s = dict.fromkeys(clients, 5.0)
    budget = report["workload"]["budget_s"] if upload_budget_s is None else upload_budget_s
    if not 0 < budget <= config.round_s - 5:
        raise ValueError("业务期限超过 FL 批次剩余时间")
    train = MNIST(data_dir, train=True, download=download)
    test = MNIST(data_dir, train=False, download=download)
    trainer = FixedEpochTrainer(local_epochs=1, learning_rate=0.5)
    evaluator = StandardEvaluator()
    partitions = {}
    runs = {}
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        digest = hashlib.sha256()

        def sample(data, number, rng=generator, fingerprint=digest):
            if len(data) < number:
                raise ValueError("MNIST 样本不足，无法按固定实验规模划分")
            indices = torch.randperm(len(data), generator=rng)[:number]
            images = data.data[indices]
            targets = data.targets[indices]
            for tensor in (indices, images, targets):
                fingerprint.update(tensor.numpy().tobytes())
            return images.unsqueeze(1).float() / 255, targets

        images, targets = sample(train, len(clients) * 256)
        test_loader = DataLoader(TensorDataset(*sample(test, 1024)), batch_size=128)
        partitions[str(seed)] = digest.hexdigest()
        for name, network in networks.items():
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = nn.Sequential(nn.AvgPool2d(4), nn.Flatten(), nn.Linear(49, 10))
                loaders = {}
                for index, client in enumerate(clients):
                    subset = slice(256 * index, 256 * (index + 1))
                    loaders[client] = DataLoader(
                        TensorDataset(images[subset], targets[subset]),
                        batch_size=32,
                        shuffle=True,
                        generator=torch.Generator().manual_seed(seed + index + 1),
                    )
                result = train_with_delivery(
                    model,
                    loaders,
                    test_loader,
                    trainer,
                    evaluator,
                    network,
                    {},
                    config,
                    compute_s=compute_s,
                    receiver_id=f"sat-{target}",
                    upload_budget_s=budget,
                )
            _assert_delivery(result)
            latency_ms = [
                (row["arrival_s"] - row["ready_s"]) * 1000
                for row in result["updates"]
                if row["status"] == "delivered"
            ]
            result["summary"]["mean_delivered_latency_ms"] = (
                mean(latency_ms) if latency_ms else None
            )
            result["summary"]["max_delivered_latency_ms"] = max(latency_ms, default=None)
            runs[f"{seed}/{name}"] = result
    return {
        "dataset": "MNIST",
        "upload_budget_s": budget,
        "seeds": seeds,
        "partition_sha256": partitions,
        "train_samples_per_client": 256,
        "test_samples": 1024,
        "model": "avgpool4_linear49x10",
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "optimizer": {"name": "SGD", "lr": 0.5, "batch_size": 32, "local_epochs": 1},
        "outage": list(faults["outage"]) if "outage" in faults else None,
        "assumptions": "ideal model distribution; fixed compute time; whole-message optical reservations",
        "runs": runs,
    }
