"""由完整上行交付驱动的 FedAvg 与缓冲式联邦学习实验。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from fl_space.communication import FlowMessage, GeometrySample, Message, PacketNetworkResult
from fl_space.communication.models import Serializable, finite
from fl_space.fl.core import ClientUpdate, Evaluator, LocalTrainer
from fl_space.fl.fedavg import SyncWeightedAggregator
from fl_space.fl.fedbuff import BufferAggregator


class DeliveryNetwork(Protocol):
    """网络只回调完整交付与批次时钟。相同时刻先处理交付。"""

    def run(
        self,
        messages: Sequence[FlowMessage],
        geometry: Mapping[str, Sequence[GeometrySample]],
        until_s: float,
        *,
        application_times_s: Sequence[float],
        on_application_event: Callable[[str, float, str | None], Sequence[FlowMessage]],
    ) -> PacketNetworkResult: ...


@dataclass(frozen=True)
class DeliveryConfig(Serializable):
    """两种策略共用训练批次时钟。同步在批次截止时聚合，缓冲策略由到达触发。"""

    mode: str = "sync"
    rounds: int = 3
    round_s: float = 6.0
    buffer_size: int = 2
    min_updates: int = 1

    def __post_init__(self) -> None:
        if self.mode not in {"sync", "buffered"}:
            raise ValueError("mode 必须为 sync 或 buffered")
        for name in ("rounds", "buffer_size", "min_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        finite(self.round_s, "round_s", 0)
        if not self.round_s:
            raise ValueError("round_s 必须为正数")


def train_with_delivery(
    model: Any,
    train_loaders: Mapping[int, Any],
    test_loader: Any,
    trainer: LocalTrainer,
    evaluator: Evaluator,
    network: DeliveryNetwork,
    geometry: Mapping[str, Sequence[GeometrySample]],
    config: DeliveryConfig,
    *,
    compute_s: Mapping[int, float],
    receiver_id: str = "ground",
    upload_budget_s: float | None = None,
) -> dict[str, Any]:
    """训练与分组网络共用事件时钟，使用理想模型分发和配置的本地训练时长。

    实际训练权重保留在进程内，网络仿真按张量载荷字节计量。只有接收端
    完整交付事件可释放该更新，ACK 状态不决定接收端是否已经得到数据。
    """
    if not train_loaders or set(train_loaders) != set(compute_s):
        raise ValueError("每个训练客户端须配置计算时间")
    if upload_budget_s is not None:
        finite(upload_budget_s, "upload_budget_s", 0)
        if upload_budget_s == 0 or isinstance(upload_budget_s, bool):
            raise ValueError("上传预算必须为正秒数")
    for client_id, seconds in compute_s.items():
        finite(seconds, f"compute_s[{client_id}]", 0)
        if seconds >= config.round_s:
            raise ValueError("本地训练时长必须小于批次传输期限")

    horizon_s = config.rounds * config.round_s
    sync = SyncWeightedAggregator(min_updates=config.min_updates)
    buffered = BufferAggregator(buffer_size=config.buffer_size)
    version = 0
    round_index = 0
    pending: dict[str, ClientUpdate] = {}
    ready: list[tuple[str, ClientUpdate, float]] = []
    aggregated: dict[str, int] = {}
    jobs: list[dict[str, Any]] = []
    history = [
        {
            "time_s": 0.0,
            "version": 0,
            "message_ids": [],
            "clients": [],
            **evaluator.evaluate(model, test_loader, 0),
        }
    ]
    checkpoints = []

    def weights() -> list[Any]:
        return [parameter.detach().clone() for parameter in model.parameters()]

    def launch(time_s: float) -> list[FlowMessage]:
        snapshot = weights()
        messages = []
        batch_end = (round_index + 1) * config.round_s
        for client_id in sorted(train_loaders):
            update = trainer.train(
                client_id, model, train_loaders[client_id], snapshot, round_index
            )
            update.base_version = version
            if len(update.weights) != len(snapshot):
                raise ValueError("本地更新与全局模型的参数数量不匹配")
            tensors = update.weights
            if config.mode == "buffered":
                tensors = [old - new for old, new in zip(snapshot, update.weights)]
                update.model_delta = tensors
            size_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
            identity = f"round-{round_index}-client-{client_id}"
            created_s = time_s + compute_s[client_id]
            deadline = (
                batch_end
                if upload_budget_s is None
                else min(batch_end, created_s + upload_budget_s)
            )
            flow = f"sat-{client_id}"
            messages.append(
                FlowMessage(
                    flow, flow, receiver_id, Message(identity, size_bytes, created_s, deadline)
                )
            )
            pending[identity] = update
            jobs.append(
                {
                    "message_id": identity,
                    "round": round_index,
                    "client_id": client_id,
                    "base_version": version,
                    "ready_s": created_s,
                    "deadline_s": deadline,
                    "payload_bytes": size_bytes,
                    "train_samples": update.data_size,
                    "train_loss": update.train_loss,
                }
            )
        return messages

    def aggregate(time_s: float, batch: list[tuple[str, ClientUpdate, float]]) -> None:
        nonlocal version
        updates = [update for _, update, _ in batch]
        aggregator = sync if config.mode == "sync" else buffered
        next_weights = aggregator.aggregate(weights(), updates, version)
        for parameter, next_weight in zip(model.parameters(), next_weights):
            parameter.detach().copy_(next_weight)
        previous_version = version
        version += 1
        ids = [identity for identity, _, _ in batch]
        aggregated.update(dict.fromkeys(ids, version))
        history.append(
            {
                "time_s": time_s,
                "version": version,
                "message_ids": ids,
                "clients": [update.client_id for update in updates],
                "delivery_times_s": [arrival for _, _, arrival in batch],
                "staleness_versions": [
                    previous_version - update.base_version for update in updates
                ],
                **evaluator.evaluate(model, test_loader, version),
            }
        )

    def application(kind: str, time_s: float, identity: str | None) -> list[FlowMessage]:
        nonlocal round_index
        if kind == "delivered":
            if identity is None:
                raise ValueError("交付事件缺少消息 ID")
            update = pending.pop(identity)
            ready.append((identity, update, time_s))
            if config.mode == "buffered":
                buffered.add_update(update)
                if buffered.should_aggregate([], version):
                    aggregate(time_s, ready[: config.buffer_size])
                    del ready[: config.buffer_size]
            return []

        if config.mode == "sync":
            if sync.should_aggregate([update for _, update, _ in ready], version):
                aggregate(time_s, ready)
            ready.clear()
        pending.clear()
        checkpoints.append(
            {
                "time_s": time_s,
                "version": version,
                "accuracy": history[-1]["accuracy"],
                "loss": history[-1]["loss"],
            }
        )
        round_index += 1
        return launch(time_s) if round_index < config.rounds else []

    result = network.run(
        launch(0.0),
        geometry,
        horizon_s,
        application_times_s=[index * config.round_s for index in range(1, config.rounds + 1)],
        on_application_event=application,
    )
    update_rows = [
        {
            **job,
            **result.messages[job["message_id"]],
            "aggregated_version": aggregated.get(job["message_id"]),
        }
        for job in jobs
    ]
    delivered = sum(row["status"] == "delivered" for row in update_rows)
    return {
        "config": config.to_dict(),
        "horizon_s": horizon_s,
        "compute_s": dict(compute_s),
        "receiver_id": receiver_id,
        "upload_budget_s": upload_budget_s,
        "downlink_model": "ideal_snapshot_at_round_start",
        "payload_model": "raw_tensor_bytes",
        "history": history,
        "checkpoints": checkpoints,
        "updates": update_rows,
        "summary": {
            "trained": len(jobs),
            "delivered": delivered,
            "aggregated_updates": len(aggregated),
            "aggregations": version,
            "delivered_without_aggregation": delivered - len(aggregated),
            "final_accuracy": history[-1]["accuracy"],
            "final_loss": history[-1]["loss"],
        },
        "communication": {"metrics": result.metrics, "events": result.events},
    }
