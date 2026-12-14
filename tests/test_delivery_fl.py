"""端到端验证真实分组交付、期限顺序和模型版本。"""

import pytest

from fl_space.communication import GeometrySample, PacketNetwork, PacketNetworkConfig, RFConfig
from fl_space.fl.core import ClientUpdate
from fl_space.fl.delivery import DeliveryConfig, train_with_delivery

torch = pytest.importorskip("torch")


class IncrementTrainer:
    def train(self, client_id, model, loader, snapshot, round_num):
        return ClientUpdate(client_id, [weight + 1 for weight in snapshot], 1, 0.0, round_num)


class WeightEvaluator:
    def evaluate(self, model, loader, version):
        return {"accuracy": 0.0, "loss": model.weight.detach().mean().item()}


def run_delivery(config, *, visible=True, parameter_count=1):
    model = torch.nn.Linear(parameter_count, 1, bias=False)
    model.weight.detach().zero_()
    network = PacketNetwork(
        RFConfig(mode="fixed", fixed_rate_bps=256, acquisition_s=0),
        PacketNetworkConfig(slot_s=0.25, packet_bytes=4, header_bytes=0, ack_timeout_s=1),
    )
    # 四字节需传输 0.125 秒，单程传播再耗时 0.125 秒。
    geometry = {
        "sat-0": [GeometrySample(0, config.rounds * config.round_s, 299792458 / 8, visible)]
    }
    return train_with_delivery(
        model,
        {0: None},
        None,
        IncrementTrainer(),
        WeightEvaluator(),
        network,
        geometry,
        config,
        compute_s={0: 0},
    )


def test_receiver_delivery_on_deadline_precedes_sync_aggregation():
    result = run_delivery(DeliveryConfig(rounds=1, round_s=0.25))
    update = result["updates"][0]
    aggregation = result["history"][1]
    assert update["arrival_s"] == aggregation["time_s"] == update["deadline_s"]
    assert update["sender_status"] == "expired"
    assert update["payload_bytes"] == update["delivered_bytes"] == 4
    assert aggregation["message_ids"] == [update["message_id"]]
    assert result["summary"]["final_loss"] == 1


@pytest.mark.parametrize(("visible", "received_bytes"), [(True, 4), (False, 0)])
def test_partial_or_blocked_upload_never_changes_model(visible, received_bytes):
    result = run_delivery(
        DeliveryConfig(rounds=1, round_s=0.25), visible=visible, parameter_count=2
    )
    update = result["updates"][0]
    assert update["status"] == "expired"
    assert update["received_payload_bytes"] == received_bytes
    assert update["aggregated_version"] is None
    assert result["checkpoints"][0]["version"] == 0
    assert result["summary"]["final_loss"] == 0


def test_buffer_spans_batch_boundaries_and_next_train_uses_new_version():
    result = run_delivery(DeliveryConfig(mode="buffered", rounds=3, round_s=0.5, buffer_size=2))
    first, second, third = result["updates"]
    assert [row["base_version"] for row in (first, second, third)] == [0, 0, 1]
    aggregation = result["history"][1]
    assert aggregation["time_s"] == second["arrival_s"] == 0.75
    assert aggregation["message_ids"] == [first["message_id"], second["message_id"]]
    assert [row["version"] for row in result["checkpoints"]] == [0, 1, 1]
    assert third["status"] == "delivered"
    assert third["aggregated_version"] is None
    assert result["summary"]["delivered_without_aggregation"] == 1
    assert result["summary"]["final_loss"] == 1
