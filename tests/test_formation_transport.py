"""独立核对每一跳、建链与传播、带宽竞争、预约和训练时钟。"""

from dataclasses import replace
import math

import pytest

from fl_space.communication import FlowMessage, Message, PacketNetworkResult
from fl_space.formation import (
    FormationSatellite,
    OpticalNetwork,
    analyze_formation,
    example_plan,
)


def chain(*, capture=0, extra=False):
    base = example_plan("clockwork")
    return replace(
        base,
        satellites=tuple(FormationSatellite(i, 0, (i - 1) * 2) for i in (1, 2, 3)),
        communication=replace(base.communication, acquisition_s=capture, rate_cap_gbps=1),
        links=((1, 2), (2, 3), (1, 3)) if extra else ((1, 2), (2, 3)),
    )


def flow(key="a", source=1, target=3, size=125_000_000, created=0, deadline=10):
    return FlowMessage(
        f"sat-{source}", f"sat-{source}", f"sat-{target}", Message(key, size, created, deadline)
    )


def test_store_forward_receipt_exactly_at_deadline_and_aggregate_first():
    plan = chain(capture=2)
    transport = OpticalNetwork(plan, relay_s=0.01)
    result = transport.run([flow()], {}, 10)
    assert PacketNetworkResult.from_dict(result.to_dict()) == result
    row = result.messages["a"]
    # 每跳 1 Gbit，速率 1 Gb/s，两个相邻等长弦段。用快照复核传播速度。
    snapshot = analyze_formation(replace(plan, time_s=3))
    distance = snapshot["links"][0]["distance_km"]
    propagation = distance / 299792.458
    assert row["arrival_s"] == pytest.approx(2 + 2 * (1 + propagation) + 0.01)
    assert row["path"] == [1, 2, 3]
    assert result.metrics["hop_payload_bytes"] == 250_000_000
    assert result.metrics["unique_delivered_bytes"] == 125_000_000
    deadline = row["arrival_s"]
    calls = []

    def callback(kind, time, key):
        calls.append((kind, time, key))
        return []

    transport.run(
        [flow(deadline=deadline)],
        {},
        deadline,
        application_times_s=[deadline],
        on_application_event=callback,
    )
    assert calls == [("delivered", deadline, "a"), ("clock", deadline, None)]
    missed = transport.run([flow(deadline=deadline - 1e-8)], {}, 10)
    assert missed.messages["a"]["delivered_bytes"] == 0
    assert missed.metrics["hop_payload_bytes"] == 0


def test_relay_waits_for_later_contact_and_fills_available_gap():
    net = OpticalNetwork(chain())
    net.windows[2, 3] = [(0, 1, 1e9), (5, 10, 1e9)]
    # 较晚提交的小消息可以在已预约的第二跳之前通过，不必等到第六秒。
    timeline = net.run([flow(), flow("b", 3, 2, 125_000, 0.1, 1)], {}, 10)
    assert timeline.messages["a"]["arrival_s"] > 6
    assert timeline.messages["b"]["arrival_s"] < 1
    assert [event["time_s"] for event in timeline.events if event["kind"] == "hop"] == [0, 0.1, 5]
    assert net.run([flow()], {}, 10, failed_edge=(1, 2)).metrics["unique_delivered_bytes"] == 0


def test_adjacent_rate_segments_integrate_but_disjoint_windows_never_merge():
    net = OpticalNetwork(chain())
    net.windows[1, 2] = [(0, 0.5, 1e9), (0.5, 1, 2e9)]
    assert net.run([flow(target=2)], {}, 10).events[0]["sent_s"] == pytest.approx(0.75)
    net.windows[1, 2] = [(0, 0.5, 1e9), (1, 1.6, 1e9)]
    assert net.run([flow(target=2)], {}, 10).metrics["unique_delivered_bytes"] == 0
    net.windows[1, 2].append((2, 4, 1e9))
    assert net.run([flow(target=2)], {}, 10).events[0]["time_s"] == 2
    # 截止前发完，最后一比特到达前已失去接收端的窗口。
    net.windows[1, 2] = [(0, 1.000001, 1e9)]
    assert net.run([flow(target=2)], {}, 10).metrics["unique_delivered_bytes"] == 0


def test_counter_direction_contention_and_failed_reservation_release():
    net = OpticalNetwork(chain())
    result = net.run(
        [flow(target=2), flow("b", 2, 1, deadline=1.1), flow("c", 2, 1, deadline=3)], {}, 10
    )
    assert result.messages["b"]["status"] == "no_route_before_deadline"
    assert result.messages["c"]["arrival_s"] == pytest.approx(result.messages["a"]["arrival_s"] * 2)
    assert result.metrics["unique_delivered_bytes"] == 250_000_000
    ring = OpticalNetwork(chain(extra=True))
    assert ring.run([flow()], {}, 10).messages["a"]["path"] == [1, 3]
    assert ring.run([flow()], {}, 10, failed_edge=(1, 3)).messages["a"]["path"] == [1, 2, 3]


def test_invalid_delivery_contracts_are_rejected():
    net = OpticalNetwork(chain())
    for messages in (
        [flow(), flow()],
        [flow(target=9)],
        [flow(deadline=11)],
        [flow(deadline=None)],
    ):
        with pytest.raises(ValueError):
            net.run(messages, {}, 10)
    with pytest.raises(ValueError):
        net.run([flow()], {"a": []}, 10)
    with pytest.raises(ValueError):
        net.run([flow()], {}, net.duration_s + 1)
    with pytest.raises(ValueError):
        net.run([flow()], {}, 10, failed_edge=(1, 3))
    with pytest.raises(ValueError):
        OpticalNetwork(chain(), relay_s=math.inf)
    with pytest.raises(ValueError):
        net.run(
            [flow()],
            {},
            10,
            application_times_s=[1],
            on_application_event=lambda *_: [flow("back")],
        )
