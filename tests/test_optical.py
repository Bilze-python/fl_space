"""AsterMind 表 1 的单向光链路预算、误码门限和物理边界回归。"""

from dataclasses import replace
import json
import math

import pytest

from fl_space.communication import OpticalTerminal, orbit_position_provider
from fl_space.environment import CelestialBody
from fl_space.orbit import create_circular_orbit


def test_reference_terminal_replays_at_1000_km():
    terminal = OpticalTerminal()
    report = terminal.budget(1_000_000, 1000)
    # 独立按式 (4)–(7) 的 SI 量纲计算，接收功率按每个波长计。
    assert report["received_power_w"] == pytest.approx(2.2519275551e-6, rel=1e-9)
    assert report["snr_db"] == pytest.approx(14.1562813484)
    assert report["ber"] == pytest.approx(1.8013190551e-4)
    assert report["modulation_order"] == 8
    assert report["rate_gbps"] == 612
    config = json.loads(json.dumps(terminal.to_dict()))
    assert OpticalTerminal.from_dict(config).budget(1_000_000, 1000) == report


def test_range_thresholds_match_forward_budget_and_pointing_loss():
    terminal = OpticalTerminal()
    ranges = terminal.modulation_ranges_m()
    assert ranges == pytest.approx({16: 819068.033, 8: 1180024.178, 4: 1772959.732})
    assert terminal.max_range_m() == ranges[4]
    for order, distance_m in ranges.items():
        on_boundary = terminal.budget(distance_m, 1000)
        assert on_boundary["modulation_order"] == order
        assert on_boundary["ber"] == pytest.approx(terminal.ber_threshold)
        assert terminal.budget(distance_m + 0.01, 1000)["modulation_order"] < order
    pointing = replace(terminal, pointing_error_urad=5)
    assert pointing.max_range_m() < terminal.max_range_m()
    assert pointing.budget(1_500_000, 1000)["snr_margin_db"] < 0
    assert pointing.budget(1_500_000, 1000)["rate_gbps"] == 0


def test_near_field_cap_and_extreme_misalignment_are_finite():
    terminal = OpticalTerminal()
    report = terminal.budget(1000, 400)
    assert report["collection_capped"]
    assert report["received_power_w"] == pytest.approx(2.5 * 0.7 * 10 ** (-13 / 10))
    assert report["physical_rate_gbps"] == 816
    assert report["rate_gbps"] == 400
    misaligned = replace(terminal, pointing_error_urad=1e6)
    assert misaligned.max_range_m() == 0
    failed = misaligned.budget(1000, 1000)
    assert failed["modulation_order"] == failed["rate_gbps"] == 0
    assert failed["ber"] > terminal.ber_threshold
    json.dumps(failed, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pointing_error_urad", -0.001),
        ("wavelength_m", math.inf),
        ("symbol_rate_gbaud", math.nan),
        ("polarizations", True),
        ("wavelength_channels", 2.5),
        ("ber_threshold", 0),
        ("modulation_orders", [4, 16, 8]),
        ("optical_efficiency", 1.01),
        ("fec_fraction", 1),
    ],
)
def test_rejects_invalid_terminal_and_budget_inputs(field, value):
    with pytest.raises(ValueError):
        OpticalTerminal.from_dict({field: value})


@pytest.mark.parametrize("value", [0, True, -1, math.inf, math.nan, "10"])
def test_rejects_invalid_distance_or_cap(value):
    terminal = OpticalTerminal()
    with pytest.raises(ValueError):
        terminal.budget(value, 1000)
    with pytest.raises(ValueError):
        terminal.budget(1000, value)


def test_kepler_coplanar_spacing_is_in_meters_and_keeps_rate():
    earth = CelestialBody.earth()
    first, second = [
        orbit_position_provider(create_circular_orbit(550, 53, 0, phase, earth)) for phase in (0, 8)
    ]
    terminal = OpticalTerminal()
    for time_s in (0, 1234.5, 5400):
        distance_m = math.dist(first(time_s), second(time_s))
        assert 900_000 < distance_m < 1_000_000
        assert terminal.budget(distance_m, 1000)["rate_gbps"] == 612
