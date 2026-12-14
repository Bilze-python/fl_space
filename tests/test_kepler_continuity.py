"""开普勒轨道地固坐标在纬度幅角象限边界处的回归测试。"""

import math

import pytest

from fl_space.environment import CelestialBody
from fl_space.orbit import KeplerOrbit, OrbitalElements, create_circular_orbit


@pytest.mark.parametrize("inclination_deg", [0.0, 53.0, 90.0, 120.0, 180.0])
@pytest.mark.parametrize("boundary_deg", [90.0, 270.0])
def test_ecef_is_continuous_at_quarter_orbit(inclination_deg, boundary_deg):
    earth = CelestialBody.earth()
    offsets_deg = [-1e-6, 0.0, 1e-6]
    orbits = [
        create_circular_orbit(550.0, inclination_deg, 35.0, boundary_deg + offset, earth)
        for offset in offsets_deg
    ]
    positions_km = [orbit.ecef_at_time(0.0) for orbit in orbits]
    expected_km = 2 * orbits[0].orbit_radius_km * math.sin(math.radians(1e-6) / 2)

    assert math.dist(positions_km[0], positions_km[1]) == pytest.approx(expected_km, abs=1e-8)
    assert math.dist(positions_km[1], positions_km[2]) == pytest.approx(expected_km, abs=1e-8)


def test_plane_axes_follow_the_earth_rotation():
    earth = CelestialBody.earth()
    orbit = create_circular_orbit(550.0, 120.0, 60.0, 0.0, earth)
    quarter_day_min = earth.rotation_period_hours * 60 / 4
    node, transverse = orbit.plane_axes_ecef_at_time(quarter_day_min)

    assert node == pytest.approx((math.sqrt(3) / 2, -0.5, 0.0))
    assert math.hypot(*transverse) == pytest.approx(1.0)
    assert sum(left * right for left, right in zip(node, transverse)) == pytest.approx(0.0)
    assert transverse[2] == pytest.approx(math.sqrt(3) / 2)


def test_retrograde_ellipse_uses_perigee_offset_and_instantaneous_radius():
    orbit = KeplerOrbit(
        OrbitalElements(
            semi_major_axis_km=8000.0,
            eccentricity=0.2,
            inclination_deg=120.0,
            raan_deg=30.0,
            arg_perigee_deg=45.0,
            true_anomaly_deg=45.0,
        ),
        CelestialBody.earth(),
    )
    radius_km = 8000.0 * (1 - 0.2**2) / (1 + 0.2 / math.sqrt(2))

    assert orbit.ecef_at_time(0.0) == pytest.approx(
        (radius_km / 4, -radius_km * math.sqrt(3) / 4, radius_km * math.sqrt(3) / 2)
    )
    assert orbit.position_at_time_deg(0.0) == pytest.approx((60.0, -60.0))
