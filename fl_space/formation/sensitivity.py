"""在冻结编队上比较两种传播口径，检查星对距离和物理速率判别的敏感性。"""

from __future__ import annotations

from datetime import date
from itertools import combinations
import math
from typing import Any

from fl_space.communication import orbit_position_provider
from fl_space.environment import CelestialBody

from .analysis import _satellite_orbits
from .models import FormationPlan
from .network import LinkSchedule, physical_rate


def compare_propagators(plan: FormationPlan, *, samples: int = 288) -> dict[str, Any]:
    """以相同名义角度和平均运动初始化合成 SGP4 平根数，仅比较星间标量。

    SGP4 在 TEME 中给出 km，Kepler 在 ECEF 中给出 m。忽略极移时，绕 z 轴旋转
    不改变星间距离与 WGS84 椭球遮挡。不得据此直接比较两套坐标或星下点。
    """
    import sgp4
    from sgp4.api import SGP4_ERRORS, WGS72, Satrec

    if plan.communication is None or type(samples) is not int or not 2 <= samples <= 2880:
        raise ValueError("必须有通信模型且采样数在 2 至 2880 之间")
    epoch = date(2025, 1, 1)
    days = (epoch - date(1949, 12, 31)).days
    orbits = _satellite_orbits(plan, CelestialBody.earth())
    reference = {node: orbit_position_provider(orbit) for node, orbit in orbits.items()}
    duration = next(iter(orbits.values())).period_min * 60
    waveforms = LinkSchedule(plan, orbits, 0).waveforms
    satellites = {}
    for index, sat in enumerate(plan.satellites, 1):
        propagator = Satrec()
        propagator.sgp4init(
            WGS72,
            "i",
            index,
            float(days),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            math.radians(plan.inclination_for_plane(sat.plane)),
            math.radians(sat.phase_deg),
            orbits[sat.id].mean_motion_rad_per_min,
            math.radians(plan.planes[sat.plane]),
        )
        satellites[sat.id] = propagator
    pairs = list(combinations(sorted(orbits), 2))
    options = (plan.max_link_distance_km * 1000, plan.communication.rate_cap_gbps, waveforms)
    square = peak = 0.0
    eligibility = different_rate = deployed = 0
    closest = math.inf
    selected = set(plan.links)
    for i in range(samples):
        t = i * duration / samples
        nominal = {node: provider(t) for node, provider in reference.items()}
        perturbed = {}
        for node, satrec in satellites.items():
            error, pos, _ = satrec.sgp4_tsince(t / 60)
            if error or not all(math.isfinite(x) for x in pos):
                raise ValueError(SGP4_ERRORS.get(error, "SGP4 位置无效"))
            perturbed[node] = tuple(x * 1000 for x in pos)
        for a, b in pairs:
            distance = math.dist(perturbed[a], perturbed[b])
            closest = min(closest, distance)
            delta = abs(math.dist(nominal[a], nominal[b]) - distance)
            square += delta**2
            peak = max(peak, delta)
            expected = physical_rate(nominal[a], nominal[b], *options) or 0
            observed = physical_rate(perturbed[a], perturbed[b], *options) or 0
            eligibility += bool(expected) != bool(observed)
            different_rate += expected != observed
            if (a, b) in selected and expected != observed:
                deployed += 1
    count = samples * len(pairs)
    return {
        "version": sgp4.__version__,
        "source": "synthetic_mean_elements_not_flight_data",
        "reference": "https://celestrak.org/publications/AIAA/2006-6753/",
        "epoch_utc": epoch.isoformat() + "T00:00:00Z",
        "gravity": "WGS72",
        "bstar": 0,
        "samples": samples,
        "sample_step_s": duration / samples,
        "pair_samples": count,
        "distance_rmse_m": math.sqrt(square / count),
        "max_abs_distance_delta_m": peak,
        "sgp4_sampled_minimum_m": closest,
        "eligibility_changes": eligibility,
        "rate_changes": different_rate,
        "deployed_pair_samples": samples * len(selected),
        "deployed_rate_changes": deployed,
        "scope": "before terminal allocation and acquisition",
    }
