"""编队实验的版本化论文参数、缩比样例与可复算记录。"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from typing import Any

from fl_space.communication.geometry import LOS_SURFACE_THRESHOLD, WGS84_A_M, WGS84_B_M
from fl_space.communication.optical import PLANCK_J_S, OpticalTerminal
from fl_space.communication.rf_channel import LIGHT_SPEED_MPS
from fl_space.environment import CelestialBody

from .models import FormationCommunication, FormationPlan, FormationSatellite
from .network import COINCIDENCE_TOLERANCE_M, EVENT_TIME_DECIMALS

PROFILES = {
    "astermind": {
        "label": "AsterMind · 光链路预算",
        "source_url": "https://arxiv.org/html/2611.35599v1#S4.SS4",
        "description": "表 1 的光终端，参考表 8 的 2 秒捕获。样例沿轨间距 1 km，四星首尾闭环边约 3 km。",
        "communication": FormationCommunication("astermind", 2, 400, 2, 8),
        "source_fields": {
            "terminal": "Table 1, Eq. 4–8",
            "symbol_rate_mode": "Table 1, fixed or adaptive",
            "rate_cap_gbps": "§7.1.3 Ring400",
            "terminals_per_satellite": "Table 8 ring terminals, applied to every satellite (assumption)",
            "acquisition_s": "Table 8",
            "payload_mb": "SpaceFL probe (assumption)",
            "pointing_error_urad": "Table 1",
            "example_orbit": "Table 8, one 550 km / 53 deg cell; 1 km along-track spacing from Table 7, closing chord ~3 km",
        },
    },
    "clockwork": {
        "label": "Clockwork · 固定速率",
        "source_url": "https://arxiv.org/html/2611.00909v1#S6.SS1",
        "description": "表 I 的 100 Gb/s 星间链路。样例取 Star 壳层的一个轨道面，16 星，561 km，倾角 87°。",
        "communication": FormationCommunication("clockwork", 4, 100, 0, 8),
        "source_fields": {
            "rate_cap_gbps": "Table I",
            "terminals_per_satellite": "Table I +Grid degree (assumption)",
            "acquisition_s": "§III-A fixed links (assumption)",
            "payload_mb": "§VI-A2 input image",
            "example_orbit": "Table I, one of 12 Star planes; only the in-plane ring is retained",
        },
    },
}


def example_plan(profile: str) -> FormationPlan:
    """构造根据论文部分参数缩比的同高度圆轨道示例。"""
    if profile not in PROFILES:
        raise ValueError("未知的通信模型")
    if profile == "astermind":
        count, altitude, inclination = 4, 550, 53
        # 按弧长设置相邻沿轨间距，闭环的首尾弦长由后端几何计算。
        spacing = math.degrees(1.0 / (CelestialBody.earth().radius_km + altitude))
    else:
        count, altitude, inclination = 16, 561, 87
        spacing = 360 / count
    return FormationPlan(
        altitude_km=altitude,
        inclination_deg=inclination,
        time_s=5,
        max_link_distance_km=3500,
        planes=(0,),
        satellites=tuple(
            FormationSatellite(i + 1, 0, (120 + i * spacing) % 360) for i in range(count)
        ),
        links=tuple((i + 1, (i + 1) % count + 1) for i in range(count)),
        communication=PROFILES[profile]["communication"],
    )


def communication_profiles() -> list[dict[str, Any]]:
    """生成页面、API 和离线实验共用的参数目录。"""
    return [
        {
            **spec,
            "id": key,
            "communication": spec["communication"].to_dict(),
            "example_plan": example_plan(key).to_dict(),
        }
        for key, spec in PROFILES.items()
    ]


def _normalize(value: Any) -> Any:
    # 浏览器 JSON.stringify 会把 1.0 和 -0.0 写成 1 和 0。
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def experiment_record(plan: FormationPlan, **settings: Any) -> dict[str, Any]:
    """以解析后的输入、算法版本和物理常量生成跨 JSON 往返稳定的标识。"""
    earth = CelestialBody.earth()
    record: dict[str, Any] = {
        "model_version": "formation-2.0",
        "orbit": "kepler_circular",
        "earth_radius_km": earth.radius_km,
        "earth_gm_km3_s2": earth.GM,
        "earth_rotation_period_h": earth.rotation_period_hours,
        "visibility": "WGS84 line of sight + range",
        "wgs84_axes_m": [WGS84_A_M, WGS84_B_M],
        "los_threshold_squared": LOS_SURFACE_THRESHOLD,
        "distance_tolerance_m": COINCIDENCE_TOLERANCE_M,
        "speed_of_light_mps": LIGHT_SPEED_MPS,
        "seed": None,
        "deterministic": True,
        "settings": settings,
    }
    config = plan.communication
    if config:
        spec = PROFILES[config.profile]
        reference = spec["communication"].to_dict()
        record.update(
            source_url=spec["source_url"],
            source_fields=spec["source_fields"].copy(),
            reference=reference,
            overrides={k: v for k, v in config.to_dict().items() if reference[k] != v},
            policy="retain feasible terminals, then shortest distance and endpoint IDs",
            initial_state="cold start at t=0 s",
            geometry_event_resolution_s=10**-EVENT_TIME_DECIMALS,
            limb_solver="WGS84 tangent polynomial with segment check",
            probe="one isolated transfer per active edge, decimal MB, instantaneous rate",
            scope="SpaceFL formation with selected paper parameters",
        )
        if config.profile == "astermind":
            record["planck_j_s"] = PLANCK_J_S
            record["terminal"] = OpticalTerminal(
                pointing_error_urad=config.pointing_error_urad
            ).to_dict()
            record["symbol_rates_gbaud"] = list(config.symbol_rates_gbaud)
            if config.symbol_rate_mode == "adaptive":
                del record["terminal"]["symbol_rate_gbaud"]
                record["waveform_policy"] = (
                    "highest capped rate, then highest physical rate, then lowest BER; "
                    "instantaneous adaptation without reacquisition"
                )
    canonical = replace(plan, satellites=tuple(sorted(plan.satellites, key=lambda sat: sat.id)))
    encoded = json.dumps(
        _normalize([canonical.to_dict(), record]),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    record["config_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return record
