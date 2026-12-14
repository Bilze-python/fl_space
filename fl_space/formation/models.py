"""圆轨道编队方案的数据契约。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from fl_space.communication.optical import ADAPTIVE_SYMBOL_RATES_GBAUD

PLAN_VERSION = 1
MAX_SATELLITES = 32
MAX_PLANES = 6
MAX_LINKS = MAX_SATELLITES * (MAX_SATELLITES - 1) // 2
MAX_SATELLITE_ID = 2**53 - 1


def _array(value: Any, label: str, minimum: int, maximum: int) -> None:
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{label}需为包含 {minimum} 至 {maximum} 项的数组")


def _number(value: Any, label: str, minimum: float, maximum: float) -> None:
    # 有限范围也会拒绝 NaN 和无穷，同时避免将任意精度整数先转为浮点数。
    if type(value) not in (float, int) or not minimum <= value <= maximum:
        raise ValueError(f"{label}需为 {minimum:g} 至 {maximum:g} 内的数值")


def _angle(value: Any, label: str) -> None:
    if type(value) not in (float, int) or not 0 <= value < 360:
        raise ValueError(f"{label}需为 0° 至 360° 之间的角度（不含 360°）")


def _valid_id(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_SATELLITE_ID


@dataclass(frozen=True)
class FormationCommunication:
    """每星光终端数量、每链路单向速率上限与单次传输探针（十进制 MB）。"""

    profile: str
    terminals_per_satellite: int
    rate_cap_gbps: float
    acquisition_s: float
    payload_mb: float
    pointing_error_urad: float = 0.0
    symbol_rate_mode: str = "fixed"

    def __post_init__(self) -> None:
        if self.profile not in ("astermind", "clockwork"):
            raise ValueError("未知的通信模型")
        if type(self.terminals_per_satellite) is not int or not (
            1 <= self.terminals_per_satellite < MAX_SATELLITES
        ):
            raise ValueError("每星终端数需为 1 至 31 之间的整数")
        _number(self.rate_cap_gbps, "单向速率上限（Gb/s）", 0.001, 1000)
        _number(self.acquisition_s, "建链时间（s）", 0, 120)
        _number(self.payload_mb, "传输量（MB）", 0.001, 10_000)
        _number(self.pointing_error_urad, "指向误差（μrad）", 0, 100)
        if self.profile == "clockwork" and self.pointing_error_urad != 0:
            raise ValueError("固定速率模型的指向误差需设为 0")
        if self.symbol_rate_mode not in ("fixed", "adaptive"):
            raise ValueError("符号率模式需为 fixed 或 adaptive")
        if self.profile == "clockwork" and self.symbol_rate_mode != "fixed":
            raise ValueError("Clockwork 预设仅支持固定链路速率")

    @property
    def symbol_rates_gbaud(self) -> tuple[int, ...]:
        """AsterMind 表 1 的波形候选。直接指定容量的链路不计算波形。"""
        if self.profile == "clockwork":
            return ()
        return ADAPTIVE_SYMBOL_RATES_GBAUD if self.symbol_rate_mode == "adaptive" else (60,)

    def to_dict(self) -> dict[str, Any]:
        """保留全部实验输入，便于按相同条件重算。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> FormationCommunication:
        """拒绝不完整或含有未知参数的通信配置。"""
        fields = cls.__dataclass_fields__.keys()
        # 早期导出的配置仅支持固定符号率。
        if not isinstance(data, dict) or not fields - {"symbol_rate_mode"} <= data.keys() <= fields:
            raise ValueError("通信配置字段不完整或含有未知字段")
        return cls(**data)


@dataclass(frozen=True)
class FormationSatellite:
    """卫星编号、轨道面的零基序号和历元处的初始相位（度）。"""

    id: int
    plane: int
    phase_deg: float

    def __post_init__(self) -> None:
        if not _valid_id(self.id):
            raise ValueError("卫星编号需为浏览器可精确表示的正整数")
        if type(self.plane) is not int or not 0 <= self.plane < MAX_PLANES:
            raise ValueError(f"卫星 {self.id} 的轨道面索引无效")
        _angle(self.phase_deg, f"卫星 {self.id} 的初始相位")

    def to_dict(self) -> dict[str, Any]:
        """导出卫星配置。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> FormationSatellite:
        """解码并校验卫星配置。"""
        if not isinstance(data, dict) or data.keys() != {"id", "plane", "phase_deg"}:
            raise ValueError("卫星需包含 id、plane 和 phase_deg")
        return cls(**data)


@dataclass(frozen=True)
class FormationPlan:
    """同高度的圆轨道编队和待分析的无向星间链路。"""

    altitude_km: float
    inclination_deg: float
    max_link_distance_km: float
    time_s: float
    planes: tuple[float, ...]
    satellites: tuple[FormationSatellite, ...]
    links: tuple[tuple[int, int], ...]
    schema_version: int = PLAN_VERSION
    plane_inclinations_deg: tuple[float, ...] | None = None
    communication: FormationCommunication | None = None

    def __post_init__(self) -> None:
        if self.communication is not None and not isinstance(
            self.communication, FormationCommunication
        ):
            raise ValueError("通信配置格式无效")
        if type(self.schema_version) is not int or self.schema_version != PLAN_VERSION:
            raise ValueError("不支持该编队方案版本")
        _number(self.altitude_km, "轨道高度（km）", 100, 2000)
        _number(self.inclination_deg, "轨道倾角（°）", 0, 180)
        _number(self.max_link_distance_km, "链路距离上限（km）", 1, 20_000)
        _number(self.time_s, "观测时刻（s）", 0, 14_400)
        _array(self.planes, "轨道面", 1, MAX_PLANES)
        _array(self.satellites, "卫星", 2, MAX_SATELLITES)
        _array(self.links, "链路", 0, MAX_LINKS)
        for index, raan_deg in enumerate(self.planes, 1):
            _angle(raan_deg, f"轨道面 {index} 的升交点赤经")
        if self.plane_inclinations_deg is not None:
            plane_count = len(self.planes)
            _array(self.plane_inclinations_deg, "各轨道面的倾角", plane_count, plane_count)
            for index, inclination in enumerate(self.plane_inclinations_deg, 1):
                _number(inclination, f"轨道面 {index} 的倾角（°）", 0, 180)
            object.__setattr__(self, "plane_inclinations_deg", tuple(self.plane_inclinations_deg))

        satellite_ids = set()
        for satellite in self.satellites:
            if not isinstance(satellite, FormationSatellite):
                raise ValueError("卫星配置格式无效")
            if satellite.id in satellite_ids:
                raise ValueError(f"卫星编号 {satellite.id} 重复")
            if satellite.plane >= len(self.planes):
                raise ValueError(f"卫星 {satellite.id} 引用了不存在的轨道面")
            satellite_ids.add(satellite.id)

        normalized_links = set()
        for link in self.links:
            _array(link, "链路端点", 2, 2)
            a, b = link
            if not all(_valid_id(endpoint) and endpoint in satellite_ids for endpoint in link):
                raise ValueError("链路端点需引用已有卫星编号")
            if a == b:
                raise ValueError(f"卫星 {a} 无法连接到自身")
            edge = (min(a, b), max(a, b))
            if edge in normalized_links:
                raise ValueError(f"卫星 {a} 与 {b} 间的链路重复")
            normalized_links.add(edge)

        object.__setattr__(self, "planes", tuple(self.planes))
        object.__setattr__(self, "satellites", tuple(self.satellites))
        object.__setattr__(self, "links", tuple(sorted(normalized_links)))

    def inclination_for_plane(self, index: int) -> float:
        """返回轨道面的倾角（度），旧方案共用全局设置。"""
        if self.plane_inclinations_deg is None:
            return self.inclination_deg
        return self.plane_inclinations_deg[index]

    def to_dict(self) -> dict[str, Any]:
        """导出可直接写入 JSON 的完整方案。"""
        data = {
            "schema_version": self.schema_version,
            "altitude_km": self.altitude_km,
            "inclination_deg": self.inclination_deg,
            "max_link_distance_km": self.max_link_distance_km,
            "time_s": self.time_s,
            "planes": list(self.planes),
            "satellites": [satellite.to_dict() for satellite in self.satellites],
            "links": [list(link) for link in self.links],
        }
        if self.plane_inclinations_deg is not None:
            data["plane_inclinations_deg"] = list(self.plane_inclinations_deg)
        if self.communication is not None:
            data["communication"] = self.communication.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Any) -> FormationPlan:
        """解码并校验完整的编队快照。"""
        fields = cls.__dataclass_fields__.keys()
        required = fields - {"plane_inclinations_deg", "communication"}
        if not isinstance(data, dict) or not required <= data.keys() <= fields:
            raise ValueError("编队方案字段不完整或含有未知字段")
        if "plane_inclinations_deg" in data and data["plane_inclinations_deg"] is None:
            raise ValueError("各轨道面的倾角需为数组")
        _array(data["satellites"], "卫星", 2, MAX_SATELLITES)
        satellites = tuple(
            FormationSatellite.from_dict(satellite) for satellite in data["satellites"]
        )
        values = {**data, "satellites": satellites}
        if "communication" in data:
            values["communication"] = FormationCommunication.from_dict(data["communication"])
        return cls(**values)

    @classmethod
    def default(cls) -> FormationPlan:
        """三个轨道面上的六星样例，包含三角形与链状中继。"""
        return cls(
            altitude_km=550,
            inclination_deg=53,
            max_link_distance_km=3500,
            time_s=0,
            planes=(0, 10, 20),
            satellites=(
                FormationSatellite(1, 0, 122),
                FormationSatellite(2, 0, 145),
                FormationSatellite(3, 1, 137),
                FormationSatellite(4, 1, 161),
                FormationSatellite(5, 2, 154),
                FormationSatellite(6, 2, 177),
            ),
            links=((1, 2), (1, 3), (2, 3), (2, 4), (4, 5), (5, 6)),
        )
