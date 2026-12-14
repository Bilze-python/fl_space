"""星间光链路的一阶预算，参考 AsterMind V1 表 1 及式 (4)–(8)。

https://arxiv.org/html/2611.35599v1#S4.SS4
以固定符号率按误码率选调制，等功率分波长和偏振。视线、捕获、终端占用
由调用方处理。短距离对几何收集率作能量上限近似，未求解近场衍射。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
from statistics import NormalDist
from typing import Any

from .models import Serializable
from .rf_channel import LIGHT_SPEED_MPS

PLANCK_J_S = 6.62607015e-34
MODULATION_ORDERS = (16, 8, 4)
ADAPTIVE_SYMBOL_RATES_GBAUD = (20, 30, 40, 50, 60)


def _in_range(value: float, name: str, lower: float, upper: float) -> None:
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"{name} 必须在 [{lower:g}, {upper:g}] 内")


def _ber_factor(order: int) -> float:
    """式 (6) 中标准正态右尾概率的系数。"""
    return 2 * (1 - 1 / math.sqrt(order)) / math.log2(order)


@dataclass(frozen=True)
class OpticalTerminal(Serializable):
    """AsterMind 表 1 的固定符号率激光终端，速率统一为单向十进制 Gbit/s。"""

    transmit_power_w: float = 5.0
    tx_aperture_m: float = 0.10
    rx_aperture_m: float = 0.10
    wavelength_m: float = 1.55e-6
    beam_waist_m: float = 0.05
    optical_efficiency: float = 0.7
    pointing_error_urad: float = 0.0
    margin_db: float = 7.0
    wdm_loss_db: float = 6.0
    wavelength_channels: int = 2
    polarizations: int = 2
    symbol_rate_gbaud: float = 60.0
    noise_figure_db: float = 7.5
    ber_threshold: float = 1e-3
    fec_fraction: float = 0.15
    modulation_orders: tuple[int, ...] = MODULATION_ORDERS

    def __post_init__(self) -> None:
        for name in (
            "transmit_power_w",
            "tx_aperture_m",
            "rx_aperture_m",
            "wavelength_m",
            "beam_waist_m",
            "symbol_rate_gbaud",
        ):
            _in_range(getattr(self, name), name, 1e-12, 1e9)
        for name in ("margin_db", "wdm_loss_db", "noise_figure_db"):
            _in_range(getattr(self, name), name, 0, 1e3)
        _in_range(self.pointing_error_urad, "pointing_error_urad", 0, 1e6)
        _in_range(self.optical_efficiency, "optical_efficiency", 1e-12, 1)
        _in_range(self.ber_threshold, "ber_threshold", 1e-15, 0.1)
        _in_range(self.fec_fraction, "fec_fraction", 0, 1)
        if self.fec_fraction == 1:
            raise ValueError("fec_fraction 必须小于 1")
        if type(self.wavelength_channels) is not int or not 1 <= self.wavelength_channels <= 65536:
            raise ValueError("wavelength_channels 必须为正整数且不超过 65536")
        if type(self.polarizations) is not int or self.polarizations not in (1, 2):
            raise ValueError("polarizations 必须为 1 或 2")
        if (
            not isinstance(self.modulation_orders, (tuple, list))
            or tuple(self.modulation_orders) != MODULATION_ORDERS
            or any(type(order) is not int for order in self.modulation_orders)
        ):
            raise ValueError("固定符号率模式按 16、8、4 的顺序选择调制")
        object.__setattr__(self, "modulation_orders", MODULATION_ORDERS)

    def to_dict(self) -> dict[str, Any]:
        """导出计算参数及调制优先级，支持 JSON 往返。"""
        return {**super().to_dict(), "modulation_orders": list(self.modulation_orders)}

    @cached_property
    def pointing_loss_db(self) -> float:
        """高斯束指向损耗。角误差由微弧度转为弧度，发散角为波长除以 π 倍束腰。"""
        divergence_rad = self.wavelength_m / (math.pi * self.beam_waist_m)
        return 20 / math.log(10) * (self.pointing_error_urad * 1e-6 / divergence_rad) ** 2

    @cached_property
    def _collection_distance_m(self) -> float:
        # 式 (4) 的收集比例因子为 (π D_t D_r / (4 λ d))²，至多收集全部入射功率。
        return math.pi * self.tx_aperture_m * self.rx_aperture_m / (4 * self.wavelength_m)

    @cached_property
    def _peak_received_dbw(self) -> float:
        return (
            10
            * math.log10(self.transmit_power_w * self.optical_efficiency / self.wavelength_channels)
            - self.pointing_loss_db
            - self.margin_db
            - self.wdm_loss_db
        )

    @cached_property
    def _noise_dbw(self) -> float:
        # 式 (5)，高增益放大器的信号与自发辐射拍频噪声近似。
        photon_energy_j = PLANCK_J_S * LIGHT_SPEED_MPS / self.wavelength_m
        noise_w = self.polarizations * photon_energy_j * self.symbol_rate_gbaud * 1e9
        return 10 * math.log10(noise_w) + self.noise_figure_db

    @cached_property
    def _required_snr_db(self) -> dict[int, float]:
        # 反解式 (6)。利用 Q^{-1}(p) = -Φ^{-1}(p) 避免在低 BER 下出现 1-p 消减误差。
        thresholds = {}
        for order in self.modulation_orders:
            quantile = NormalDist().inv_cdf(self.ber_threshold / _ber_factor(order))
            thresholds[order] = 10 * math.log10(quantile**2 * (order - 1) / 3)
        return thresholds

    def modulation_ranges_m(self) -> dict[int, float]:
        """返回各阶调制刚好满足 BER 门限的最远距离（米），无法满足时为零。"""
        peak_snr_db = self._peak_received_dbw - self._noise_dbw
        return {
            order: self._collection_distance_m * 10 ** ((peak_snr_db - threshold) / 20)
            if peak_snr_db >= threshold
            else 0.0
            for order, threshold in self._required_snr_db.items()
        }

    def max_range_m(self) -> float:
        """满足任意调制的最大预算距离（米），还需与几何可见窗口取交集。"""
        return max(self.modulation_ranges_m().values())

    def budget(self, distance_m: float, rate_cap_gbps: float) -> dict[str, float | int | bool]:
        """计算单波长接收功率、每偏振 SNR、估计 BER 和限速后的单向净速率。

        rate_cap_gbps 为终端与部署场景上限的较小值。所有调制均不可用时返回
        零速率和零调制阶数，此时 ber 为最低阶调制的误码率估计。
        """
        for name, value in (("distance_m", distance_m), ("rate_cap_gbps", rate_cap_gbps)):
            if type(value) not in (int, float) or not 0 < value <= 1e308:
                raise ValueError(f"{name} 必须是正有限数")
        collection_loss_db = max(
            0.0, 20 * (math.log10(distance_m) - math.log10(self._collection_distance_m))
        )
        received_dbw = self._peak_received_dbw - collection_loss_db
        snr_db = received_dbw - self._noise_dbw
        snr = 10 ** (snr_db / 10)
        selected = 0
        for order in self.modulation_orders:
            ber = _ber_factor(order) * 0.5 * math.erfc(math.sqrt(1.5 * snr / (order - 1)))
            if ber <= self.ber_threshold or math.isclose(ber, self.ber_threshold, rel_tol=1e-12):
                selected = order
                break
        physical_rate_gbps = (
            self.wavelength_channels
            * self.polarizations
            * self.symbol_rate_gbaud
            * math.log2(selected)
            * (1 - self.fec_fraction)
            if selected
            else 0.0
        )
        return {
            "rate_gbps": min(physical_rate_gbps, rate_cap_gbps),
            "symbol_rate_gbaud": self.symbol_rate_gbaud,
            "physical_rate_gbps": physical_rate_gbps,
            "received_power_w": 10 ** (received_dbw / 10),
            "snr_db": snr_db,
            "snr_margin_db": snr_db - self._required_snr_db[4],
            "pointing_loss_db": self.pointing_loss_db,
            "ber": ber,
            "modulation_order": selected,
            "collection_capped": distance_m < self._collection_distance_m,
        }
