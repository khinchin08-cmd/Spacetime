"""
模块三：星地链路预算计算引擎（ITU-R 高保真版）
================================================
LinkBudgetEngine  —  Link Budget Module (High-Fidelity ITU-R)

职责：
  对模块二输出的每个可视事件（VisibilityEvent），
  逐时刻计算接收功率（P_rx）和信噪比（SNR），
  使用 ITU-R 标准传播损耗模型（P.676/P.618/P.840），
  输出满足 SNR 要求的有效通信窗口（CommWindow）。

链路方程：
  L_total = L_fs + A_gas + A_rain + A_cloud
  P_rx (dBW) = P_tx + G_tx(θ) + G_rx - L_total
  N (dBW) = 10·log10(k·T·B) + 30 + NF
  SNR (dB) = P_rx - N

输入：VisibleEvents, LinkBudgetParams, EnvironmentParams
输出：ValidCommWindows（含 avg_snr）
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional

import numpy as np

from .models import (
    CommWindow,
    EnvironmentParams,
    LinkBudgetParams,
    ValidCommWindows,
    VisibilityEvent,
    VisibleEvents,
)
from .module1_scenario import ecef_to_geodetic_batch

logger = logging.getLogger(__name__)

# 玻尔兹曼常数（J/K）
_K_BOLTZMANN: float = 1.38e-23


# ══════════════════════════════════════════════════════════════════════════════
# ITU-R 传播损耗模型
# ══════════════════════════════════════════════════════════════════════════════

def compute_fspl_db(distance_km: float, frequency_ghz: float) -> float:
    """
    自由空间路径损耗（ITU-R）。
    FSPL = 32.44 + 20·log10(d_km) + 20·log10(f_GHz)
    """
    return 32.44 + 20.0 * math.log10(distance_km) + 20.0 * math.log10(frequency_ghz)


def compute_gas_attenuation_p676(
    frequency_ghz: float,
    elevation_deg: float,
    water_vapor_density: float = 7.5,
) -> float:
    """
    ITU-R P.676 大气气体吸收（氧气+水蒸气）。
    简化模型：γ_total = γ_O2 + γ_H2O，斜路径 = γ / sin(el)
    """
    # 氧气吸收系数（dB/km）
    gamma_o2 = 0.0
    if frequency_ghz < 57:
        gamma_o2 = 7.2e-3 * (frequency_ghz ** 2) / ((frequency_ghz ** 2) + 0.34)
    else:
        gamma_o2 = 0.15  # 60 GHz 附近峰值简化

    # 水蒸气吸收系数（dB/km）
    gamma_h2o = water_vapor_density * 0.05 * (frequency_ghz ** 2) / ((frequency_ghz - 22.2) ** 2 + 8.5)

    # 等效路径长度（假设大气层厚度 10 km）
    h_atm = 10.0
    slant_path = h_atm / max(math.sin(math.radians(elevation_deg)), 0.1)

    return (gamma_o2 + gamma_h2o) * slant_path


def compute_rain_attenuation_p618(
    frequency_ghz: float,
    elevation_deg: float,
    rain_rate: float,
) -> float:
    """
    ITU-R P.618 降雨衰减。
    γ_R = k·R^α (dB/km)，斜路径衰减 A_rain = γ_R·L_eff
    """
    # k, α 系数（水平极化近似）
    if frequency_ghz < 10:
        k, alpha = 0.0001, 0.9
    elif frequency_ghz < 20:
        k, alpha = 0.01, 1.1
    else:
        k, alpha = 0.03, 1.2

    gamma_r = k * (rain_rate ** alpha)

    # 有效路径长度（简化：雨层厚度 3 km）
    h_rain = 3.0
    l_eff = h_rain / max(math.sin(math.radians(elevation_deg)), 0.1)

    return gamma_r * l_eff


def compute_cloud_attenuation_p840(
    frequency_ghz: float,
    liquid_water_density: float = 0.5,
) -> float:
    """
    ITU-R P.840 云雾衰减。
    K_l = 0.819·f / (ε'' (1 + η²))，A_cloud ≈ K_l·M·L
    """
    kl = 0.05 + 0.003 * frequency_ghz  # 简化系数
    cloud_thickness = 2.0  # km
    return kl * liquid_water_density * cloud_thickness


def compute_itu_total_loss(
    frequency_ghz: float,
    elevation_deg: float,
    distance_km: float,
    env: EnvironmentParams,
) -> float:
    """
    ITU-R 综合传播损耗。
    L_total = L_fs + A_gas + A_rain + A_cloud
    """
    l_fs = compute_fspl_db(distance_km, frequency_ghz)
    a_gas = compute_gas_attenuation_p676(frequency_ghz, elevation_deg, env.water_vapor_density_gm3)
    a_rain = compute_rain_attenuation_p618(frequency_ghz, elevation_deg, env.rain_rate_001_mmh)
    a_cloud = compute_cloud_attenuation_p840(frequency_ghz, env.liquid_water_density_gm3)

    return l_fs + a_gas + a_rain + a_cloud


def compute_antenna_gain(
    off_boresight_deg: float,
    g_max_dbi: float,
    theta_3db_deg: float = 10.0,
) -> float:
    """
    动态天线增益：G(θ) = G_max - 12·(θ/θ_3dB)²
    """
    ratio = off_boresight_deg / theta_3db_deg
    return g_max_dbi - 12.0 * (ratio ** 2)


def compute_noise_power_dbw(
    bandwidth_hz: float,
    temp_k: float,
    noise_figure_db: float,
) -> float:
    """
    热噪声功率：N = 10·log10(k·T·B) + 30 + NF
    """
    n_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bandwidth_hz) + 30.0 + noise_figure_db
    return n_dbm - 30.0  # dBm → dBW


# ══════════════════════════════════════════════════════════════════════════════
# 主引擎
# ══════════════════════════════════════════════════════════════════════════════

class LinkBudgetEngine:
    """
    模块三：星地链路预算计算引擎（ITU-R 高保真版）。

    使用 ITU-R 标准传播模型计算 SNR，输出满足 SNR 门限的通信窗口。

    Usage::
        engine = LinkBudgetEngine(snr_threshold_db=10.0)
        valid_windows = engine.run(
            visible_events=vis_events,
            link_params=LinkBudgetParams(
                p_tx_dbm=40.0, g_tx_max_dbi=35.0, g_rx_dbi=-2.0,
                frequency_ghz=12.0, bandwidth_hz=20e6, noise_figure_db=5.0
            ),
            env_params=EnvironmentParams(rain_rate_001_mmh=50.0),
            grid_collection=grids,
            ephemeris_list=ephs,
        )
    """

    def __init__(
        self,
        snr_threshold_db: float = 10.0,
        theta_3db_deg: float = 10.0,
    ) -> None:
        """
        Args:
            snr_threshold_db: SNR 门限（dB）
            theta_3db_deg: 天线 3dB 波束宽度（度）
        """
        self.snr_threshold_db = snr_threshold_db
        self.theta_3db_deg = theta_3db_deg
        logger.info(
            f"LinkBudgetEngine 初始化：SNR 门限 = {snr_threshold_db:.1f} dB, "
            f"波束宽度 = {theta_3db_deg}°"
        )

    def evaluate_event(
        self,
        event: VisibilityEvent,
        params: LinkBudgetParams,
        env: EnvironmentParams,
        grid_ecef: np.ndarray,
        sat_ecef_list: List[np.ndarray],
    ) -> Optional[CommWindow]:
        """
        对单个 VisibilityEvent 执行 ITU-R 链路预算计算。

        Returns:
            CommWindow（满足 SNR 门限），或 None（不满足）
        """
        if not event.distances_km or len(sat_ecef_list) != len(event.distances_km):
            return None

        snr_list = []
        prx_list = []

        for i, (d_km, elev_deg) in enumerate(zip(event.distances_km, event.elevations_deg)):
            # 偏离角简化：90° - 仰角
            off_boresight = max(0.0, 90.0 - elev_deg)

            # 动态天线增益
            g_tx_dynamic = compute_antenna_gain(off_boresight, params.g_tx_max_dbi, self.theta_3db_deg)

            # ITU-R 总损耗
            l_total = compute_itu_total_loss(params.frequency_ghz, elev_deg, d_km, env)

            # 接收功率
            prx = params.p_tx_dbw + g_tx_dynamic + params.g_rx_dbi - l_total
            prx_list.append(prx)

            # 噪声功率
            n_dbw = compute_noise_power_dbw(params.bandwidth_hz, params.system_noise_temp_k, params.noise_figure_db)

            # SNR
            snr = prx - n_dbw
            snr_list.append(snr)

        avg_snr = sum(snr_list) / len(snr_list)
        min_snr = min(snr_list)

        if min_snr < self.snr_threshold_db:
            return None

        return CommWindow(
            grid_id=event.grid_id,
            satellite_id=event.satellite_id,
            start_time=event.entry_time,
            end_time=event.exit_time,
            avg_snr=avg_snr,
            avg_prx_dbw=sum(prx_list) / len(prx_list),
            min_prx_dbw=min(prx_list),
            avg_distance_km=sum(event.distances_km) / len(event.distances_km),
            link_margin_db=min_snr - self.snr_threshold_db,
        )

    def run(
        self,
        visible_events: VisibleEvents,
        link_params: LinkBudgetParams,
        env_params: EnvironmentParams,
        grid_collection,
        ephemeris_list,
        weather_provider=None,
    ) -> ValidCommWindows:
        """
        模块三完整流水线（ITU-R 高保真版）。

        Args:
            visible_events: 模块二输出
            link_params: 射频参数
            env_params: 环境参数（默认值，当 weather_provider=None 时使用）
            grid_collection: 网格集合
            ephemeris_list: 卫星星历
            weather_provider: 气象数据提供者（可选，为每个网格获取独立气象）

        Returns:
            ValidCommWindows
        """
        n_in = len(visible_events.events)
        logger.info(f"=== 模块三：ITU-R 链路预算开始，输入 {n_in} 个可视窗口 ===")

        grid_dict = {c.h3_index: c for c in grid_collection.cells}
        sat_dict = {eph.satellite_id: eph for eph in ephemeris_list}

        windows: List[CommWindow] = []
        rejected = 0

        for event in visible_events.events:
            grid_cell = grid_dict.get(event.grid_id)
            eph = sat_dict.get(event.satellite_id)
            if grid_cell is None or eph is None:
                rejected += 1
                continue

            # 获取网格专属气象数据
            if weather_provider is not None:
                env = weather_provider.get_weather(
                    grid_cell.center.lat,
                    grid_cell.center.lon,
                    event.entry_time
                )
            else:
                env = env_params

            sat_ecef_list = [
                min(eph.states, key=lambda s: abs((s.timestamp - ts).total_seconds())).ecef.to_array()
                for ts in event.timestamps
            ]

            cw = self.evaluate_event(event, link_params, env, grid_cell.ecef.to_array(), sat_ecef_list)
            if cw is not None:
                windows.append(cw)
            else:
                rejected += 1

        logger.info(f"=== 模块三完成：{len(windows)} 个有效窗口，{rejected} 个被拒绝 ===")

        return ValidCommWindows(
            windows=windows,
            link_params=link_params,
            rx_threshold_dbw=0.0,
        )
