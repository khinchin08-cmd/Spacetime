"""
星地网络覆盖分析系统 — 跨模块数据结构定义
============================================
所有模块间传递的数据类均在此文件定义。
采用标准 dataclasses（无外部依赖），字段注释说明单位与坐标系。

模块数据流：
  Module 1  →  (GridCollection, List[EphemerisSeries])
  Module 2  →  VisibleEvents
  Module 3  →  ValidCommWindows
  Module 4  →  ProvinceReport
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# 基础几何类型
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ECEFCoord:
    """
    地固坐标系（ECEF / Earth-Centered, Earth-Fixed）笛卡尔坐标。
    原点：地心；X 轴：本初子午线与赤道交点；Z 轴：北极方向。
    单位：米（m）。
    """
    x: float   # 米
    y: float   # 米
    z: float   # 米

    def to_array(self) -> np.ndarray:
        """返回 (3,) numpy 向量。"""
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def radius_m(self) -> float:
        """距地心距离（米）。"""
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)


@dataclass
class GeoCoord:
    """
    WGS-84 大地坐标。
    lat: 纬度（°），范围 [-90, 90]
    lon: 经度（°），范围 [-180, 180]
    alt: 大地高（米），相对 WGS-84 椭球面；由 DEM 采样后填充真实地表海拔。
    """
    lat: float          # 度（°）
    lon: float          # 度（°）
    alt: float = 0.0    # 米（m），DEM 采样得到的地面高程


# ══════════════════════════════════════════════════════════════════════════════
# 模块一输出：网格集合 & 卫星星历序列
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GridCell:
    """
    单个 H3 六边形网格单元。

    Fields:
        h3_index  — H3 单元索引字符串（如 "871e35623ffffff"）
        center    — 网格中心大地坐标（含 DEM 高程 alt）
        ecef      — 由 (lat, lon, alt) 转换而来的 ECEF 三维坐标（米）
    """
    h3_index: str       # H3 index string
    center: GeoCoord    # 大地坐标，alt 已由 DEM 填充
    ecef: ECEFCoord     # ECEF 笛卡尔坐标（米）


@dataclass
class GridCollection:
    """
    覆盖分析区域的全部 H3 网格单元集合（模块一主输出之一）。

    Fields:
        cells          — GridCell 列表
        h3_resolution  — H3 分辨率等级（0-15）
        region_name    — 区域名称标签
        total_count    — 自动计算的网格总数
    """
    cells: List[GridCell]
    h3_resolution: int
    region_name: str
    total_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.total_count = len(self.cells)

    # ── 便捷访问方法 ──────────────────────────────────────────────────────────

    def get_ecef_matrix(self) -> np.ndarray:
        """
        返回形状为 (N, 3) 的 ECEF 坐标矩阵，
        行序与 cells 列表保持一致。
        """
        return np.array(
            [[c.ecef.x, c.ecef.y, c.ecef.z] for c in self.cells],
            dtype=np.float64
        )

    def get_geo_matrix(self) -> np.ndarray:
        """
        返回形状为 (N, 3) 的大地坐标矩阵 [lat, lon, alt]。
        """
        return np.array(
            [[c.center.lat, c.center.lon, c.center.alt] for c in self.cells],
            dtype=np.float64
        )

    def get_h3_index_list(self) -> List[str]:
        """返回所有网格索引字符串列表（与 cells 同序）。"""
        return [c.h3_index for c in self.cells]

    def cell_by_index(self, h3_index: str) -> Optional[GridCell]:
        """O(N) 查找，用于小规模调试；大规模请使用外部字典索引。"""
        for c in self.cells:
            if c.h3_index == h3_index:
                return c
        return None


@dataclass
class SatelliteState:
    """
    卫星在单一时刻的状态快照。

    Fields:
        timestamp  — UTC 时刻
        ecef       — ECEF 位置（米），由 SGP4/TEME→ECEF 转换得到
        ecef_vel   — ECEF 速度（米/秒）
    """
    timestamp: datetime
    ecef: ECEFCoord       # 位置，单位：米
    ecef_vel: ECEFCoord   # 速度，单位：米/秒

    @property
    def altitude_km(self) -> float:
        """卫星轨道高度（距地心距离减去 WGS84 平均半径 6371 km）。"""
        return self.ecef.radius_m / 1000.0 - 6371.0


@dataclass
class EphemerisSeries:
    """
    单颗卫星在整个仿真时间窗内的星历时间序列（模块一主输出之二）。

    Fields:
        satellite_id  — 卫星唯一标识（通常取 TLE Name 行 strip 后的结果）
        tle_name      — TLE 名称行（原始字符串）
        tle_line1     — TLE 第一行
        tle_line2     — TLE 第二行
        states        — 按时间升序排列的 SatelliteState 列表
    """
    satellite_id: str
    tle_name: str
    tle_line1: str
    tle_line2: str
    states: List[SatelliteState]  # 按时间升序

    def get_position_matrix(self) -> np.ndarray:
        """
        返回形状为 (T, 3) 的 ECEF 位置矩阵（米），
        T = 时间步数。
        """
        return np.array(
            [[s.ecef.x, s.ecef.y, s.ecef.z] for s in self.states],
            dtype=np.float64
        )

    def get_timestamps(self) -> List[datetime]:
        """返回所有时刻的列表。"""
        return [s.timestamp for s in self.states]


# ══════════════════════════════════════════════════════════════════════════════
# 模块二输出：真实可视事件
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VisibilityEvent:
    """
    单次连续可见窗口（网格 ↔ 卫星）。
    经过三级过滤（波束多边形 → 几何仰角 → 地形遮挡）后，物理上真实可见。

    Fields:
        grid_id          — H3 网格索引
        satellite_id     — 卫星标识
        entry_time       — 可见窗口开始时刻（UTC）
        exit_time        — 可见窗口结束时刻（UTC）
        timestamps       — 窗口内各时间步列表
        distances_km     — 对应各时间步的星地斜距（千米）
        elevations_deg   — 对应各时间步的仰角（度）
    """
    grid_id: str
    satellite_id: str
    entry_time: datetime
    exit_time: datetime
    timestamps: List[datetime]
    distances_km: List[float]
    elevations_deg: List[float]

    @property
    def duration_seconds(self) -> float:
        """可见窗口时长（秒）。"""
        return (self.exit_time - self.entry_time).total_seconds()

    @property
    def avg_elevation_deg(self) -> float:
        """窗口内平均仰角（度）。"""
        return float(np.mean(self.elevations_deg)) if self.elevations_deg else 0.0

    @property
    def min_distance_km(self) -> float:
        """窗口内最近星地距离（千米）。"""
        return float(np.min(self.distances_km)) if self.distances_km else 0.0


@dataclass
class VisibleEvents:
    """
    模块二的全量输出：所有网格-卫星对的真实可视事件列表。

    Fields:
        events             — VisibilityEvent 列表
        min_elevation_deg  — 使用的仰角阈值（度）
        timestep_seconds   — 计算步长（秒）
    """
    events: List[VisibilityEvent]
    min_elevation_deg: float   # 过滤阈值
    timestep_seconds: float    # 计算步长（秒）


# ══════════════════════════════════════════════════════════════════════════════
# 模块三输入参数 & 输出：有效通信窗口
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EnvironmentParams:
    """
    ITU-R 传播模型环境参数。

    Fields:
        rain_rate_001_mmh  — 0.01% 时间超过的降雨率（mm/h），ITU-R P.837
        water_vapor_density_gm3 — 水蒸气密度（g/m³），默认 7.5
        liquid_water_density_gm3 — 云中液态水密度（g/m³），默认 0.5
        temperature_k      — 地面温度（K），默认 290
    """
    rain_rate_001_mmh: float = 50.0           # 降雨率，mm/h
    water_vapor_density_gm3: float = 7.5      # 水蒸气密度，g/m³
    liquid_water_density_gm3: float = 0.5     # 液态水密度，g/m³
    temperature_k: float = 290.0              # 温度，K


@dataclass
class LinkBudgetParams:
    """
    星地链路预算射频参数字典（高保真版）。

    Fields:
        p_tx_dbm           — 发射功率（dBm）
        g_tx_max_dbi       — 最大天线增益（dBi）
        g_rx_dbi           — 接收天线增益（dBi）
        frequency_ghz      — 载波频率（GHz）
        bandwidth_hz       — 信道带宽（Hz）
        noise_figure_db    — 噪声系数（dB）
        system_noise_temp_k — 系统噪声温度（K），默认 290 K
    """
    p_tx_dbm: float               # 发射功率，dBm
    g_tx_max_dbi: float           # 最大发射增益，dBi
    g_rx_dbi: float               # 接收增益，dBi
    frequency_ghz: float          # 载波频率，GHz
    bandwidth_hz: float = 20e6    # 带宽，Hz
    noise_figure_db: float = 5.0  # 噪声系数，dB
    system_noise_temp_k: float = 290.0   # 系统噪声温度，K

    @property
    def p_tx_dbw(self) -> float:
        """发射功率（dBW）。"""
        return self.p_tx_dbm - 30.0

    @property
    def frequency_hz(self) -> float:
        """载波频率（Hz）。"""
        return self.frequency_ghz * 1e9


@dataclass
class CommWindow:
    """
    经链路预算校验后的单个有效通信窗口。

    Fields:
        grid_id          — H3 网格索引
        satellite_id     — 卫星标识
        start_time       — 窗口开始时刻（UTC）
        end_time         — 窗口结束时刻（UTC）
        avg_snr          — 窗口内平均信噪比（dB）
        avg_prx_dbw      — 窗口内平均接收功率（dBW）
        min_prx_dbw      — 窗口内最低接收功率（dBW）
        avg_distance_km  — 窗口内平均斜距（千米）
        link_margin_db   — 链路余量（dB），= min_prx - 解调门限
    """
    grid_id: str
    satellite_id: str
    start_time: datetime
    end_time: datetime
    avg_snr: float             # 平均信噪比，dB
    avg_prx_dbw: float
    min_prx_dbw: float
    avg_distance_km: float
    link_margin_db: float      # 链路余量，dB

    @property
    def duration_seconds(self) -> float:
        """通信窗口时长（秒）。"""
        return (self.end_time - self.start_time).total_seconds()


@dataclass
class ValidCommWindows:
    """
    模块三的全量输出：满足链路预算要求的所有有效通信窗口。

    Fields:
        windows           — CommWindow 列表
        link_params       — 使用的射频参数
        rx_threshold_dbw  — 解调门限接收功率（dBW）
    """
    windows: List[CommWindow]
    link_params: LinkBudgetParams
    rx_threshold_dbw: float   # 解调门限，dBW


# ══════════════════════════════════════════════════════════════════════════════
# 模块四输出：时空融合评估报表
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GridCoverageStats:
    """
    单个 H3 网格的覆盖性能统计结果（含容量评估）。

    Fields:
        h3_index                  — H3 网格索引
        has_ground_network        — 是否拥有地面基站覆盖
        satellite_coverage_ratio  — 卫星覆盖占比 [0, 1]
        ground_coverage_ratio     — 地面网覆盖占比（静态，0 或 1）
        combined_coverage_ratio   — 两者逻辑 OR 后的综合覆盖占比
        max_gap_seconds           — 最大连续无覆盖时长（秒）
        total_satellite_windows   — 卫星通信窗口总个数
        avg_capacity_mbps         — 平均吞吐量（Mbps）
        broadband_ratio           — 宽带服务占比（>10Mbps）
        narrowband_ratio          — 窄带服务占比（1-10Mbps）
    """
    h3_index: str
    has_ground_network: bool
    satellite_coverage_ratio: float    # [0, 1]
    ground_coverage_ratio: float       # 0.0 或 1.0
    combined_coverage_ratio: float     # [0, 1]
    max_gap_seconds: float             # 秒
    total_satellite_windows: int
    avg_capacity_mbps: float = 0.0     # 平均吞吐量
    broadband_ratio: float = 0.0       # 宽带占比
    narrowband_ratio: float = 0.0      # 窄带占比


@dataclass
class ProvinceReport:
    """
    全省级星地网络综合覆盖性能报表（模块四输出）。

    Fields:
        region_name                    — 区域名称
        analysis_start / end           — 仿真时间范围（UTC）
        h3_resolution                  — H3 分辨率等级
        total_cells                    — 全省网格总数
        avg_ground_only_coverage       — 仅地面网络平均覆盖率
        avg_satellite_coverage         — 仅卫星网络平均覆盖率
        avg_combined_coverage_ratio    — 全省平均综合覆盖率
        coverage_improvement           — 卫星加入后覆盖率提升（百分点）
        ground_capacity_mbps           — 地面网络总容量（Mbps）
        satellite_capacity_mbps        — 卫星网络总容量（Mbps）
        total_capacity_mbps            — 综合网络总容量（Mbps）
        capacity_improvement_ratio     — 容量提升比例
        min_combined_coverage_ratio    — 全省最低单格覆盖率
        p25 / p75_coverage_ratio       — 覆盖率 25 / 75 百分位数
        cells_above_90pct_coverage     — 覆盖率 ≥ 90% 的网格数
        cells_no_coverage              — 零覆盖网格数
        avg_max_gap_hours              — 平均最大中断时长（小时）
        worst_max_gap_hours            — 最差最大中断时长（小时）
        grid_stats                     — 各网格 GridCoverageStats 列表
    """
    region_name: str
    analysis_start: datetime
    analysis_end: datetime
    h3_resolution: int
    total_cells: int
    avg_ground_only_coverage: float
    avg_satellite_coverage: float
    avg_combined_coverage_ratio: float
    coverage_improvement: float
    ground_capacity_mbps: float
    satellite_capacity_mbps: float
    total_capacity_mbps: float
    capacity_improvement_ratio: float
    min_combined_coverage_ratio: float
    p25_coverage_ratio: float
    p75_coverage_ratio: float
    cells_above_90pct_coverage: int
    cells_no_coverage: int
    avg_max_gap_hours: float
    worst_max_gap_hours: float
    grid_stats: List[GridCoverageStats]

    def to_summary_dict(self) -> Dict:
        """输出精简 JSON 格式摘要（不含 grid_stats 明细）。"""
        return {
            "region": self.region_name,
            "period": {
                "start_utc": self.analysis_start.isoformat(),
                "end_utc": self.analysis_end.isoformat(),
                "duration_hours": round(
                    (self.analysis_end - self.analysis_start).total_seconds() / 3600, 2
                ),
            },
            "grid": {
                "h3_resolution": self.h3_resolution,
                "total_cells": self.total_cells,
            },
            "coverage": {
                "ground_only_avg": round(self.avg_ground_only_coverage, 4),
                "satellite_only_avg": round(self.avg_satellite_coverage, 4),
                "combined_avg": round(self.avg_combined_coverage_ratio, 4),
                "improvement_percentage_points": round(self.coverage_improvement * 100, 2),
                "min_ratio": round(self.min_combined_coverage_ratio, 4),
                "p25_ratio": round(self.p25_coverage_ratio, 4),
                "p75_ratio": round(self.p75_coverage_ratio, 4),
                "cells_above_90pct": self.cells_above_90pct_coverage,
                "cells_no_coverage": self.cells_no_coverage,
            },
            "capacity": {
                "ground_mbps": round(self.ground_capacity_mbps, 2),
                "satellite_mbps": round(self.satellite_capacity_mbps, 2),
                "total_mbps": round(self.total_capacity_mbps, 2),
                "improvement_ratio": round(self.capacity_improvement_ratio, 4),
            },
            "continuity": {
                "avg_max_gap_hours": round(self.avg_max_gap_hours, 3),
                "worst_max_gap_hours": round(self.worst_max_gap_hours, 3),
            },
        }
