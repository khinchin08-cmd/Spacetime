"""
模块二：基于波束与地形的真实可视窗计算引擎
============================================
TrueVisibilityEngine  —  True Visibility Module

三级过滤流水线：
  Level 1 — 波束多边形粗筛（Earth Central Angle，纯向量点积）
  Level 2 — 几何仰角精筛（ECEF 三维精确计算，剔除 < 阈值仰角）
  Level 3 — 地形遮挡校验（3D 射线 + DEM Bresenham 像素追踪）

输入：
  GridCollection, List[EphemerisSeries], DEM 数据源, 最小仰角阈值

输出：
  VisibleEvents — 物理真实可视事件列表
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import (
    EphemerisSeries,
    GridCell,
    GridCollection,
    VisibilityEvent,
    VisibleEvents,
)
from .module1_scenario import (
    DEMSampler,
    _WGS84_A,
    _WGS84_E2,
    ecef_to_geodetic_batch,
)

logger = logging.getLogger(__name__)

# 地球平均半径（用于大圆角度计算，Level 1 粗筛）
_RE_M = 6_371_000.0


# ══════════════════════════════════════════════════════════════════════════════
# 几何工具函数
# ══════════════════════════════════════════════════════════════════════════════

def _elevation_angle_batch(
    grid_ecef: np.ndarray,   # (N, 3) 单位：米
    sat_ecef: np.ndarray,    # (3,) 单位：米
) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量计算网格点到卫星的仰角（度）和斜距（千米）。

    仰角公式（地心近似，误差 < 0.2°）：
        LOS = P_sat - P_grid
        Up  = P_grid / |P_grid|   （地心法线近似，等效精度满足工程要求）
        el  = arcsin( dot(LOS_hat, Up) )

    Returns:
        elevations_deg: shape (N,)，仰角（度）
        distances_km:   shape (N,)，斜距（千米）
    """
    los = sat_ecef[np.newaxis, :] - grid_ecef                # (N, 3)
    dist_m = np.linalg.norm(los, axis=1, keepdims=True)      # (N, 1)
    los_hat = los / np.where(dist_m > 0, dist_m, 1.0)        # (N, 3)

    # 地心法线（上方向）
    r_grid = np.linalg.norm(grid_ecef, axis=1, keepdims=True)
    up = grid_ecef / np.where(r_grid > 0, r_grid, 1.0)       # (N, 3)

    sin_el = np.clip(np.sum(los_hat * up, axis=1), -1.0, 1.0)
    elevations = np.degrees(np.arcsin(sin_el))                # (N,)
    distances_km = dist_m[:, 0] / 1000.0                     # (N,)

    return elevations, distances_km


def _earth_central_angle_max(
    sat_radius_m: float,
    min_elevation_deg: float,
    margin_deg: float = 0.0,
) -> float:
    """
    给定卫星轨道半径与最小仰角，计算对应的最大地球中心角（度）。

    球面几何：
        sin(η) = (R_e / r_s) * cos(el_min)
        ρ_max  = 90° - el_min - η

    其中 η 为星下点至目标点的地心张角（nadir angle）。
    margin_deg 为额外余量，使 Level 1 粗筛比 Level 2 宽松。
    """
    el_eff = max(0.0, min_elevation_deg - margin_deg)
    el_rad = np.radians(el_eff)
    nadir_arg = (_RE_M / sat_radius_m) * np.cos(el_rad)
    nadir_arg = np.clip(nadir_arg, -1.0, 1.0)
    eta_rad = np.arcsin(nadir_arg)
    rho_max_rad = np.radians(90.0 - el_eff) - eta_rad
    return max(0.0, float(np.degrees(rho_max_rad)))


# ══════════════════════════════════════════════════════════════════════════════
# Bresenham 射线追踪（DEM 像素空间）
# ══════════════════════════════════════════════════════════════════════════════

def _bresenham_pixels(
    r0: int, c0: int, r1: int, c1: int
) -> List[Tuple[int, int]]:
    """
    Bresenham 直线算法：返回从 (r0,c0) 到 (r1,c1) 路径上的所有像素坐标。

    遵循标准 Bresenham 推导，支持所有八个方向。
    """
    pixels: List[Tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    r, c = r0, c0
    while True:
        pixels.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return pixels


def _terrain_ray_clear(
    grid_cell: GridCell,
    sat_ecef_m: np.ndarray,   # (3,)
    dem_array: np.ndarray,    # (rows, cols) 高程矩阵（米）
    transform,                 # 仿射变换（.a .e .c .f）
    max_range_km: float = 600.0,
    height_tolerance_m: float = 10.0,
) -> bool:
    """
    2.5D 大圆路径地形遮挡检测（含地球曲率补偿）。

    算法步骤：
    1. 计算网格点到卫星星下点的大圆路径
    2. 沿大圆路径对 DEM 进行 2D 线性采样
    3. 对每个采样点：
       a. 计算距起点的水平距离 d
       b. 加上地球曲率补偿高度：delta_h = d^2 / (2 * R_e)
       c. 若 (DEM高程 + delta_h) > 视线高度 + 容差 → 被遮挡
    4. 全部通过 → 视线清晰

    Args:
        max_range_km: 地形追踪最大水平距离（超过此距离后卫星已远高于地形）
        height_tolerance_m: 地形高程容差（米），防止数值噪声导致误判

    Returns:
        True = 视线清晰（未被遮挡）
        False = 被地形遮挡
    """
    rows, cols = dem_array.shape
    t = transform
    R_e = 6371000.0  # 地球平均半径（米）

    # ── 1. 起点：网格中心 ────────────────────────────────────────────
    lat0, lon0, h0 = grid_cell.center.lat, grid_cell.center.lon, grid_cell.center.alt

    # ── 2. 卫星星下点（ECEF → 地理坐标）────────────────────────────────
    sat_arr = sat_ecef_m[np.newaxis, :]
    lat_s_arr, lon_s_arr, h_s_arr = ecef_to_geodetic_batch(sat_arr)
    lat_s = float(lat_s_arr[0])
    lon_s = float(lon_s_arr[0])
    h_s_m = float(h_s_arr[0])

    # ── 3. 计算大圆路径水平距离并截断 ──────────────────────────────────
    dlat = lat_s - lat0
    dlon = lon_s - lon0
    mean_lat_rad = np.radians((lat0 + lat_s) / 2.0)
    dist_lat_m = dlat * 111320.0
    dist_lon_m = dlon * 111320.0 * np.cos(mean_lat_rad)
    total_horiz_m = max(1.0, np.sqrt(dist_lat_m ** 2 + dist_lon_m ** 2))

    # 截断到 max_range_km
    clip_frac = min(1.0, (max_range_km * 1000.0) / total_horiz_m)
    lat_end = lat0 + dlat * clip_frac
    lon_end = lon0 + dlon * clip_frac
    h_end_m = h0 + (h_s_m - h0) * clip_frac

    # ── 4. 沿大圆路径采样（50个采样点）──────────────────────────────────
    n_samples = 50
    for i in range(1, n_samples):
        frac = i / (n_samples - 1)
        lat_sample = lat0 + (lat_end - lat0) * frac
        lon_sample = lon0 + (lon_end - lon0) * frac

        # 转换为 DEM 像素坐标
        c_sample = (lon_sample - t.c) / t.a
        r_sample = (t.f - lat_sample) / (-t.e)
        ri, ci = int(round(r_sample)), int(round(c_sample))

        if not (0 <= ri < rows and 0 <= ci < cols):
            continue

        # 计算该点的水平距离（米）
        d_lat = lat_sample - lat0
        d_lon = lon_sample - lon0
        d_lat_m = d_lat * 111320.0
        d_lon_m = d_lon * 111320.0 * np.cos(np.radians(lat_sample))
        d_horiz = np.sqrt(d_lat_m ** 2 + d_lon_m ** 2)

        # 地球曲率补偿高度
        delta_h = (d_horiz ** 2) / (2.0 * R_e)

        # 视线高度（线性插值）
        h_ray = h0 + frac * (h_end_m - h0)

        # DEM 高程
        terrain_h = float(dem_array[ri, ci])

        # 检查遮挡（DEM高程 + 曲率补偿 > 视线高度 + 容差）
        if terrain_h + delta_h > h_ray + height_tolerance_m:
            return False

    return True


# ══════════════════════════════════════════════════════════════════════════════
# 主引擎
# ══════════════════════════════════════════════════════════════════════════════

class TrueVisibilityEngine:
    """
    模块二：基于波束与地形的真实可视窗计算引擎。

    Usage::

        engine = TrueVisibilityEngine(min_elevation_deg=15.0)
        visible_events = engine.run(
            grid_collection  = gc,
            ephemeris_list   = eph_list,
            dem_source       = "/path/to/dem.tif",  # 或内存字典
            timestep_seconds = 600.0,
        )
    """

    def __init__(
        self,
        min_elevation_deg: float = 15.0,
        level1_margin_deg: float = 3.0,
        terrain_max_range_km: float = 600.0,
        terrain_step_count: int = 200,
        enable_terrain_check: bool = True,
    ) -> None:
        """
        Args:
            min_elevation_deg:    Level 2 精筛仰角阈值（度）
            level1_margin_deg:    Level 1 粗筛额外余量（度），使粗筛比精筛宽松
            terrain_max_range_km: Level 3 地形追踪最大水平范围（千米）
            terrain_step_count:   Level 3 射线最大采样步数（Bresenham 像素数限制）
            enable_terrain_check: 是否启用地形遮挡校验（False 时跳过 Level 3）
        """
        self.min_elevation_deg = min_elevation_deg
        self.level1_margin_deg = level1_margin_deg
        self.terrain_max_range_km = terrain_max_range_km
        self.terrain_step_count = terrain_step_count
        self.enable_terrain_check = enable_terrain_check

        logger.info(
            f"TrueVisibilityEngine 初始化："
            f"最小仰角 {min_elevation_deg}°，"
            f"地形检查 {'开启' if enable_terrain_check else '关闭'}"
        )

    # ── Level 1: 波束多边形粗筛 ──────────────────────────────────────────────

    def _level1_mask(
        self,
        grid_ecef: np.ndarray,   # (N, 3) 米
        sat_ecef: np.ndarray,    # (3,) 米
    ) -> np.ndarray:
        """
        基于地球中心角的粗筛布尔掩码（shape: (N,)）。

        原理：
          - 计算卫星星下点单位向量 = sat_ecef / |sat_ecef|
          - 计算每个网格点单位向量 = grid_ecef / |grid_ecef|
          - 两者点积 = cos(地球中心角)
          - 与阈值 cos(ρ_max) 比较（点积 ≥ threshold → 在波束内）

        计算复杂度：O(N)，纯 numpy 向量化，无循环。
        """
        sat_r = float(np.linalg.norm(sat_ecef))
        rho_max_deg = _earth_central_angle_max(
            sat_r, self.min_elevation_deg, self.level1_margin_deg
        )
        cos_threshold = float(np.cos(np.radians(rho_max_deg)))

        sat_hat = sat_ecef / sat_r                               # (3,)
        grid_r = np.linalg.norm(grid_ecef, axis=1, keepdims=True)
        grid_hat = grid_ecef / np.where(grid_r > 0, grid_r, 1.0)  # (N, 3)

        dot = np.sum(grid_hat * sat_hat[np.newaxis, :], axis=1)    # (N,)
        return dot >= cos_threshold

    # ── Level 2: 几何仰角精筛 ────────────────────────────────────────────────

    def _level2_mask(
        self,
        grid_ecef: np.ndarray,   # (N, 3) 米
        sat_ecef: np.ndarray,    # (3,) 米
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        精确仰角计算与过滤。

        Returns:
            mask:          shape (N,)，bool，True = 仰角 ≥ 阈值
            elevations:    shape (N,)，float，仰角（度）
            distances_km:  shape (N,)，float，斜距（千米）
        """
        elevations, distances_km = _elevation_angle_batch(grid_ecef, sat_ecef)
        mask = elevations >= self.min_elevation_deg
        return mask, elevations, distances_km

    # ── Level 3: 地形遮挡校验 ────────────────────────────────────────────────

    def _level3_mask(
        self,
        cells: List[GridCell],
        sat_ecef: np.ndarray,    # (3,) 米
        dem_array: np.ndarray,
        transform,
    ) -> np.ndarray:
        """
        对每个候选网格执行 Bresenham 地形射线追踪。

        Returns:
            shape (len(cells),)，bool，True = 视线清晰（未被遮挡）
        """
        result = np.zeros(len(cells), dtype=bool)
        for i, cell in enumerate(cells):
            result[i] = _terrain_ray_clear(
                cell, sat_ecef,
                dem_array, transform,
                max_range_km=self.terrain_max_range_km,
            )
        return result

    # ── 可视事件聚合 ──────────────────────────────────────────────────────────

    @staticmethod
    def _build_events(
        vis_records: Dict[Tuple[str, str], List[Tuple[datetime, float, float]]],
        timestep_seconds: float,
    ) -> List[VisibilityEvent]:
        """
        将 (grid_id, sat_id) → [(time, dist_km, el_deg), ...] 的时间序列
        合并为连续可视窗口（VisibilityEvent），相邻步长间隔超过 1.5× 步长视为间断。
        """
        events: List[VisibilityEvent] = []

        for (grid_id, sat_id), records in vis_records.items():
            if not records:
                continue
            # 按时间排序
            records.sort(key=lambda r: r[0])

            # 分割连续窗口
            window_start = 0
            for k in range(1, len(records)):
                dt = (records[k][0] - records[k - 1][0]).total_seconds()
                if dt > timestep_seconds * 1.5:
                    # 结束当前窗口
                    seg = records[window_start:k]
                    events.append(VisibilityEvent(
                        grid_id=grid_id,
                        satellite_id=sat_id,
                        entry_time=seg[0][0],
                        exit_time=seg[-1][0],
                        timestamps=[r[0] for r in seg],
                        distances_km=[r[1] for r in seg],
                        elevations_deg=[r[2] for r in seg],
                    ))
                    window_start = k

            # 最后一个窗口
            seg = records[window_start:]
            events.append(VisibilityEvent(
                grid_id=grid_id,
                satellite_id=sat_id,
                entry_time=seg[0][0],
                exit_time=seg[-1][0],
                timestamps=[r[0] for r in seg],
                distances_km=[r[1] for r in seg],
                elevations_deg=[r[2] for r in seg],
            ))

        return events

    # ── 主入口 ───────────────────────────────────────────────────────────────

    def run(
        self,
        grid_collection: GridCollection,
        ephemeris_list: List[EphemerisSeries],
        dem_source,
        timestep_seconds: float = 600.0,
    ) -> VisibleEvents:
        """
        模块二完整流水线。

        Args:
            grid_collection:  来自模块一的网格集合
            ephemeris_list:   来自模块一的卫星星历序列列表
            dem_source:       DEM 文件路径（str）或内存字典（dict）
            timestep_seconds: 仿真步长（秒），用于判断窗口连续性

        Returns:
            VisibleEvents
        """
        logger.info("=== 模块二：三级可视窗计算开始 ===")
        logger.info(
            f"  输入：{grid_collection.total_count:,} 网格，"
            f"{len(ephemeris_list)} 颗卫星，"
            f"仰角阈值 {self.min_elevation_deg}°"
        )

        # 预提取 ECEF 矩阵（避免在循环内重复计算）
        all_grid_ecef = grid_collection.get_ecef_matrix()   # (N, 3) 米
        all_cells = grid_collection.cells
        N = grid_collection.total_count

        # 打开 DEM（所有卫星/时步共用）
        with DEMSampler(dem_source) as dem_sampler:
            dem_array = dem_sampler.array if self.enable_terrain_check else None
            dem_transform = dem_sampler.transform

            # vis_records[(grid_id, sat_id)] = [(time, dist_km, el_deg), ...]
            vis_records: Dict[
                Tuple[str, str],
                List[Tuple[datetime, float, float]]
            ] = defaultdict(list)

            total_timesteps = sum(len(s.states) for s in ephemeris_list)
            processed = 0

            for eph in ephemeris_list:
                sat_id = eph.satellite_id
                logger.info(
                    f"  [{sat_id}] 处理 {len(eph.states)} 个时间步..."
                )

                for state in eph.states:
                    sat_ecef = state.ecef.to_array()   # (3,) 米
                    ts = state.timestamp

                    # ── Level 1: 波束粗筛 ──────────────────────────────────
                    mask1 = self._level1_mask(all_grid_ecef, sat_ecef)
                    n1 = int(mask1.sum())
                    if n1 == 0:
                        processed += 1
                        continue

                    cand_ecef = all_grid_ecef[mask1]    # (n1, 3)
                    cand_idx = np.where(mask1)[0]        # 在 all_cells 中的索引

                    # ── Level 2: 精确仰角筛 ────────────────────────────────
                    mask2, elevs, dists = self._level2_mask(cand_ecef, sat_ecef)
                    n2 = int(mask2.sum())
                    if n2 == 0:
                        processed += 1
                        continue

                    l2_idx = cand_idx[mask2]            # 在 all_cells 中的索引
                    l2_elevs = elevs[mask2]             # (n2,)
                    l2_dists = dists[mask2]             # (n2,)

                    # ── Level 3: 地形遮挡校验 ──────────────────────────────
                    if self.enable_terrain_check and dem_array is not None:
                        l2_cells = [all_cells[i] for i in l2_idx]
                        mask3 = self._level3_mask(
                            l2_cells, sat_ecef, dem_array, dem_transform
                        )
                        final_idx = l2_idx[mask3]
                        final_elevs = l2_elevs[mask3]
                        final_dists = l2_dists[mask3]
                    else:
                        final_idx = l2_idx
                        final_elevs = l2_elevs
                        final_dists = l2_dists

                    # ── 记录可视事件 ───────────────────────────────────────
                    for k, cell_idx in enumerate(final_idx):
                        grid_id = all_cells[cell_idx].h3_index
                        vis_records[(grid_id, sat_id)].append(
                            (ts, float(final_dists[k]), float(final_elevs[k]))
                        )

                    processed += 1

                    if processed % 50 == 0:
                        logger.debug(
                            f"    进度 {processed}/{total_timesteps}，"
                            f"本步可视网格 {len(final_idx)}"
                        )

        # 构建 VisibilityEvent 列表
        logger.info("  聚合可视窗口...")
        events = self._build_events(dict(vis_records), timestep_seconds)
        logger.info(
            f"=== 模块二完成：共 {len(events):,} 个可视窗口，"
            f"涉及 {len(set(e.grid_id for e in events)):,} 个网格 ==="
        )

        return VisibleEvents(
            events=events,
            min_elevation_deg=self.min_elevation_deg,
            timestep_seconds=timestep_seconds,
        )
