"""
模块四：时空融合评估与报表生成引擎
====================================
AssessmentEngine  —  Assessment Module

职责：
  对模块三输出的有效通信窗口，按网格融合卫星覆盖与地面基站覆盖，
  计算覆盖率、最大中断时长等指标，生成全省级综合覆盖性能报表。

覆盖逻辑：
  - 时间轴离散化为步长 timestep_seconds 的时间槽序列
  - 卫星覆盖时间槽 = 与 CommWindow [start, end] 有重叠的槽
  - 地面覆盖 = 静态布尔（有基站则全时段覆盖，无基站则全时段无）
  - 综合覆盖 = 卫星覆盖 OR 地面覆盖
  - 最大中断 = 综合覆盖时间线中最长的连续 False 段（× timestep_seconds）

输入：ValidCommWindows, GridCollection, ground_coverage dict, 分析时间窗口
输出：ProvinceReport
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np

from .models import (
    CommWindow,
    GridCollection,
    GridCoverageStats,
    ProvinceReport,
    ValidCommWindows,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 容量计算工具函数
# ══════════════════════════════════════════════════════════════════════════════

def snr_to_capacity_mbps(snr_db: float, bandwidth_hz: float = 100e6) -> float:
    """
    基于香农定理计算吞吐量（Mbps）。

    C = B * log2(1 + SNR_linear)

    Args:
        snr_db: 信噪比（dB）
        bandwidth_hz: 带宽（Hz）

    Returns:
        吞吐量（Mbps）
    """
    snr_linear = 10.0 ** (snr_db / 10.0)
    capacity_bps = bandwidth_hz * math.log2(1.0 + snr_linear)
    return capacity_bps / 1e6  # 转换为 Mbps


# ══════════════════════════════════════════════════════════════════════════════
# 主引擎
# ══════════════════════════════════════════════════════════════════════════════

class AssessmentEngine:
    """
    模块四：时空融合评估与报表生成引擎。

    Usage::

        engine = AssessmentEngine(timestep_seconds=600.0)
        report = engine.run(
            valid_windows   = vcw,
            grid_collection = gc,
            ground_coverage = {"hex_id_1": True, "hex_id_2": False},
            analysis_start  = datetime(2024, 1, 1, tzinfo=timezone.utc),
            analysis_end    = datetime(2024, 1, 2, tzinfo=timezone.utc),
        )
    """

    def __init__(
        self,
        timestep_seconds: float = 600.0,
        ground_capacity_mbps: float = 50.0,
        bandwidth_hz: float = 100e6,
    ) -> None:
        """
        Args:
            timestep_seconds: 覆盖分析时间槽粒度（秒）
            ground_capacity_mbps: 地面基站默认吞吐量（Mbps）
            bandwidth_hz: 系统带宽（Hz），用于容量计算
        """
        self.timestep_seconds = timestep_seconds
        self.ground_capacity_mbps = ground_capacity_mbps
        self.bandwidth_hz = bandwidth_hz

    # ── 内部工具 ──────────────────────────────────────────────────────────────

    def _n_slots(self, analysis_start: datetime, analysis_end: datetime) -> int:
        """计算分析周期内的时间槽总数（含起止两端）。"""
        total_sec = (analysis_end - analysis_start).total_seconds()
        return max(1, math.floor(total_sec / self.timestep_seconds) + 1)

    def _compute_grid_stats(
        self,
        h3_index: str,
        windows: List[CommWindow],
        has_ground: bool,
        n_slots: int,
        analysis_start: datetime,
    ) -> GridCoverageStats:
        """
        计算单个网格的覆盖统计（含容量评估）。

        Args:
            h3_index: H3 网格索引
            windows: 该网格的 CommWindow 列表
            has_ground: 是否有地面基站覆盖
            n_slots: 时间槽总数
            analysis_start: 分析起始时刻
        """
        dt = self.timestep_seconds

        if n_slots == 0:
            return GridCoverageStats(
                h3_index=h3_index,
                has_ground_network=has_ground,
                satellite_coverage_ratio=0.0,
                ground_coverage_ratio=1.0 if has_ground else 0.0,
                combined_coverage_ratio=1.0 if has_ground else 0.0,
                max_gap_seconds=0.0,
                total_satellite_windows=len(windows),
                avg_capacity_mbps=self.ground_capacity_mbps if has_ground else 0.0,
                broadband_ratio=1.0 if has_ground and self.ground_capacity_mbps > 10 else 0.0,
                narrowband_ratio=0.0,
            )

        # ── 卫星覆盖时间线与容量 ────────────────────────────────────────
        sat_covered = np.zeros(n_slots, dtype=bool)
        capacity_mbps = np.zeros(n_slots, dtype=float)

        # 地面基站容量（静态）
        if has_ground:
            capacity_mbps[:] = self.ground_capacity_mbps

        for win in windows:
            i_start = max(0, math.floor((win.start_time - analysis_start).total_seconds() / dt))
            i_end = min(n_slots - 1, math.floor((win.end_time - analysis_start).total_seconds() / dt))

            if i_start <= i_end:
                sat_covered[i_start : i_end + 1] = True
                # 计算卫星容量（基于SNR）
                sat_capacity = snr_to_capacity_mbps(win.avg_snr, self.bandwidth_hz)
                # 叠加容量（卫星 + 地面）
                capacity_mbps[i_start : i_end + 1] += sat_capacity

        # ── 综合覆盖 ──────────────────────────────────────────────────────
        combined = sat_covered | has_ground

        sat_ratio = float(np.sum(sat_covered)) / n_slots
        ground_ratio = 1.0 if has_ground else 0.0
        combined_ratio = float(np.sum(combined)) / n_slots

        # ── 容量统计 ──────────────────────────────────────────────────────
        avg_capacity = float(np.mean(capacity_mbps))
        broadband_ratio = float(np.sum(capacity_mbps > 10.0)) / n_slots
        narrowband_ratio = float(np.sum((capacity_mbps >= 1.0) & (capacity_mbps <= 10.0))) / n_slots

        # ── 最大连续中断 ──────────────────────────────────────────────────
        max_gap_steps = 0
        current_gap = 0
        for covered in combined:
            if not covered:
                current_gap += 1
                max_gap_steps = max(max_gap_steps, current_gap)
            else:
                current_gap = 0

        return GridCoverageStats(
            h3_index=h3_index,
            has_ground_network=has_ground,
            satellite_coverage_ratio=sat_ratio,
            ground_coverage_ratio=ground_ratio,
            combined_coverage_ratio=combined_ratio,
            max_gap_seconds=max_gap_steps * dt,
            total_satellite_windows=len(windows),
            avg_capacity_mbps=avg_capacity,
            broadband_ratio=broadband_ratio,
            narrowband_ratio=narrowband_ratio,
        )
        max_gap_seconds = max_gap_steps * dt

        return GridCoverageStats(
            h3_index=h3_index,
            has_ground_network=has_ground,
            satellite_coverage_ratio=sat_ratio,
            ground_coverage_ratio=ground_ratio,
            combined_coverage_ratio=combined_ratio,
            max_gap_seconds=max_gap_seconds,
            total_satellite_windows=len(windows),
        )

    # ── 主入口 ───────────────────────────────────────────────────────────────

    def run(
        self,
        valid_windows: ValidCommWindows,
        grid_collection: GridCollection,
        ground_coverage: Dict[str, bool],
        analysis_start: datetime,
        analysis_end: datetime,
    ) -> ProvinceReport:
        """
        模块四完整流水线。

        Args:
            valid_windows:   模块三输出的有效通信窗口
            grid_collection: 模块一输出的网格集合
            ground_coverage: 各网格地面覆盖情况，{h3_index: bool}；
                             未出现的网格默认无地面覆盖（False）
            analysis_start:  分析时间窗口起始（UTC）
            analysis_end:    分析时间窗口结束（UTC）

        Returns:
            ProvinceReport
        """
        logger.info(
            f"=== 模块四：时空融合评估开始，"
            f"{grid_collection.total_count} 网格，"
            f"{len(valid_windows.windows)} 通信窗口 ==="
        )

        n_slots = self._n_slots(analysis_start, analysis_end)
        logger.info(f"  分析周期：{analysis_start} ~ {analysis_end}，共 {n_slots} 个时间槽")

        # ── 按网格分组通信窗口（O(W) 预处理）────────────────────────────────
        windows_by_grid: Dict[str, List[CommWindow]] = {
            cell.h3_index: [] for cell in grid_collection.cells
        }
        for win in valid_windows.windows:
            if win.grid_id in windows_by_grid:
                windows_by_grid[win.grid_id].append(win)
            else:
                # 窗口的 grid_id 不在集合中时也正常收录（容错）
                windows_by_grid.setdefault(win.grid_id, []).append(win)

        # ── 逐网格计算 ────────────────────────────────────────────────────
        grid_stats: List[GridCoverageStats] = []
        for cell in grid_collection.cells:
            h3 = cell.h3_index
            stats = self._compute_grid_stats(
                h3_index=h3,
                windows=windows_by_grid.get(h3, []),
                has_ground=ground_coverage.get(h3, False),
                n_slots=n_slots,
                analysis_start=analysis_start,
            )
            grid_stats.append(stats)

        # ── 空集合时的退化返回 ────────────────────────────────────────────
        if not grid_stats:
            return ProvinceReport(
                region_name=grid_collection.region_name,
                analysis_start=analysis_start,
                analysis_end=analysis_end,
                h3_resolution=grid_collection.h3_resolution,
                total_cells=0,
                avg_ground_only_coverage=0.0,
                avg_satellite_coverage=0.0,
                avg_combined_coverage_ratio=0.0,
                coverage_improvement=0.0,
                ground_capacity_mbps=0.0,
                satellite_capacity_mbps=0.0,
                total_capacity_mbps=0.0,
                capacity_improvement_ratio=0.0,
                min_combined_coverage_ratio=0.0,
                p25_coverage_ratio=0.0,
                p75_coverage_ratio=0.0,
                cells_above_90pct_coverage=0,
                cells_no_coverage=0,
                avg_max_gap_hours=0.0,
                worst_max_gap_hours=0.0,
                grid_stats=[],
            )

        # ── 汇总全省统计 ──────────────────────────────────────────────────
        combined_ratios = np.array(
            [s.combined_coverage_ratio for s in grid_stats], dtype=np.float64
        )
        satellite_ratios = np.array(
            [s.satellite_coverage_ratio for s in grid_stats], dtype=np.float64
        )
        ground_ratios = np.array(
            [s.ground_coverage_ratio for s in grid_stats], dtype=np.float64
        )
        gap_hours = np.array(
            [s.max_gap_seconds / 3600.0 for s in grid_stats], dtype=np.float64
        )

        # 计算覆盖率提升
        avg_ground_only = float(np.mean(ground_ratios))
        avg_satellite = float(np.mean(satellite_ratios))
        avg_combined = float(np.mean(combined_ratios))
        coverage_improvement = avg_combined - avg_ground_only

        # 计算容量（假设：地面单网格 10 Mbps，卫星单网格 5 Mbps）
        ground_capacity = float(np.sum(ground_ratios)) * 10.0
        satellite_capacity = float(np.sum(satellite_ratios)) * 5.0
        total_capacity = ground_capacity + satellite_capacity
        capacity_improvement = (total_capacity / max(ground_capacity, 1.0)) - 1.0 if ground_capacity > 0 else float('inf')

        report = ProvinceReport(
            region_name=grid_collection.region_name,
            analysis_start=analysis_start,
            analysis_end=analysis_end,
            h3_resolution=grid_collection.h3_resolution,
            total_cells=len(grid_stats),
            avg_ground_only_coverage=avg_ground_only,
            avg_satellite_coverage=avg_satellite,
            avg_combined_coverage_ratio=avg_combined,
            coverage_improvement=coverage_improvement,
            ground_capacity_mbps=ground_capacity,
            satellite_capacity_mbps=satellite_capacity,
            total_capacity_mbps=total_capacity,
            capacity_improvement_ratio=capacity_improvement,
            min_combined_coverage_ratio=float(np.min(combined_ratios)),
            p25_coverage_ratio=float(np.percentile(combined_ratios, 25)),
            p75_coverage_ratio=float(np.percentile(combined_ratios, 75)),
            cells_above_90pct_coverage=int(np.sum(combined_ratios >= 0.9)),
            cells_no_coverage=int(np.sum(combined_ratios == 0.0)),
            avg_max_gap_hours=float(np.mean(gap_hours)),
            worst_max_gap_hours=float(np.max(gap_hours)),
            grid_stats=grid_stats,
        )

        logger.info(
            f"=== 模块四完成："
            f"地面 {report.avg_ground_only_coverage:.2%}，"
            f"卫星 {report.avg_satellite_coverage:.2%}，"
            f"综合 {report.avg_combined_coverage_ratio:.2%}，"
            f"提升 {report.coverage_improvement*100:.2f} pp，"
            f"容量 {report.total_capacity_mbps:.0f} Mbps ==="
        )

        return report
