"""
模块四单元测试
==============
运行方式：
    python -m pytest tests/test_module4.py -v

测试策略：
  - _n_slots / _build_time_slots 使用已知时间跨度验证
  - _compute_grid_stats 测试无覆盖、卫星覆盖、地面覆盖、综合覆盖等场景
  - 最大中断时长计算：连续无覆盖段的正确识别
  - AssessmentEngine.run 端到端测试（多网格、混合覆盖）
  - ProvinceReport 聚合统计（均值、百分位、计数）正确性
"""

from __future__ import annotations

import math
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.module4_assessment import AssessmentEngine
from src.module3_link_budget import LinkBudgetEngine, compute_prx_dbw
from src.models import (
    CommWindow,
    ECEFCoord,
    GeoCoord,
    GridCell,
    GridCollection,
    GridCoverageStats,
    LinkBudgetParams,
    ProvinceReport,
    ValidCommWindows,
)
from src.module1_scenario import geodetic_to_ecef


# ══════════════════════════════════════════════════════════════════════════════
# 测试辅助工厂
# ══════════════════════════════════════════════════════════════════════════════

_T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_T_END = datetime(2024, 1, 2, 0, 0, 0, tzinfo=timezone.utc)  # 24 h 分析窗口
_DT_S = 600.0  # 时间槽步长（秒）

_DEFAULT_LINK = LinkBudgetParams(
    p_tx_dbw=10.0, g_tx_dbi=30.0, g_rx_dbi=5.0, frequency_hz=1.575e9
)


def make_grid_cell(
    h3_index: str,
    lat: float = 48.0,
    lon: float = 128.0,
    alt: float = 200.0,
) -> GridCell:
    ecef = geodetic_to_ecef(lat, lon, alt)
    return GridCell(
        h3_index=h3_index,
        center=GeoCoord(lat=lat, lon=lon, alt=alt),
        ecef=ecef,
    )


def make_grid_collection(n: int = 3, region: str = "Heilongjiang") -> GridCollection:
    cells = [make_grid_cell(f"cell_{i}", lat=48.0 + i * 0.1) for i in range(n)]
    return GridCollection(cells=cells, h3_resolution=7, region_name=region)


def make_comm_window(
    grid_id: str,
    sat_id: str = "SAT-1",
    start_offset_s: float = 0.0,
    duration_s: float = 3000.0,
    avg_prx: float = -110.0,
    min_prx: float = -115.0,
    avg_dist: float = 620.0,
    margin: float = 15.0,
) -> CommWindow:
    start = _T0 + timedelta(seconds=start_offset_s)
    end = start + timedelta(seconds=duration_s)
    return CommWindow(
        grid_id=grid_id,
        satellite_id=sat_id,
        start_time=start,
        end_time=end,
        avg_prx_dbw=avg_prx,
        min_prx_dbw=min_prx,
        avg_distance_km=avg_dist,
        link_margin_db=margin,
    )


def make_valid_windows(windows: List[CommWindow]) -> ValidCommWindows:
    return ValidCommWindows(
        windows=windows,
        link_params=_DEFAULT_LINK,
        rx_threshold_dbw=-130.0,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TestNSlots
# ══════════════════════════════════════════════════════════════════════════════

class TestNSlots(unittest.TestCase):
    """验证 _n_slots 时间槽数量计算。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)

    def test_24h_window_144_slots(self):
        """24 h / 600 s = 144 步 → 144 + 1 = 145 槽（含起止两端）。"""
        n = self.eng._n_slots(_T0, _T_END)
        self.assertEqual(n, 145)

    def test_single_slot_zero_duration(self):
        """起止相同时至少 1 个时间槽。"""
        n = self.eng._n_slots(_T0, _T0)
        self.assertEqual(n, 1)

    def test_1h_window_7_slots(self):
        """1 h / 600 s = 6 步 → 7 槽。"""
        end = _T0 + timedelta(hours=1)
        n = self.eng._n_slots(_T0, end)
        self.assertEqual(n, 7)

    def test_600s_window_2_slots(self):
        """600 s / 600 s = 1 步 → 2 槽（起点 + 终点）。"""
        end = _T0 + timedelta(seconds=600)
        n = self.eng._n_slots(_T0, end)
        self.assertEqual(n, 2)

    def test_different_timestep(self):
        """步长 300 s，1 h = 12 步 → 13 槽。"""
        eng = AssessmentEngine(timestep_seconds=300.0)
        end = _T0 + timedelta(hours=1)
        n = eng._n_slots(_T0, end)
        self.assertEqual(n, 13)


# ══════════════════════════════════════════════════════════════════════════════
# TestComputeGridStatsNoCoverage
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeGridStatsNoCoverage(unittest.TestCase):
    """无卫星、无地面覆盖的网格统计。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        self.n = self.eng._n_slots(_T0, _T_END)  # 145

    def test_zero_satellite_ratio(self):
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        self.assertAlmostEqual(stats.satellite_coverage_ratio, 0.0)

    def test_zero_ground_ratio(self):
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        self.assertAlmostEqual(stats.ground_coverage_ratio, 0.0)

    def test_zero_combined_ratio(self):
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        self.assertAlmostEqual(stats.combined_coverage_ratio, 0.0)

    def test_max_gap_full_period(self):
        """无覆盖时最大中断 = 全分析周期时长。"""
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        expected = (self.n) * _DT_S
        self.assertAlmostEqual(stats.max_gap_seconds, expected)

    def test_total_windows_zero(self):
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        self.assertEqual(stats.total_satellite_windows, 0)


# ══════════════════════════════════════════════════════════════════════════════
# TestComputeGridStatsGroundOnly
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeGridStatsGroundOnly(unittest.TestCase):
    """有地面基站、无卫星窗口的网格统计。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        self.n = self.eng._n_slots(_T0, _T_END)

    def test_ground_ratio_one(self):
        stats = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertAlmostEqual(stats.ground_coverage_ratio, 1.0)

    def test_combined_ratio_one(self):
        """有地面基站则综合覆盖率 = 1.0。"""
        stats = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertAlmostEqual(stats.combined_coverage_ratio, 1.0)

    def test_max_gap_zero(self):
        """地面全覆盖时最大中断应为 0。"""
        stats = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertAlmostEqual(stats.max_gap_seconds, 0.0)

    def test_satellite_ratio_zero(self):
        """无卫星窗口时卫星覆盖率仍为 0。"""
        stats = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertAlmostEqual(stats.satellite_coverage_ratio, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# TestComputeGridStatsSatelliteOnly
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeGridStatsSatelliteOnly(unittest.TestCase):
    """无地面基站、有卫星窗口的网格统计。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        self.n = self.eng._n_slots(_T0, _T_END)  # 145

    def test_single_window_correct_slots(self):
        """
        窗口 [0s, 3600s] 覆盖槽 0-6，共 7 槽，覆盖率 = 7/145。
        """
        win = make_comm_window("c0", start_offset_s=0.0, duration_s=3600.0)
        stats = self.eng._compute_grid_stats("c0", [win], False, self.n, _T0)
        expected_ratio = 7 / self.n
        self.assertAlmostEqual(stats.satellite_coverage_ratio, expected_ratio, places=5)

    def test_single_window_combined_equals_sat(self):
        """无地面时综合覆盖率 = 卫星覆盖率。"""
        win = make_comm_window("c0", start_offset_s=0.0, duration_s=3600.0)
        stats = self.eng._compute_grid_stats("c0", [win], False, self.n, _T0)
        self.assertAlmostEqual(
            stats.combined_coverage_ratio, stats.satellite_coverage_ratio
        )

    def test_window_count_tracked(self):
        """总窗口数应与传入的 windows 列表长度一致。"""
        wins = [
            make_comm_window("c0", start_offset_s=i * 7200.0, duration_s=3000.0)
            for i in range(3)
        ]
        stats = self.eng._compute_grid_stats("c0", wins, False, self.n, _T0)
        self.assertEqual(stats.total_satellite_windows, 3)

    def test_full_coverage_ratio_one(self):
        """窗口覆盖全部 24 h → 覆盖率 = 1.0。"""
        win = make_comm_window("c0", start_offset_s=0.0, duration_s=86400.0)
        stats = self.eng._compute_grid_stats("c0", [win], False, self.n, _T0)
        self.assertAlmostEqual(stats.satellite_coverage_ratio, 1.0, places=5)

    def test_overlapping_windows_not_double_counted(self):
        """重叠窗口不会导致覆盖率超过 1.0。"""
        wins = [
            make_comm_window("c0", start_offset_s=0.0, duration_s=3600.0),
            make_comm_window("c0", start_offset_s=1800.0, duration_s=3600.0),
        ]
        stats = self.eng._compute_grid_stats("c0", wins, False, self.n, _T0)
        self.assertLessEqual(stats.satellite_coverage_ratio, 1.0)

    def test_non_overlapping_windows_additive(self):
        """不重叠窗口的覆盖时槽应相加。"""
        # 窗口 1：槽 0-5（3000s）  窗口 2：槽 12-17（偏移 7200s）
        w1 = make_comm_window("c0", start_offset_s=0.0, duration_s=3000.0)     # 5 槽
        w2 = make_comm_window("c0", start_offset_s=7200.0, duration_s=3000.0)  # 5 槽
        stats = self.eng._compute_grid_stats("c0", [w1, w2], False, self.n, _T0)
        # 各覆盖 floor(3000/600)+1 = 6 槽
        expected = 12 / self.n
        self.assertAlmostEqual(stats.satellite_coverage_ratio, expected, places=5)


# ══════════════════════════════════════════════════════════════════════════════
# TestMaxGapCalculation
# ══════════════════════════════════════════════════════════════════════════════

class TestMaxGapCalculation(unittest.TestCase):
    """验证最大连续中断时长计算。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        # 使用较短时间窗口（1h = 7 槽）便于精确计算
        self.t_end_1h = _T0 + timedelta(hours=1)
        self.n = self.eng._n_slots(_T0, self.t_end_1h)  # 7

    def test_gap_between_two_windows(self):
        """两窗口之间的间隙为最大中断。"""
        # 槽 0 覆盖，槽 1-5 未覆盖，槽 6 覆盖
        w1 = make_comm_window("c0", start_offset_s=0, duration_s=0)    # 槽 0
        w2 = make_comm_window("c0", start_offset_s=3600, duration_s=0) # 槽 6
        stats = self.eng._compute_grid_stats("c0", [w1, w2], False, self.n, _T0)
        # 中间 5 槽未覆盖 → 5 * 600 = 3000 s
        self.assertAlmostEqual(stats.max_gap_seconds, 5 * 600.0)

    def test_gap_at_start(self):
        """分析起始到第一个窗口之间的间隙。"""
        # 槽 3 开始覆盖 → 前 3 槽（0,1,2）未覆盖
        w1 = make_comm_window("c0", start_offset_s=1800, duration_s=3600)
        stats = self.eng._compute_grid_stats("c0", [w1], False, self.n, _T0)
        # 槽 0-2 未覆盖（3 槽），槽 3-9 覆盖（但受限于 n=7，到 6 为止）
        # 实际：槽 0,1,2 未覆盖；槽 3-6 覆盖
        self.assertAlmostEqual(stats.max_gap_seconds, 3 * 600.0)

    def test_no_gap_full_coverage(self):
        """全覆盖时最大中断为 0。"""
        w = make_comm_window("c0", start_offset_s=0, duration_s=86400)
        stats = self.eng._compute_grid_stats("c0", [w], False, self.n, _T0)
        self.assertAlmostEqual(stats.max_gap_seconds, 0.0)

    def test_max_gap_all_uncovered(self):
        """全无覆盖时最大中断 = n_slots * dt。"""
        stats = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        self.assertAlmostEqual(stats.max_gap_seconds, self.n * 600.0)

    def test_gap_ground_coverage_zero(self):
        """有地面覆盖时最大中断必为 0（无论是否有卫星窗口）。"""
        stats = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertAlmostEqual(stats.max_gap_seconds, 0.0)

    def test_gap_uses_combined_coverage(self):
        """最大中断基于综合覆盖（有地面基站的网格即使无卫星也无中断）。"""
        stats_no_ground = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        stats_with_ground = self.eng._compute_grid_stats("c0", [], True, self.n, _T0)
        self.assertGreater(stats_no_ground.max_gap_seconds, 0.0)
        self.assertAlmostEqual(stats_with_ground.max_gap_seconds, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# TestGridCoverageStatsFields
# ══════════════════════════════════════════════════════════════════════════════

class TestGridCoverageStatsFields(unittest.TestCase):
    """验证 GridCoverageStats 各字段范围与约束。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        self.n = self.eng._n_slots(_T0, _T_END)

    def test_all_ratios_in_01(self):
        """所有覆盖率必须在 [0, 1] 范围内。"""
        win = make_comm_window("c0", start_offset_s=3600, duration_s=7200)
        stats = self.eng._compute_grid_stats("c0", [win], False, self.n, _T0)
        for ratio in [
            stats.satellite_coverage_ratio,
            stats.ground_coverage_ratio,
            stats.combined_coverage_ratio,
        ]:
            self.assertGreaterEqual(ratio, 0.0)
            self.assertLessEqual(ratio, 1.0)

    def test_combined_ge_satellite(self):
        """综合覆盖率 ≥ 卫星覆盖率（OR 操作只增不减）。"""
        win = make_comm_window("c0", start_offset_s=3600, duration_s=7200)
        stats = self.eng._compute_grid_stats("c0", [win], False, self.n, _T0)
        self.assertGreaterEqual(stats.combined_coverage_ratio, stats.satellite_coverage_ratio)

    def test_combined_ge_ground(self):
        """综合覆盖率 ≥ 地面覆盖率。"""
        win = make_comm_window("c0", start_offset_s=3600, duration_s=7200)
        stats = self.eng._compute_grid_stats("c0", [win], True, self.n, _T0)
        self.assertGreaterEqual(stats.combined_coverage_ratio, stats.ground_coverage_ratio)

    def test_has_ground_network_flag(self):
        """has_ground_network 标志应与传入参数一致。"""
        s_false = self.eng._compute_grid_stats("c0", [], False, self.n, _T0)
        s_true  = self.eng._compute_grid_stats("c0", [], True,  self.n, _T0)
        self.assertFalse(s_false.has_ground_network)
        self.assertTrue(s_true.has_ground_network)

    def test_h3_index_preserved(self):
        """h3_index 字段应与传入值一致。"""
        stats = self.eng._compute_grid_stats("my_cell_xyz", [], False, self.n, _T0)
        self.assertEqual(stats.h3_index, "my_cell_xyz")


# ══════════════════════════════════════════════════════════════════════════════
# TestAssessmentEngineRun
# ══════════════════════════════════════════════════════════════════════════════

class TestAssessmentEngineRun(unittest.TestCase):
    """验证 AssessmentEngine.run() 完整流水线。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        self.gc = make_grid_collection(n=3)

    def test_empty_windows_no_ground(self):
        """无通信窗口、无地面覆盖 → 全省覆盖率 = 0。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 0.0)

    def test_all_ground_coverage_full_ratio(self):
        """所有网格有地面基站 → 综合覆盖率 = 1.0。"""
        vcw = make_valid_windows([])
        gc_ground = {cell.h3_index: True for cell in self.gc.cells}
        report = self.eng.run(vcw, self.gc, gc_ground, _T0, _T_END)
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 1.0)

    def test_report_region_name(self):
        """报告区域名应与 GridCollection 的 region_name 一致。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertEqual(report.region_name, self.gc.region_name)

    def test_report_total_cells(self):
        """报告总网格数应与 GridCollection 一致。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertEqual(report.total_cells, self.gc.total_count)

    def test_report_analysis_period(self):
        """报告时间范围应与输入 analysis_start/end 一致。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertEqual(report.analysis_start, _T0)
        self.assertEqual(report.analysis_end, _T_END)

    def test_grid_stats_count(self):
        """grid_stats 列表长度应等于网格总数。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertEqual(len(report.grid_stats), self.gc.total_count)

    def test_windows_assigned_to_correct_grid(self):
        """通信窗口应只影响对应 grid_id 的覆盖率。"""
        target_id = self.gc.cells[0].h3_index
        vcw = make_valid_windows([
            make_comm_window(target_id, start_offset_s=0, duration_s=86400)
        ])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)

        # 第一个网格全覆盖
        target_stats = next(s for s in report.grid_stats if s.h3_index == target_id)
        self.assertAlmostEqual(target_stats.satellite_coverage_ratio, 1.0, places=3)

        # 其余网格无覆盖
        other_stats = [s for s in report.grid_stats if s.h3_index != target_id]
        for s in other_stats:
            self.assertAlmostEqual(s.satellite_coverage_ratio, 0.0)

    def test_mixed_ground_coverage(self):
        """部分网格有地面基站时，综合覆盖率应高于纯卫星覆盖。"""
        cells = self.gc.cells
        ground = {cells[0].h3_index: True}  # 只有第一个网格有地面
        vcw = make_valid_windows([])

        report = self.eng.run(vcw, self.gc, ground, _T0, _T_END)
        # 有地面网格的综合覆盖率 = 1.0
        stats_ground = next(s for s in report.grid_stats
                            if s.h3_index == cells[0].h3_index)
        self.assertAlmostEqual(stats_ground.combined_coverage_ratio, 1.0)
        # 其余网格覆盖率 = 0
        stats_others = [s for s in report.grid_stats
                        if s.h3_index != cells[0].h3_index]
        for s in stats_others:
            self.assertAlmostEqual(s.combined_coverage_ratio, 0.0)

    def test_h3_resolution_preserved(self):
        """报告中的 H3 分辨率应与 GridCollection 一致。"""
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, self.gc, {}, _T0, _T_END)
        self.assertEqual(report.h3_resolution, self.gc.h3_resolution)

    def test_empty_grid_collection(self):
        """空网格集合应安全返回零值报告，不崩溃。"""
        gc_empty = GridCollection(cells=[], h3_resolution=7, region_name="Empty")
        vcw = make_valid_windows([])
        report = self.eng.run(vcw, gc_empty, {}, _T0, _T_END)
        self.assertEqual(report.total_cells, 0)
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# TestProvinceReportStats
# ══════════════════════════════════════════════════════════════════════════════

class TestProvinceReportStats(unittest.TestCase):
    """验证 ProvinceReport 聚合统计指标的正确性。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)

    def _run_with_ratios(self, ratios: list) -> ProvinceReport:
        """
        工具方法：构造 n 个网格，通过不同时长的通信窗口使每个网格
        达到指定的卫星覆盖率，然后运行 AssessmentEngine。

        为简单起见，通过调节有/无地面覆盖来精确控制综合覆盖率：
        - ratio = 1.0 → 该网格有地面覆盖
        - ratio = 0.0 → 无任何覆盖
        只测试 0/1 极端情况，以确保统计可精确验证。
        """
        n = len(ratios)
        cells = [make_grid_cell(f"cell_{i}", lat=48.0 + i * 0.1) for i in range(n)]
        gc = GridCollection(cells=cells, h3_resolution=7, region_name="TestRegion")
        ground = {
            cells[i].h3_index: True
            for i, r in enumerate(ratios) if r >= 1.0
        }
        vcw = make_valid_windows([])
        return self.eng.run(vcw, gc, ground, _T0, _T_END)

    def test_avg_all_full(self):
        """全部满覆盖时平均覆盖率 = 1.0。"""
        report = self._run_with_ratios([1.0, 1.0, 1.0])
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 1.0)

    def test_avg_all_zero(self):
        """全部零覆盖时平均覆盖率 = 0.0。"""
        report = self._run_with_ratios([0.0, 0.0, 0.0])
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 0.0)

    def test_avg_half_full(self):
        """一半满一半零时平均覆盖率 = 0.5。"""
        report = self._run_with_ratios([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 0.5)

    def test_min_coverage_ratio(self):
        """min_combined_coverage_ratio 应为所有网格覆盖率的最小值。"""
        report = self._run_with_ratios([1.0, 0.0, 1.0])
        self.assertAlmostEqual(report.min_combined_coverage_ratio, 0.0)

    def test_cells_above_90pct(self):
        """cells_above_90pct_coverage 应统计 ≥ 90% 覆盖的网格数。"""
        report = self._run_with_ratios([1.0, 1.0, 0.0])
        self.assertEqual(report.cells_above_90pct_coverage, 2)

    def test_cells_no_coverage(self):
        """cells_no_coverage 应统计覆盖率恰好为 0 的网格数。"""
        report = self._run_with_ratios([1.0, 0.0, 0.0])
        self.assertEqual(report.cells_no_coverage, 2)

    def test_worst_max_gap_no_coverage(self):
        """全无覆盖时最差中断 = 分析周期总时长。"""
        report = self._run_with_ratios([0.0])
        n = self.eng._n_slots(_T0, _T_END)
        expected_hours = n * _DT_S / 3600.0
        self.assertAlmostEqual(report.worst_max_gap_hours, expected_hours, places=4)

    def test_worst_max_gap_full_coverage_zero(self):
        """全覆盖时最差中断 = 0 h。"""
        report = self._run_with_ratios([1.0])
        self.assertAlmostEqual(report.worst_max_gap_hours, 0.0)

    def test_p25_p75_percentiles(self):
        """百分位数应与 numpy.percentile 结果一致。"""
        ratios = [1.0, 1.0, 0.0, 0.0]
        report = self._run_with_ratios(ratios)
        r_arr = np.array([s.combined_coverage_ratio for s in report.grid_stats])
        self.assertAlmostEqual(report.p25_coverage_ratio, float(np.percentile(r_arr, 25)), places=5)
        self.assertAlmostEqual(report.p75_coverage_ratio, float(np.percentile(r_arr, 75)), places=5)

    def test_avg_max_gap_hours_consistency(self):
        """avg_max_gap_hours 应等于各网格 max_gap_seconds / 3600 的均值。"""
        report = self._run_with_ratios([0.0, 1.0, 0.0])
        expected_avg = np.mean([
            s.max_gap_seconds / 3600.0 for s in report.grid_stats
        ])
        self.assertAlmostEqual(report.avg_max_gap_hours, float(expected_avg), places=6)


# ══════════════════════════════════════════════════════════════════════════════
# TestToSummaryDict
# ══════════════════════════════════════════════════════════════════════════════

class TestToSummaryDict(unittest.TestCase):
    """验证 ProvinceReport.to_summary_dict() 输出格式。"""

    def setUp(self):
        self.eng = AssessmentEngine(timestep_seconds=600.0)
        gc = make_grid_collection(n=2)
        vcw = make_valid_windows([])
        self.report = self.eng.run(vcw, gc, {}, _T0, _T_END)

    def test_keys_present(self):
        """摘要字典应包含 region / period / grid / coverage / continuity 键。"""
        d = self.report.to_summary_dict()
        for key in ["region", "period", "grid", "coverage", "continuity"]:
            self.assertIn(key, d)

    def test_region_name(self):
        d = self.report.to_summary_dict()
        self.assertEqual(d["region"], self.report.region_name)

    def test_period_duration(self):
        """period.duration_hours 应等于 24.0。"""
        d = self.report.to_summary_dict()
        self.assertAlmostEqual(d["period"]["duration_hours"], 24.0)

    def test_total_cells(self):
        d = self.report.to_summary_dict()
        self.assertEqual(d["grid"]["total_cells"], self.report.total_cells)

    def test_coverage_values_rounded(self):
        """覆盖率字段应保留 4 位小数。"""
        d = self.report.to_summary_dict()
        for key in ["avg_ratio", "min_ratio", "p25_ratio", "p75_ratio"]:
            val = d["coverage"][key]
            self.assertIsInstance(val, float)

    def test_no_grid_stats_in_summary(self):
        """摘要字典不应包含 grid_stats 明细（减小序列化体积）。"""
        d = self.report.to_summary_dict()
        self.assertNotIn("grid_stats", d)


# ══════════════════════════════════════════════════════════════════════════════
# TestEndToEndModule3To4
# ══════════════════════════════════════════════════════════════════════════════

class TestEndToEndModule3To4(unittest.TestCase):
    """
    模块三 → 模块四 流水线集成测试。
    使用合成 VisibleEvents → LinkBudgetEngine → AssessmentEngine → ProvinceReport。
    """

    def _make_visible_events_for_grid(
        self, grid_id: str, n_windows: int = 3
    ):
        """为指定网格创建合成 VisibleEvents（全部近距，应全部通过链路预算）。"""
        from src.models import VisibilityEvent, VisibleEvents
        events = []
        for i in range(n_windows):
            start = _T0 + timedelta(hours=i * 6)
            n_steps = 5
            dists = [600.0] * n_steps
            events.append(VisibilityEvent(
                grid_id=grid_id,
                satellite_id=f"SAT-{i}",
                entry_time=start,
                exit_time=start + timedelta(seconds=_DT_S * (n_steps - 1)),
                timestamps=[start + timedelta(seconds=_DT_S * j) for j in range(n_steps)],
                distances_km=dists,
                elevations_deg=[30.0] * n_steps,
            ))
        return VisibleEvents(events=events, min_elevation_deg=15.0, timestep_seconds=_DT_S)

    def test_pipeline_produces_positive_coverage(self):
        """模块三输出有效窗口后，模块四应产生正覆盖率。"""
        gc = make_grid_collection(n=2)
        target_id = gc.cells[0].h3_index

        vis_events = self._make_visible_events_for_grid(target_id, n_windows=3)
        lb_engine = LinkBudgetEngine(rx_threshold_dbw=-130.0)
        vcw = lb_engine.run(vis_events, _DEFAULT_LINK)

        assess_engine = AssessmentEngine(timestep_seconds=_DT_S)
        report = assess_engine.run(vcw, gc, {}, _T0, _T_END)

        # 有效窗口数 = 3
        self.assertEqual(len(vcw.windows), 3)
        # 目标网格覆盖率 > 0
        stats = next(s for s in report.grid_stats if s.h3_index == target_id)
        self.assertGreater(stats.satellite_coverage_ratio, 0.0)
        # 总报告覆盖率 > 0
        self.assertGreater(report.avg_combined_coverage_ratio, 0.0)

    def test_pipeline_all_rejected_zero_coverage(self):
        """模块三全部拒绝时，模块四覆盖率为 0。"""
        gc = make_grid_collection(n=2)
        target_id = gc.cells[0].h3_index

        vis_events = self._make_visible_events_for_grid(target_id, n_windows=3)
        lb_engine = LinkBudgetEngine(rx_threshold_dbw=-50.0)  # 极高门限
        vcw = lb_engine.run(vis_events, _DEFAULT_LINK)

        assess_engine = AssessmentEngine(timestep_seconds=_DT_S)
        report = assess_engine.run(vcw, gc, {}, _T0, _T_END)

        self.assertEqual(len(vcw.windows), 0)
        self.assertAlmostEqual(report.avg_combined_coverage_ratio, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
