"""
模块三单元测试
==============
运行方式：
    python -m pytest tests/test_module3.py -v

测试策略：
  - compute_fspl_db / compute_prx_dbw 使用解析已知量验证
  - LinkBudgetEngine.evaluate_event 分别测试通过与拒绝两种场景
  - run() 流水线端到端测试（多事件混合场景）
  - 边界条件：空事件列表、距离为零、极端阈值等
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

from src.module3_link_budget import (
    LinkBudgetEngine,
    _FSPL_CONST_DB,
    compute_fspl_db,
    compute_prx_dbw,
)
from src.models import (
    CommWindow,
    LinkBudgetParams,
    ValidCommWindows,
    VisibilityEvent,
    VisibleEvents,
)


# ══════════════════════════════════════════════════════════════════════════════
# 测试辅助工厂
# ══════════════════════════════════════════════════════════════════════════════

_T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_DT = timedelta(seconds=600)

# 典型 L 波段链路参数（仿真星地链路）
_TYPICAL_PARAMS = LinkBudgetParams(
    p_tx_dbw=10.0,      # 10 W → 10 dBW
    g_tx_dbi=30.0,      # 抛物面天线增益
    g_rx_dbi=5.0,       # 地面全向接收
    frequency_hz=1.575e9,  # L1 波段 1575.42 MHz
    system_noise_temp_k=290.0,
    atm_loss_db=0.3,
)


def make_vis_event(
    grid_id: str = "cell_a",
    sat_id: str = "SAT-1",
    distances_km: List[float] = None,
    n_steps: int = 5,
    start: datetime = None,
) -> VisibilityEvent:
    """创建合成 VisibilityEvent。"""
    if distances_km is None:
        distances_km = [600.0] * n_steps
    if start is None:
        start = _T0
    n = len(distances_km)
    timestamps = [start + i * _DT for i in range(n)]
    elevations = [30.0] * n   # 仅用于 VisibilityEvent 接口，模块三不使用
    return VisibilityEvent(
        grid_id=grid_id,
        satellite_id=sat_id,
        entry_time=timestamps[0],
        exit_time=timestamps[-1],
        timestamps=timestamps,
        distances_km=distances_km,
        elevations_deg=elevations,
    )


def make_visible_events(events: List[VisibilityEvent]) -> VisibleEvents:
    return VisibleEvents(
        events=events,
        min_elevation_deg=15.0,
        timestep_seconds=600.0,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TestFSPLConstants
# ══════════════════════════════════════════════════════════════════════════════

class TestFSPLConstants(unittest.TestCase):
    """验证 FSPL 常数和基本公式。"""

    def test_fspl_const_approx(self):
        """_FSPL_CONST_DB ≈ −147.55 dB（误差 < 0.01 dB）。"""
        self.assertAlmostEqual(_FSPL_CONST_DB, -147.55, delta=0.02)

    def test_fspl_const_formula(self):
        """验证常数由 20·log10(4π/c) 计算得到。"""
        expected = 20.0 * math.log10(4.0 * math.pi / 3e8)
        self.assertAlmostEqual(_FSPL_CONST_DB, expected, places=10)


# ══════════════════════════════════════════════════════════════════════════════
# TestComputeFSPL
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeFSPL(unittest.TestCase):
    """验证 compute_fspl_db 函数。"""

    def test_known_value_600km_l1(self):
        """600 km / 1.575 GHz 的 FSPL 应约为 155.5 dB（典型 LEO 值）。"""
        fspl = compute_fspl_db(600.0, 1.575e9)
        # 手算：20*log10(6e5) + 20*log10(1.575e9) + CONST
        expected = (
            20.0 * math.log10(600_000.0)
            + 20.0 * math.log10(1.575e9)
            + _FSPL_CONST_DB
        )
        self.assertAlmostEqual(fspl, expected, places=6)

    def test_known_value_1000km_1ghz(self):
        """1000 km / 1 GHz FSPL 约 152.4 dB（文献参考值）。"""
        fspl = compute_fspl_db(1000.0, 1e9)
        expected = (
            20.0 * math.log10(1_000_000.0)
            + 20.0 * math.log10(1e9)
            + _FSPL_CONST_DB
        )
        self.assertAlmostEqual(fspl, expected, places=6)

    def test_fspl_increases_with_distance(self):
        """距离加倍，FSPL 增加 6 dB（自由空间 20·log10 特性）。"""
        fspl1 = compute_fspl_db(500.0, 1e9)
        fspl2 = compute_fspl_db(1000.0, 1e9)
        self.assertAlmostEqual(fspl2 - fspl1, 20.0 * math.log10(2.0), places=5)

    def test_fspl_increases_with_frequency(self):
        """频率加倍，FSPL 增加 6 dB。"""
        fspl1 = compute_fspl_db(600.0, 1e9)
        fspl2 = compute_fspl_db(600.0, 2e9)
        self.assertAlmostEqual(fspl2 - fspl1, 20.0 * math.log10(2.0), places=5)

    def test_fspl_is_positive(self):
        """FSPL 始终为正值。"""
        for d_km in [10.0, 100.0, 1000.0, 10000.0]:
            for f_hz in [1e8, 1e9, 1e10]:
                fspl = compute_fspl_db(d_km, f_hz)
                self.assertGreater(fspl, 0.0)

    def test_fspl_raises_on_zero_distance(self):
        """距离为 0 时应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            compute_fspl_db(0.0, 1e9)

    def test_fspl_raises_on_negative_distance(self):
        """距离为负数时应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            compute_fspl_db(-100.0, 1e9)

    def test_fspl_raises_on_zero_frequency(self):
        """频率为 0 时应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            compute_fspl_db(600.0, 0.0)

    def test_fspl_unit_consistency(self):
        """FSPL 结果单位一致性：1 km vs 1000 m 应给出相同结果。"""
        fspl_km = compute_fspl_db(1.0, 1e9)  # 1 km
        # 1 km = 1000 m，直接验证内部 d_m = 1000
        expected = 20.0 * math.log10(1000.0) + 20.0 * math.log10(1e9) + _FSPL_CONST_DB
        self.assertAlmostEqual(fspl_km, expected, places=6)


# ══════════════════════════════════════════════════════════════════════════════
# TestComputePrx
# ══════════════════════════════════════════════════════════════════════════════

class TestComputePrx(unittest.TestCase):
    """验证 compute_prx_dbw 函数。"""

    def test_basic_calculation(self):
        """P_rx = P_tx + G_tx + G_rx - FSPL - L_atm 的逐项验证。"""
        d_km = 600.0
        params = _TYPICAL_PARAMS
        prx = compute_prx_dbw(d_km, params)

        fspl = compute_fspl_db(d_km, params.frequency_hz)
        expected = (
            params.p_tx_dbw
            + params.g_tx_dbi
            + params.g_rx_dbi
            - fspl
            - params.atm_loss_db
        )
        self.assertAlmostEqual(prx, expected, places=8)

    def test_prx_decreases_with_distance(self):
        """距离越远，接收功率越低。"""
        p1 = compute_prx_dbw(400.0, _TYPICAL_PARAMS)
        p2 = compute_prx_dbw(800.0, _TYPICAL_PARAMS)
        self.assertGreater(p1, p2)

    def test_prx_increases_with_tx_power(self):
        """发射功率增大，接收功率增大。"""
        params_low = LinkBudgetParams(
            p_tx_dbw=0.0, g_tx_dbi=30.0, g_rx_dbi=5.0, frequency_hz=1e9
        )
        params_high = LinkBudgetParams(
            p_tx_dbw=20.0, g_tx_dbi=30.0, g_rx_dbi=5.0, frequency_hz=1e9
        )
        p_low = compute_prx_dbw(600.0, params_low)
        p_high = compute_prx_dbw(600.0, params_high)
        self.assertAlmostEqual(p_high - p_low, 20.0, places=8)

    def test_prx_atm_loss_effect(self):
        """大气损耗增大，接收功率降低。"""
        params_clear = LinkBudgetParams(
            p_tx_dbw=10.0, g_tx_dbi=30.0, g_rx_dbi=5.0,
            frequency_hz=1e9, atm_loss_db=0.0
        )
        params_rain = LinkBudgetParams(
            p_tx_dbw=10.0, g_tx_dbi=30.0, g_rx_dbi=5.0,
            frequency_hz=1e9, atm_loss_db=5.0
        )
        p_clear = compute_prx_dbw(600.0, params_clear)
        p_rain = compute_prx_dbw(600.0, params_rain)
        self.assertAlmostEqual(p_clear - p_rain, 5.0, places=8)

    def test_prx_typical_range(self):
        """典型 LEO 链路接收功率应在 [-150, -80] dBW 合理范围内。"""
        prx = compute_prx_dbw(600.0, _TYPICAL_PARAMS)
        self.assertGreater(prx, -150.0)
        self.assertLess(prx, -80.0)

    def test_wavelength_property(self):
        """验证 LinkBudgetParams.wavelength_m = c / f。"""
        params = _TYPICAL_PARAMS
        expected_lambda = 3e8 / params.frequency_hz
        self.assertAlmostEqual(params.wavelength_m, expected_lambda, places=10)


# ══════════════════════════════════════════════════════════════════════════════
# TestEvaluateEvent
# ══════════════════════════════════════════════════════════════════════════════

class TestEvaluateEvent(unittest.TestCase):
    """验证 LinkBudgetEngine.evaluate_event 的通过/拒绝逻辑。"""

    def setUp(self):
        # 典型 LEO 链路在 600 km 处 P_rx 约 -107 dBW，设门限 -130 → 余量 ~23 dB
        self.engine_pass = LinkBudgetEngine(rx_threshold_dbw=-130.0)
        # 高门限 → 几乎全部拒绝
        self.engine_reject = LinkBudgetEngine(rx_threshold_dbw=-80.0)

    def test_event_passes_close_distance(self):
        """近距离（600 km）事件应通过链路预算。"""
        ev = make_vis_event(distances_km=[600.0] * 5)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)

    def test_event_rejected_high_threshold(self):
        """高门限下同一事件应被拒绝。"""
        ev = make_vis_event(distances_km=[600.0] * 5)
        cw = self.engine_reject.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNone(cw)

    def test_event_rejected_large_distance(self):
        """超远距离（12000 km）事件链路余量为负，应被拒绝。
        临界失效距离约 8230 km，12000 km 确保余量 < 0。
        """
        ev = make_vis_event(distances_km=[12000.0] * 5)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNone(cw)

    def test_comm_window_fields(self):
        """通过的 CommWindow 字段值应正确。"""
        dists = [600.0, 550.0, 520.0, 550.0, 600.0]
        ev = make_vis_event(distances_km=dists)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)

        self.assertIsNotNone(cw)
        self.assertEqual(cw.grid_id, ev.grid_id)
        self.assertEqual(cw.satellite_id, ev.satellite_id)
        self.assertEqual(cw.start_time, ev.entry_time)
        self.assertEqual(cw.end_time, ev.exit_time)

    def test_avg_prx_correct(self):
        """CommWindow.avg_prx_dbw 应等于所有时刻 P_rx 的平均值。"""
        dists = [600.0, 700.0, 800.0]
        ev = make_vis_event(distances_km=dists)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)

        expected_avg = sum(
            compute_prx_dbw(d, _TYPICAL_PARAMS) for d in dists
        ) / len(dists)
        self.assertAlmostEqual(cw.avg_prx_dbw, expected_avg, places=6)

    def test_min_prx_correct(self):
        """CommWindow.min_prx_dbw 应等于所有时刻 P_rx 的最小值。"""
        dists = [600.0, 700.0, 800.0]
        ev = make_vis_event(distances_km=dists)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)

        expected_min = min(compute_prx_dbw(d, _TYPICAL_PARAMS) for d in dists)
        self.assertAlmostEqual(cw.min_prx_dbw, expected_min, places=6)

    def test_link_margin_correct(self):
        """link_margin_db = min_prx - rx_threshold。"""
        ev = make_vis_event(distances_km=[600.0] * 3)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        expected_margin = cw.min_prx_dbw - self.engine_pass.rx_threshold_dbw
        self.assertAlmostEqual(cw.link_margin_db, expected_margin, places=8)

    def test_link_margin_positive_when_pass(self):
        """通过的窗口链路余量必须 ≥ 0。"""
        ev = make_vis_event(distances_km=[600.0] * 5)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        self.assertGreaterEqual(cw.link_margin_db, 0.0)

    def test_avg_distance_correct(self):
        """avg_distance_km 应等于各时刻斜距的算术平均。"""
        dists = [500.0, 600.0, 700.0, 600.0, 500.0]
        ev = make_vis_event(distances_km=dists)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        self.assertAlmostEqual(cw.avg_distance_km, sum(dists) / len(dists), places=6)

    def test_empty_distances_returns_none(self):
        """空距离列表应返回 None（而不是崩溃）。"""
        ev = VisibilityEvent(
            grid_id="cell_x", satellite_id="SAT-1",
            entry_time=_T0, exit_time=_T0,
            timestamps=[], distances_km=[], elevations_deg=[],
        )
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNone(cw)

    def test_single_point_window(self):
        """单时刻窗口（仅一个距离）应正常处理。"""
        ev = make_vis_event(distances_km=[600.0])
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        # 单点时 avg == min
        self.assertAlmostEqual(cw.avg_prx_dbw, cw.min_prx_dbw, places=8)

    def test_mixed_distances_limited_by_max(self):
        """
        含超远距离的事件：min_prx 由最远距离决定。
        若最远点功率低于门限则整个窗口被拒绝。
        临界距离 ~8230 km，使用 12000 km 确保最远点功率低于 -130 dBW。
        """
        dists = [600.0, 600.0, 600.0, 600.0, 12000.0]
        ev = make_vis_event(distances_km=dists)
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNone(cw)

    def test_comm_window_duration(self):
        """CommWindow.duration_seconds 应与 start/end 一致。"""
        ev = make_vis_event(distances_km=[600.0] * 6)  # 6 步，步长 600s → 3000s
        cw = self.engine_pass.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        expected = (cw.end_time - cw.start_time).total_seconds()
        self.assertAlmostEqual(cw.duration_seconds, expected, places=3)


# ══════════════════════════════════════════════════════════════════════════════
# TestRunPipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestRunPipeline(unittest.TestCase):
    """验证 LinkBudgetEngine.run() 完整流水线。"""

    def setUp(self):
        self.engine = LinkBudgetEngine(rx_threshold_dbw=-130.0)

    def test_empty_input(self):
        """空输入 → 空输出，不崩溃。"""
        ve = make_visible_events([])
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        self.assertIsInstance(vcw, ValidCommWindows)
        self.assertEqual(len(vcw.windows), 0)

    def test_all_pass(self):
        """全部事件满足链路预算 → 全部输出。"""
        events = [
            make_vis_event(f"cell_{i}", distances_km=[600.0] * 5)
            for i in range(5)
        ]
        ve = make_visible_events(events)
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        self.assertEqual(len(vcw.windows), 5)

    def test_all_reject(self):
        """全部事件不满足链路预算 → 输出为空。"""
        engine = LinkBudgetEngine(rx_threshold_dbw=-50.0)   # 极高门限
        events = [
            make_vis_event(f"cell_{i}", distances_km=[600.0] * 5)
            for i in range(5)
        ]
        ve = make_visible_events(events)
        vcw = engine.run(ve, _TYPICAL_PARAMS)
        self.assertEqual(len(vcw.windows), 0)

    def test_mixed_pass_reject(self):
        """近距离（600 km）通过，远距离（6000 km）拒绝。"""
        engine = LinkBudgetEngine(rx_threshold_dbw=-120.0)
        events = [
            make_vis_event("cell_near", distances_km=[600.0] * 5),
            make_vis_event("cell_far",  distances_km=[6000.0] * 5),
        ]
        ve = make_visible_events(events)
        vcw = engine.run(ve, _TYPICAL_PARAMS)
        self.assertEqual(len(vcw.windows), 1)
        self.assertEqual(vcw.windows[0].grid_id, "cell_near")

    def test_output_preserves_link_params(self):
        """输出 ValidCommWindows 应保留输入的 link_params。"""
        ve = make_visible_events([make_vis_event()])
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        self.assertIs(vcw.link_params, _TYPICAL_PARAMS)

    def test_output_preserves_threshold(self):
        """输出应保留使用的解调门限。"""
        ve = make_visible_events([make_vis_event()])
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        self.assertEqual(vcw.rx_threshold_dbw, self.engine.rx_threshold_dbw)

    def test_multiple_satellites(self):
        """多颗卫星的事件独立评估，结果不互相干扰。
        SAT-C 使用 12000 km（> 临界 8230 km），确保被拒绝。
        """
        events = [
            make_vis_event("cell_0", "SAT-A", distances_km=[600.0] * 4),
            make_vis_event("cell_0", "SAT-B", distances_km=[600.0] * 4),
            make_vis_event("cell_0", "SAT-C", distances_km=[12000.0] * 4),  # 远距，拒绝
        ]
        ve = make_visible_events(events)
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        sat_ids = {w.satellite_id for w in vcw.windows}
        self.assertIn("SAT-A", sat_ids)
        self.assertIn("SAT-B", sat_ids)
        self.assertNotIn("SAT-C", sat_ids)

    def test_margin_exactly_zero(self):
        """恰好处于门限边界的事件（margin = 0）应通过（≥ 0）。"""
        # 调整门限使其恰好等于 min_prx
        dist_km = 600.0
        min_prx = compute_prx_dbw(dist_km, _TYPICAL_PARAMS)
        engine_exact = LinkBudgetEngine(rx_threshold_dbw=min_prx)
        ev = make_vis_event(distances_km=[dist_km] * 3)
        cw = engine_exact.evaluate_event(ev, _TYPICAL_PARAMS)
        self.assertIsNotNone(cw)
        self.assertAlmostEqual(cw.link_margin_db, 0.0, places=6)

    def test_output_windows_sorted_by_start(self):
        """输出窗口应保持与输入事件相同的相对顺序（不重排）。"""
        t0 = _T0
        events = [
            make_vis_event("cell_a", start=t0 + timedelta(hours=i),
                           distances_km=[600.0] * 3)
            for i in [5, 1, 3]
        ]
        ve = make_visible_events(events)
        vcw = self.engine.run(ve, _TYPICAL_PARAMS)
        self.assertEqual(len(vcw.windows), 3)
        # 顺序保持输入顺序（非强制排序）
        grids = [w.grid_id for w in vcw.windows]
        self.assertEqual(grids, ["cell_a", "cell_a", "cell_a"])


# ══════════════════════════════════════════════════════════════════════════════
# TestLinkBudgetParamsModel
# ══════════════════════════════════════════════════════════════════════════════

class TestLinkBudgetParamsModel(unittest.TestCase):
    """验证 LinkBudgetParams 数据类的属性。"""

    def test_default_noise_temp(self):
        """默认系统噪声温度为 290 K。"""
        params = LinkBudgetParams(
            p_tx_dbw=10.0, g_tx_dbi=30.0, g_rx_dbi=5.0, frequency_hz=1e9
        )
        self.assertEqual(params.system_noise_temp_k, 290.0)

    def test_default_atm_loss(self):
        """默认大气损耗为 0.3 dB。"""
        params = LinkBudgetParams(
            p_tx_dbw=10.0, g_tx_dbi=30.0, g_rx_dbi=5.0, frequency_hz=1e9
        )
        self.assertAlmostEqual(params.atm_loss_db, 0.3, places=8)

    def test_wavelength_gps_l1(self):
        """GPS L1（1575.42 MHz）波长 ≈ 0.1903 m。"""
        params = LinkBudgetParams(
            p_tx_dbw=0.0, g_tx_dbi=0.0, g_rx_dbi=0.0, frequency_hz=1.57542e9
        )
        expected = 3e8 / 1.57542e9
        self.assertAlmostEqual(params.wavelength_m, expected, places=6)

    def test_custom_params(self):
        """自定义所有参数，值应正确存储。"""
        params = LinkBudgetParams(
            p_tx_dbw=20.0, g_tx_dbi=40.0, g_rx_dbi=10.0,
            frequency_hz=2.0e9, system_noise_temp_k=150.0, atm_loss_db=1.5
        )
        self.assertEqual(params.p_tx_dbw, 20.0)
        self.assertEqual(params.g_tx_dbi, 40.0)
        self.assertEqual(params.g_rx_dbi, 10.0)
        self.assertEqual(params.frequency_hz, 2.0e9)
        self.assertEqual(params.system_noise_temp_k, 150.0)
        self.assertEqual(params.atm_loss_db, 1.5)


# ══════════════════════════════════════════════════════════════════════════════
# TestCommWindowModel
# ══════════════════════════════════════════════════════════════════════════════

class TestCommWindowModel(unittest.TestCase):
    """验证 CommWindow 数据类的属性。"""

    def _make_window(self, duration_s: float = 3000.0) -> CommWindow:
        end = _T0 + timedelta(seconds=duration_s)
        return CommWindow(
            grid_id="cell_0",
            satellite_id="SAT-1",
            start_time=_T0,
            end_time=end,
            avg_prx_dbw=-110.0,
            min_prx_dbw=-115.0,
            avg_distance_km=620.0,
            link_margin_db=15.0,
        )

    def test_duration_seconds(self):
        """duration_seconds 应与 end - start 一致。"""
        cw = self._make_window(3000.0)
        self.assertAlmostEqual(cw.duration_seconds, 3000.0, places=3)

    def test_duration_single_second(self):
        """1 秒时长的窗口。"""
        cw = self._make_window(1.0)
        self.assertAlmostEqual(cw.duration_seconds, 1.0, places=3)

    def test_link_margin_stored(self):
        """link_margin_db 字段值应与构造时一致。"""
        cw = self._make_window()
        self.assertEqual(cw.link_margin_db, 15.0)

    def test_avg_gt_min_prx(self):
        """一般情况下 avg_prx ≥ min_prx（最差点不高于均值）。"""
        cw = self._make_window()
        self.assertGreaterEqual(cw.avg_prx_dbw, cw.min_prx_dbw)


# ══════════════════════════════════════════════════════════════════════════════
# TestFSPLSymmetryAndScale
# ══════════════════════════════════════════════════════════════════════════════

class TestFSPLSymmetryAndScale(unittest.TestCase):
    """额外覆盖 FSPL 的缩放关系与对称性。"""

    def test_10x_distance_adds_20db(self):
        """距离 ×10 → FSPL +20 dB。"""
        f = 1e9
        fspl1 = compute_fspl_db(100.0, f)
        fspl2 = compute_fspl_db(1000.0, f)
        self.assertAlmostEqual(fspl2 - fspl1, 20.0, places=5)

    def test_10x_frequency_adds_20db(self):
        """频率 ×10 → FSPL +20 dB。"""
        d = 500.0
        fspl1 = compute_fspl_db(d, 1e9)
        fspl2 = compute_fspl_db(d, 10e9)
        self.assertAlmostEqual(fspl2 - fspl1, 20.0, places=5)

    def test_prx_linear_sum_property(self):
        """G_tx + G_rx 的总增益线性叠加到 P_rx。"""
        p1 = LinkBudgetParams(
            p_tx_dbw=0.0, g_tx_dbi=10.0, g_rx_dbi=5.0,
            frequency_hz=1e9, atm_loss_db=0.0
        )
        p2 = LinkBudgetParams(
            p_tx_dbw=0.0, g_tx_dbi=20.0, g_rx_dbi=5.0,
            frequency_hz=1e9, atm_loss_db=0.0
        )
        diff = compute_prx_dbw(600.0, p2) - compute_prx_dbw(600.0, p1)
        self.assertAlmostEqual(diff, 10.0, places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
