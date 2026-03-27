"""
模块一单元测试
==============
运行方式：
    cd test1/
    python -m pytest tests/test_module1.py -v

或不依赖 pytest：
    python -m unittest tests.test_module1 -v

测试策略：
  - 所有测试均使用合成数据（无需真实 GeoJSON / DEM 文件），
    可在离线环境下执行。
  - h3 / sgp4 未安装时相关测试自动跳过，而非报错。
  - TLE 校验和由 fix_tle_checksum() 自动修复，避免因手工输入错误而失败。
"""

from __future__ import annotations

import math
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np

# 确保可从项目根目录导入 src 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── 可选依赖可用性检测（必须在所有 skipUnless 装饰器之前）────────────────────
try:
    import h3 as _h3_chk
    _H3_AVAILABLE = True
    _H3_V4 = hasattr(_h3_chk, "cell_to_latlng")
except ImportError:
    _H3_AVAILABLE = False
    _H3_V4 = False

try:
    from sgp4.api import Satrec as _SatrecChk  # noqa: F401
    _SGP4_AVAILABLE = True
except ImportError:
    _SGP4_AVAILABLE = False

from src.module1_scenario import (
    DEMSampler,
    ScenarioOrbitEngine,
    compute_gast_rad,
    fix_tle_checksum,
    geodetic_to_ecef,
    geodetic_to_ecef_batch,
    teme_to_ecef,
)
from src.models import ECEFCoord, GeoCoord, GridCell, GridCollection


# ══════════════════════════════════════════════════════════════════════════════
# 测试辅助：合成数据工厂
# ══════════════════════════════════════════════════════════════════════════════

class MockAffine:
    """
    最小化仿射变换对象，模拟 rasterio.transform.Affine 的接口。
    仅需满足 DEMSampler 内存模式所需的 4 个属性：a, e, c, f。

    对于北偏（north-up）光栅：
        a =  pixel_width  (度/列, 正数)
        e = -pixel_height (度/行, 负数)
        c =  左边界经度
        f =  上边界纬度
    """
    def __init__(self, pixel_width: float, pixel_height: float,
                 lon_min: float, lat_max: float) -> None:
        self.a = pixel_width       # 列方向比例（正）
        self.e = -pixel_height     # 行方向比例（负，north-up）
        self.c = lon_min           # 左边界（经度）
        self.f = lat_max           # 上边界（纬度）


def make_synthetic_dem(
    lat_min: float = 43.0, lat_max: float = 54.0,
    lon_min: float = 121.0, lon_max: float = 136.0,
    rows: int = 55, cols: int = 75,
    seed: int = 42,
) -> dict:
    """
    生成黑龙江省近似范围内的合成 DEM 内存字典。

    高程模型：基础高程 200 m + 随机地形扰动 0~600 m，
    模拟大兴安岭、小兴安岭等地形特征。
    """
    rng = np.random.default_rng(seed)
    # 地形：低频起伏（模拟山脉走向）
    base = np.ones((rows, cols)) * 200.0
    # 叠加平滑低频地形
    x = np.linspace(0, 4 * math.pi, cols)
    y = np.linspace(0, 2 * math.pi, rows)
    xx, yy = np.meshgrid(x, y)
    terrain = 300.0 * (np.sin(xx / 2) * np.cos(yy) + 1) / 2
    noise = rng.uniform(0, 50, size=(rows, cols))
    data = (base + terrain + noise).astype(np.float32)

    pixel_w = (lon_max - lon_min) / cols
    pixel_h = (lat_max - lat_min) / rows
    transform = MockAffine(pixel_w, pixel_h, lon_min, lat_max)

    return {
        "data":      data,
        "transform": transform,
        "bounds":    (lon_min, lat_min, lon_max, lat_max),
        "nodata":    -9999.0,
    }


def make_heilongjiang_geojson() -> dict:
    """
    黑龙江省简化轮廓 GeoJSON Polygon（~15 个顶点，非精确行政边界）。
    仅用于 H3 网格填充测试；精确覆盖计算请使用官方矢量数据。

    大致范围：43.4°N – 53.6°N，121.2°E – 134.8°E
    """
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [121.2, 47.2],  # 西南角（鸡西/牡丹江附近）
                [122.5, 43.4],  # 南端（绥芬河以南）
                [127.0, 43.8],  # 东南（吉黑接壤）
                [130.5, 47.5],  # 东部（黑瞎子岛附近）
                [134.8, 48.4],  # 东北角（黑龙江与乌苏里江交汇）
                [134.5, 52.0],  # 北部（漠河以东）
                [131.0, 53.6],  # 最北端（漠河县）
                [126.0, 53.5],  # 西北（大兴安岭北段）
                [123.5, 52.5],  # 西北（内蒙古边界）
                [121.5, 50.0],  # 西部（大兴安岭）
                [121.2, 47.2],  # 闭合
            ]]
        },
        "properties": {"name": "黑龙江省（测试简化版）"}
    }


def make_sample_tles() -> List[Tuple[str, str, str]]:
    """
    返回若干合成 TLE 三元组 (name, line1, line2)，并自动修复校验和。

    使用 Vallado SGP4 标准测试向量（接近 J2000，确保可正常传播）：
      - 00005: 低椭圆度 LEO 测试卫星
      - 卫星 2: 模拟 LEO Walker 星座成员（倾角 97°）
    """
    raw_tles = [
        (
            "TEST-SAT-LEO-1  ",
            "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4750",
            "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413660",
        ),
        (
            "TEST-SAT-SSO-2  ",
            # 近圆 SSO 轨道，倾角 97.4°，高度约 500 km
            "1 99001U 24001A   24001.50000000  .00000000  00000-0  00000-0 0  9990",
            "2 99001  97.4000  30.0000 0001000  90.0000 270.1234 15.19000000000010",
        ),
    ]
    # 自动修复校验和（防止手工输入误差）
    fixed = []
    for name, l1, l2 in raw_tles:
        fixed.append((name, fix_tle_checksum(l1), fix_tle_checksum(l2)))
    return fixed


# ══════════════════════════════════════════════════════════════════════════════
# 1. 大地坐标 → ECEF 转换测试
# ══════════════════════════════════════════════════════════════════════════════

class TestGeodeticToECEF(unittest.TestCase):
    """验证 WGS-84 大地坐标 ↔ ECEF 转换的物理正确性。"""

    def test_equator_prime_meridian(self):
        """赤道 & 本初子午线（0°N, 0°E, 0m）→ X 轴方向，|r| = 长半轴 a。"""
        ecef = geodetic_to_ecef(0.0, 0.0, 0.0)
        self.assertAlmostEqual(ecef.x, 6_378_137.0, delta=1.0,
                               msg="X 应等于 WGS84 长半轴 a")
        self.assertAlmostEqual(ecef.y, 0.0, delta=1.0)
        self.assertAlmostEqual(ecef.z, 0.0, delta=1.0)

    def test_north_pole(self):
        """北极（90°N, 0°E, 0m）→ Z 轴方向，|r| ≈ WGS84 短半轴 b。"""
        ecef = geodetic_to_ecef(90.0, 0.0, 0.0)
        b = 6_356_752.314  # WGS84 短半轴（米）
        self.assertAlmostEqual(ecef.z, b, delta=2.0,
                               msg="Z 应等于 WGS84 短半轴 b")
        self.assertAlmostEqual(ecef.x, 0.0, delta=1.0)
        self.assertAlmostEqual(ecef.y, 0.0, delta=1.0)

    def test_altitude_radial_offset(self):
        """高程增加 10 km 时，|r_ecef| 应增加约 10 km。"""
        e0 = geodetic_to_ecef(45.0, 90.0, 0.0)
        e1 = geodetic_to_ecef(45.0, 90.0, 10_000.0)
        r0 = e0.radius_m
        r1 = e1.radius_m
        self.assertAlmostEqual(r1 - r0, 10_000.0, delta=1.0,
                               msg="高程偏移应体现在径向距离上")

    def test_heilongjiang_region_ecef(self):
        """黑龙江典型点（48°N, 128°E, 300m）ECEF 坐标应在合理范围内。"""
        ecef = geodetic_to_ecef(48.0, 128.0, 300.0)
        # 地心距离应在 [6350, 6380] km 范围
        r_km = ecef.radius_m / 1000.0
        self.assertGreater(r_km, 6_350.0)
        self.assertLess(r_km, 6_380.0)
        # 128°E：cos(128°) < 0，X 为负；sin(128°) > 0，Y 为正；48°N，Z 为正
        self.assertLess(ecef.x, 0,
                        msg="128°E 对应 cos(128°)<0，X 分量应为负")
        self.assertGreater(ecef.y, 0,
                           msg="128°E 对应 sin(128°)>0，Y 分量应为正")
        self.assertGreater(ecef.z, 0,
                           msg="48°N 北纬，Z 分量应为正")

    def test_batch_equals_single(self):
        """批量版本与逐点版本结果应完全一致。"""
        lats = np.array([0.0, 45.0, 90.0, -45.0, 48.0])
        lons = np.array([0.0, 90.0, 0.0, 45.0, 128.0])
        alts = np.array([0.0, 0.0, 0.0, 1000.0, 300.0])

        batch = geodetic_to_ecef_batch(lats, lons, alts)

        for i in range(len(lats)):
            single = geodetic_to_ecef(lats[i], lons[i], alts[i])
            self.assertAlmostEqual(batch[i, 0], single.x, places=3)
            self.assertAlmostEqual(batch[i, 1], single.y, places=3)
            self.assertAlmostEqual(batch[i, 2], single.z, places=3)

    def test_ecef_radius_on_surface(self):
        """地表点的 ECEF 半径应在 WGS84 极半径到赤道半径之间。"""
        test_points = [
            (0.0, 0.0), (30.0, 60.0), (60.0, 120.0), (85.0, 0.0)
        ]
        a = 6_378_137.0
        b = 6_356_752.314
        for lat, lon in test_points:
            ecef = geodetic_to_ecef(lat, lon, 0.0)
            r = ecef.radius_m
            self.assertGreaterEqual(r, b - 1.0,
                                    msg=f"({lat},{lon}) 半径应 >= 短半轴")
            self.assertLessEqual(r, a + 1.0,
                                 msg=f"({lat},{lon}) 半径应 <= 长半轴")


# ══════════════════════════════════════════════════════════════════════════════
# 2. GAST 计算测试
# ══════════════════════════════════════════════════════════════════════════════

class TestGASTComputation(unittest.TestCase):

    def test_range_valid(self):
        """GAST 结果应在 [0, 2π) 范围内。"""
        t = datetime(2024, 1, 1, 12, 0, 0)
        g = compute_gast_rad(t)
        self.assertGreaterEqual(g, 0.0)
        self.assertLess(g, 2 * math.pi)

    def test_6hour_rotation(self):
        """相差 6 小时对应地球旋转约 90°（允许 ±1° 误差）。"""
        t1 = datetime(2024, 1, 1, 0, 0, 0)
        t2 = datetime(2024, 1, 1, 6, 0, 0)
        g1 = compute_gast_rad(t1)
        g2 = compute_gast_rad(t2)
        diff_deg = math.degrees((g2 - g1) % (2 * math.pi))
        self.assertAlmostEqual(diff_deg, 90.0, delta=1.0,
                               msg="6 小时应对应约 90° 地球自转")

    def test_24hour_full_rotation(self):
        """相差 24 小时（太阳日）对应地球自转约 360.985°（恒星日差修正）。"""
        t1 = datetime(2024, 6, 1, 0, 0, 0)
        t2 = datetime(2024, 6, 2, 0, 0, 0)
        g1 = compute_gast_rad(t1)
        g2 = compute_gast_rad(t2)
        # 不取模：先得到原始差值（可能在 ±2π 附近）
        raw_diff_rad = g2 - g1
        # 加 2π 处理负值，再还原为度
        diff_deg = math.degrees(raw_diff_rad) % 360.0
        # 实际旋转量 = diff_deg + 360（因为转了一整圈多一点点）
        # 0.9856° 即是 360.9856° mod 360°
        # 所以验证 diff_deg 本身约 0.985° 即可
        self.assertAlmostEqual(diff_deg, 0.985, delta=0.01,
                               msg="24 小时额外旋转量（超过整圈部分）应约 0.985°")


# ══════════════════════════════════════════════════════════════════════════════
# 3. TEME → ECEF 旋转测试
# ══════════════════════════════════════════════════════════════════════════════

class TestTEMEToECEF(unittest.TestCase):

    def _iss_like_state(self):
        """模拟 ISS 在 TEME 坐标系下的典型位置（km）。"""
        return (
            (-3861.10, 5017.86, 3309.89),    # pos (km, TEME)
            (-4.78, -4.54, 4.25),             # vel (km/s, TEME)
        )

    def test_position_magnitude_preserved(self):
        """TEME → ECEF 旋转不改变位置向量的模长。"""
        t = datetime(2024, 1, 1, 12, 0, 0)
        pos_teme, vel_teme = self._iss_like_state()
        pos_ecef, _ = teme_to_ecef(pos_teme, vel_teme, t)

        r_teme = math.sqrt(sum(v ** 2 for v in pos_teme))
        r_ecef = math.sqrt(sum(v ** 2 for v in pos_ecef))
        self.assertAlmostEqual(r_teme, r_ecef, places=6,
                               msg="旋转不改变模长")

    def test_altitude_in_leo_range(self):
        """LEO 卫星高度应在 200–2000 km 范围。"""
        t = datetime(2024, 1, 1, 12, 0, 0)
        pos_teme, vel_teme = self._iss_like_state()
        pos_ecef, _ = teme_to_ecef(pos_teme, vel_teme, t)

        r_km = math.sqrt(sum(v ** 2 for v in pos_ecef))
        alt_km = r_km - 6371.0
        self.assertGreater(alt_km, 200.0, msg="高度应 > 200 km")
        self.assertLess(alt_km, 2000.0, msg="高度应 < 2000 km（LEO）")

    def test_velocity_magnitude_order(self):
        """LEO 卫星速度量级约 7.5–8.0 km/s。"""
        t = datetime(2024, 1, 1, 12, 0, 0)
        pos_teme, vel_teme = self._iss_like_state()
        _, vel_ecef = teme_to_ecef(pos_teme, vel_teme, t)

        v_km_s = math.sqrt(sum(v ** 2 for v in vel_ecef))
        self.assertGreater(v_km_s, 6.5, msg="速度应 > 6.5 km/s")
        self.assertLess(v_km_s, 9.0, msg="速度应 < 9.0 km/s")


# ══════════════════════════════════════════════════════════════════════════════
# 4. DEM 采样器测试
# ══════════════════════════════════════════════════════════════════════════════

class TestDEMSampler(unittest.TestCase):

    def setUp(self):
        self.dem_dict = make_synthetic_dem()

    def test_output_shape(self):
        """sample_batch 输出形状应与输入一致。"""
        with DEMSampler(self.dem_dict) as sampler:
            lats = np.array([48.0, 50.0, 52.0])
            lons = np.array([125.0, 128.0, 130.0])
            elev = sampler.sample_batch(lats, lons)
        self.assertEqual(elev.shape, (3,))

    def test_elevation_in_synthetic_range(self):
        """合成 DEM 高程应在 [0, 1000] m 范围内。"""
        with DEMSampler(self.dem_dict) as sampler:
            lats = np.linspace(44, 53, 30)
            lons = np.linspace(122, 134, 30)
            elev = sampler.sample_batch(lats, lons)
        self.assertTrue(np.all(elev >= 0.0), "高程应非负")
        self.assertTrue(np.all(elev <= 1000.0), "合成高程应 <= 1000 m")

    def test_out_of_bounds_returns_zero(self):
        """越界点（DEM 范围外）高程应返回 0.0。"""
        with DEMSampler(self.dem_dict) as sampler:
            lats = np.array([10.0])   # 远在黑龙江以南
            lons = np.array([50.0])
            elev = sampler.sample_batch(lats, lons)
        self.assertEqual(elev[0], 0.0)

    def test_context_manager(self):
        """上下文管理器（with 语句）不应抛出异常。"""
        try:
            with DEMSampler(self.dem_dict) as sampler:
                lats = np.array([48.0])
                lons = np.array([128.0])
                sampler.sample_batch(lats, lons)
        except Exception as e:
            self.fail(f"上下文管理器抛出异常：{e}")

    def test_array_property(self):
        """array 属性应返回形状正确的 numpy 矩阵。"""
        with DEMSampler(self.dem_dict) as sampler:
            arr = sampler.array
        self.assertIsNotNone(arr)
        self.assertEqual(arr.ndim, 2)
        rows, cols = arr.shape
        self.assertGreater(rows, 0)
        self.assertGreater(cols, 0)

    def test_large_batch_performance(self):
        """大批量采样（10000点）应在合理时间内完成（不超时即可）。"""
        rng = np.random.default_rng(0)
        lats = rng.uniform(44, 53, 10_000)
        lons = rng.uniform(122, 134, 10_000)
        with DEMSampler(self.dem_dict) as sampler:
            elev = sampler.sample_batch(lats, lons)
        self.assertEqual(elev.shape, (10_000,))


# ══════════════════════════════════════════════════════════════════════════════
# 5. TLE 校验和工具测试
# ══════════════════════════════════════════════════════════════════════════════

class TestTLEChecksum(unittest.TestCase):

    # 已知正确的 TLE（Vallado 测试向量）
    VALID_L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    VALID_L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"

    def test_valid_checksum_unchanged(self):
        """已知正确 TLE 经 fix_tle_checksum 后不应改变末位数字。"""
        fixed_l1 = fix_tle_checksum(self.VALID_L1)
        fixed_l2 = fix_tle_checksum(self.VALID_L2)
        self.assertEqual(fixed_l1[-1], self.VALID_L1[-1],
                         msg="正确校验和不应被修改")
        self.assertEqual(fixed_l2[-1], self.VALID_L2[-1])

    def test_wrong_checksum_corrected(self):
        """错误校验和应被 fix_tle_checksum 修正为正确值。"""
        wrong_l1 = self.VALID_L1[:-1] + "9"  # 故意篡改末位
        fixed = fix_tle_checksum(wrong_l1)
        self.assertEqual(fixed[-1], self.VALID_L1[-1],
                         msg="fix_tle_checksum 应修正为正确末位")

    def test_length_preserved(self):
        """修正后长度不变（仍为 69 字符）。"""
        fixed = fix_tle_checksum(self.VALID_L1)
        self.assertEqual(len(fixed), 69)


# ══════════════════════════════════════════════════════════════════════════════
# 6. H3 网格生成测试（需要 h3 库）
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(_H3_AVAILABLE, "h3 未安装，跳过 H3 网格测试")
class TestH3GridGeneration(unittest.TestCase):
    """验证 H3 网格生成的正确性（需要 h3 库）。"""

    def setUp(self):
        # 使用较低分辨率加速测试
        self.engine = ScenarioOrbitEngine(h3_resolution=4)
        self.geojson = make_heilongjiang_geojson()

    def test_generates_nonempty_grid(self):
        """黑龙江范围内应生成非空的 H3 网格集合。"""
        indices = self.engine.generate_h3_grid(self.geojson)
        self.assertGreater(len(indices), 0, "网格列表不应为空")

    def test_no_duplicate_cells(self):
        """生成的网格索引应无重复。"""
        indices = self.engine.generate_h3_grid(self.geojson)
        self.assertEqual(len(indices), len(set(indices)),
                         "网格索引不应有重复")

    def test_cell_centers_in_region(self):
        """网格中心点经纬度应大致落在黑龙江范围内。"""
        indices = self.engine.generate_h3_grid(self.geojson)
        # 抽查前 30 个
        for idx in indices[:30]:
            lat, lon = ScenarioOrbitEngine._h3_cell_to_latlng(idx)
            self.assertGreater(lat, 42.0,
                               msg=f"网格 {idx} 纬度 {lat:.2f}° 异常偏南")
            self.assertLess(lat, 55.0,
                            msg=f"网格 {idx} 纬度 {lat:.2f}° 异常偏北")
            self.assertGreater(lon, 119.0,
                               msg=f"网格 {idx} 经度 {lon:.2f}° 异常偏西")
            self.assertLess(lon, 136.0,
                            msg=f"网格 {idx} 经度 {lon:.2f}° 异常偏东")

    def test_feature_collection_input(self):
        """FeatureCollection 格式的 GeoJSON 也应被正确处理。"""
        fc = {
            "type": "FeatureCollection",
            "features": [make_heilongjiang_geojson()]
        }
        indices = self.engine.generate_h3_grid(fc)
        self.assertGreater(len(indices), 0)

    def test_higher_resolution_more_cells(self):
        """较高分辨率应产生更多网格（单调性检验）。"""
        engine_low = ScenarioOrbitEngine(h3_resolution=3)
        engine_high = ScenarioOrbitEngine(h3_resolution=5)
        geojson = make_heilongjiang_geojson()

        n_low = len(engine_low.generate_h3_grid(geojson))
        n_high = len(engine_high.generate_h3_grid(geojson))

        self.assertGreater(n_high, n_low,
                           msg="高分辨率应产生更多网格单元")


# ══════════════════════════════════════════════════════════════════════════════
# 7. GridCollection 构建测试（需要 h3 库）
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(_H3_AVAILABLE, "h3 未安装，跳过 GridCollection 测试")
class TestGridCollection(unittest.TestCase):

    def setUp(self):
        self.engine = ScenarioOrbitEngine(h3_resolution=4)
        self.geojson = make_heilongjiang_geojson()
        self.dem_dict = make_synthetic_dem()

    def test_build_returns_grid_collection(self):
        """build_grid_collection 应返回 GridCollection 对象。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(
                self.geojson, sampler, "黑龙江省测试"
            )
        self.assertIsInstance(gc, GridCollection)
        self.assertGreater(gc.total_count, 0)

    def test_total_count_matches_cells(self):
        """GridCollection.total_count 应等于 cells 列表长度。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)
        self.assertEqual(gc.total_count, len(gc.cells))

    def test_cells_have_valid_ecef(self):
        """每个网格的 ECEF 坐标模长应在合理地面高程范围内。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)

        for cell in gc.cells[:20]:  # 抽查前 20 个
            r_km = cell.ecef.radius_m / 1000.0
            self.assertGreater(r_km, 6350.0,
                               msg=f"网格 {cell.h3_index} 地心距离 {r_km:.1f} km 过小")
            self.assertLess(r_km, 6380.0,
                            msg=f"网格 {cell.h3_index} 地心距离 {r_km:.1f} km 过大")

    def test_cells_have_altitude_from_dem(self):
        """网格中心的高程值应由 DEM 采样填充（非全零）。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)

        alts = [c.center.alt for c in gc.cells]
        # 合成 DEM 基础高程 200 m，至少应有若干非零值
        nonzero = sum(1 for a in alts if a > 0)
        self.assertGreater(nonzero, len(alts) * 0.9,
                           msg="应有 >90% 的网格具有非零高程值")

    def test_ecef_matrix_shape(self):
        """get_ecef_matrix() 应返回形状 (N, 3) 的矩阵。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)

        mat = gc.get_ecef_matrix()
        self.assertEqual(mat.ndim, 2)
        self.assertEqual(mat.shape[0], gc.total_count)
        self.assertEqual(mat.shape[1], 3)

    def test_geo_matrix_shape_and_range(self):
        """get_geo_matrix() 应返回形状 (N, 3)，且纬度/经度在合理范围。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)

        geo = gc.get_geo_matrix()
        self.assertEqual(geo.shape, (gc.total_count, 3))
        # 列 0: lat, 列 1: lon, 列 2: alt
        lats, lons, alts = geo[:, 0], geo[:, 1], geo[:, 2]
        self.assertTrue(np.all(lats >= 40.0) and np.all(lats <= 56.0),
                        msg="纬度应在黑龙江省范围内")
        self.assertTrue(np.all(lons >= 119.0) and np.all(lons <= 137.0),
                        msg="经度应在黑龙江省范围内")

    def test_h3_index_list_unique(self):
        """get_h3_index_list() 返回的索引列表应无重复。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)
        idx_list = gc.get_h3_index_list()
        self.assertEqual(len(idx_list), len(set(idx_list)),
                         "H3 索引列表不应有重复")

    def test_cell_by_index_lookup(self):
        """cell_by_index 应能通过索引查找到对应的 GridCell。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(self.geojson, sampler)

        # 取第一个网格的索引进行查找
        first_idx = gc.cells[0].h3_index
        found = gc.cell_by_index(first_idx)
        self.assertIsNotNone(found)
        self.assertEqual(found.h3_index, first_idx)

    def test_region_name_and_resolution_stored(self):
        """区域名称和分辨率应正确存储在 GridCollection 中。"""
        with DEMSampler(self.dem_dict) as sampler:
            gc = self.engine.build_grid_collection(
                self.geojson, sampler, region_name="黑龙江测试"
            )
        self.assertEqual(gc.region_name, "黑龙江测试")
        self.assertEqual(gc.h3_resolution, 4)


# ══════════════════════════════════════════════════════════════════════════════
# 8. SGP4 轨道推演测试（需要 sgp4 库）
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(_SGP4_AVAILABLE, "sgp4 未安装，跳过轨道推演测试")
class TestSGP4Propagation(unittest.TestCase):

    def setUp(self):
        self.engine = ScenarioOrbitEngine.__new__(ScenarioOrbitEngine)
        self.engine.h3_resolution = 7
        self.tles = make_sample_tles()
        self.t0 = datetime(2000, 6, 28, 18, 50, 19, tzinfo=timezone.utc)  # TLE epoch
        self.t1 = datetime(2000, 6, 28, 20, 50, 19, tzinfo=timezone.utc)  # +2h

    def test_returns_correct_number_of_series(self):
        """应为每颗卫星返回一个 EphemerisSeries。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        self.assertEqual(len(series_list), 1)

    def test_timestep_count(self):
        """2 小时 / 10 分钟步长 = 13 个时间步（0..12）。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        self.assertEqual(len(series_list[0].states), 13)

    def test_satellite_id_matches_tle_name(self):
        """EphemerisSeries.satellite_id 应等于 TLE name.strip()。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        expected_id = self.tles[0][0].strip()
        self.assertEqual(series_list[0].satellite_id, expected_id)

    def test_positions_in_earth_orbit(self):
        """所有有效时间步的地心距离应在合理轨道高度范围内。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        for state in series_list[0].states:
            r_km = state.ecef.radius_m / 1000.0
            self.assertGreater(r_km, 6500.0,
                               msg=f"卫星位置地心距离 {r_km:.1f} km 不合理（过小）")
            self.assertLess(r_km, 45000.0,
                            msg=f"卫星位置地心距离 {r_km:.1f} km 不合理（过大）")

    def test_altitude_property(self):
        """SatelliteState.altitude_km 应返回合理的轨道高度。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        for state in series_list[0].states:
            # TEST-SAT-LEO-1 是高椭圆轨道，近地点约 200 km，远地点约 5900 km
            alt = state.altitude_km
            self.assertGreater(alt, 100.0, msg="高度应 > 100 km（大气层上方）")
            self.assertLess(alt, 40000.0, msg="高度应 < GEO 轨道高度")

    def test_position_matrix_shape(self):
        """get_position_matrix() 应返回形状 (T, 3) 的矩阵。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        mat = series_list[0].get_position_matrix()
        self.assertEqual(mat.ndim, 2)
        self.assertEqual(mat.shape[1], 3)
        self.assertGreater(mat.shape[0], 0)

    def test_multi_satellite_propagation(self):
        """多颗卫星同时推演时，每颗应有独立的 EphemerisSeries。"""
        series_list = self.engine.propagate_satellites(
            self.tles, self.t0, self.t1, 600
        )
        self.assertEqual(len(series_list), len(self.tles))
        # 每颗卫星的轨迹应不同
        if len(series_list) >= 2 and len(series_list[0].states) > 0:
            p0 = series_list[0].get_position_matrix()
            p1 = series_list[1].get_position_matrix()
            # 两颗卫星在相同时刻位置不同
            diff = np.abs(p0 - p1).sum()
            self.assertGreater(diff, 0, msg="两颗卫星轨道位置应不同")

    def test_timestamps_monotonically_increasing(self):
        """时间步应严格单调递增。"""
        series_list = self.engine.propagate_satellites(
            self.tles[:1], self.t0, self.t1, 600
        )
        timestamps = series_list[0].get_timestamps()
        for i in range(1, len(timestamps)):
            self.assertGreater(timestamps[i], timestamps[i - 1],
                               msg="时间步应严格单调递增")


# ══════════════════════════════════════════════════════════════════════════════
# 9. 端到端集成测试（h3 + sgp4 均需安装）
# ══════════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(
    _H3_AVAILABLE and _SGP4_AVAILABLE,
    "h3 或 sgp4 未安装，跳过端到端集成测试"
)
class TestModule1EndToEnd(unittest.TestCase):
    """完整运行 ScenarioOrbitEngine.run()，验证输出结构。"""

    def test_run_returns_valid_outputs(self):
        engine = ScenarioOrbitEngine(h3_resolution=3)
        geojson = make_heilongjiang_geojson()
        dem_dict = make_synthetic_dem()
        tles = make_sample_tles()[:1]  # 仅使用第一颗以加快速度

        t0 = datetime(2000, 6, 28, 18, 50, 19, tzinfo=timezone.utc)
        t1 = datetime(2000, 6, 28, 19, 50, 19, tzinfo=timezone.utc)

        gc, eph_list = engine.run(
            region_geojson=geojson,
            dem_source=dem_dict,
            satellite_tle_list=tles,
            start_time=t0,
            end_time=t1,
            timestep_seconds=600,
            region_name="黑龙江省",
        )

        # GridCollection 基本检验
        self.assertIsInstance(gc, GridCollection)
        self.assertEqual(gc.region_name, "黑龙江省")
        self.assertGreater(gc.total_count, 0)

        # EphemerisSeries 基本检验
        self.assertEqual(len(eph_list), 1)
        self.assertGreater(len(eph_list[0].states), 0)

        # ECEF 矩阵维度检验
        ecef_mat = gc.get_ecef_matrix()
        self.assertEqual(ecef_mat.shape[1], 3)

        pos_mat = eph_list[0].get_position_matrix()
        self.assertEqual(pos_mat.shape[1], 3)


# ══════════════════════════════════════════════════════════════════════════════
# 运行入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 配置日志输出
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    unittest.main(verbosity=2)
