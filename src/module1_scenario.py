"""
模块一：区域 H3 网格化与轨道推演引擎
=====================================
ScenarioOrbitModule  —  Scenario & Orbit Module

职责：
  1. 解析区域 GeoJSON → H3 六边形网格索引集合
  2. 对每个网格中心点采样 DEM 高程（真实地表海拔）
  3. 将 (Lat, Lon, Alt) 转换为 ECEF 三维坐标
  4. 利用 SGP4 算法，沿仿真时间序列计算各卫星 ECEF 位置

输出：
  GridCollection       — 全省网格（含 DEM 海拔 & ECEF 坐标）
  List[EphemerisSeries] — 各卫星星历时间序列

依赖：
  必选：numpy, sgp4
  可选：h3 (h3-py, v3 或 v4 均兼容), rasterio (文件型 DEM)
  不需要 geopandas / shapely（GeoJSON 直接解析）
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── 可选依赖检测 ──────────────────────────────────────────────────────────────

try:
    import h3 as _h3_lib          # noqa: F401 – 仅用于类型检测
    _H3_AVAILABLE = True
    # 检测 API 版本
    _H3_V4 = hasattr(_h3_lib, "cell_to_latlng")
except ImportError:
    _H3_AVAILABLE = False
    _H3_V4 = False

try:
    import rasterio
    _RASTERIO_AVAILABLE = True
except ImportError:
    _RASTERIO_AVAILABLE = False

try:
    from sgp4.api import Satrec, jday as _sgp4_jday   # sgp4 >= 2.x
    _SGP4_AVAILABLE = True
except ImportError:
    _SGP4_AVAILABLE = False

from .models import (
    ECEFCoord,
    EphemerisSeries,
    GeoCoord,
    GridCell,
    GridCollection,
    SatelliteState,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# WGS-84 椭球常数
# ══════════════════════════════════════════════════════════════════════════════

_WGS84_A  = 6_378_137.0          # 长半轴（米）
_WGS84_E2 = 0.006_694_379_990_14  # 第一偏心率的平方
_OMEGA_E  = 7.292_115e-5          # 地球自转角速率（rad/s）
_J2000_JD = 2_451_545.0           # J2000.0 儒略日


# ══════════════════════════════════════════════════════════════════════════════
# 坐标转换工具函数（纯 numpy，无额外依赖）
# ══════════════════════════════════════════════════════════════════════════════

def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> ECEFCoord:
    """
    WGS-84 大地坐标 → ECEF 笛卡尔坐标。

    Args:
        lat_deg: 大地纬度（度，-90~90）
        lon_deg: 大地经度（度，-180~180）
        alt_m:   大地高（米，相对椭球面）

    Returns:
        ECEFCoord，单位：米
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)

    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    # 卯酉圈曲率半径
    N = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)

    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - _WGS84_E2) + alt_m) * sin_lat

    return ECEFCoord(x=x, y=y, z=z)


def geodetic_to_ecef_batch(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    alts_m: np.ndarray,
) -> np.ndarray:
    """
    批量 WGS-84 大地坐标 → ECEF（向量化，比逐点快约 30×）。

    Returns:
        shape (N, 3) ndarray，列顺序 [X, Y, Z]，单位：米
    """
    lat = np.radians(lats_deg)
    lon = np.radians(lons_deg)

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)

    x = (N + alts_m) * cos_lat * cos_lon
    y = (N + alts_m) * cos_lat * sin_lon
    z = (N * (1.0 - _WGS84_E2) + alts_m) * sin_lat

    return np.column_stack([x, y, z])


def compute_gast_rad(t: datetime) -> float:
    """
    计算格林尼治恒星时（GAST）近似值（弧度）。

    使用 IAU 1982 GMST 模型；忽略 < 1 弧秒的章动修正（GAST ≈ GMST）。
    对 LEO 卫星轨道计算误差 < 1 km，满足工程精度要求。

    如需更高精度，建议改用 astropy 或 poliastro 的完整 IAU2006 模型。
    """
    # 去除时区信息，统一按 UTC 处理
    t_utc = t.replace(tzinfo=None) if t.tzinfo else t
    y, mo, d = t_utc.year, t_utc.month, t_utc.day
    frac_day = (t_utc.hour + t_utc.minute / 60.0
                + (t_utc.second + t_utc.microsecond * 1e-6) / 3600.0) / 24.0

    # 简化儒略日计算
    if mo <= 2:
        y -= 1
        mo += 12
    A = y // 100
    B = 2 - A + A // 4
    jd = (int(365.25 * (y + 4716))
          + int(30.6001 * (mo + 1))
          + d + frac_day + B - 1524.5)

    T = (jd - _J2000_JD) / 36525.0  # J2000.0 起的儒略世纪数

    # GMST (秒)
    gmst_sec = (67310.54841
                + (876600.0 * 3600.0 + 8640184.812866) * T
                + 0.093104 * T ** 2
                - 6.2e-6 * T ** 3)

    gmst_rad = math.radians(gmst_sec % 86400.0 * 360.0 / 86400.0)
    return gmst_rad % (2.0 * math.pi)


def ecef_to_geodetic_batch(ecef_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    批量 ECEF（米）→ WGS-84 大地坐标（Bowring 迭代法，4次迭代精度 < 0.1 mm）。

    Args:
        ecef_m: shape (N, 3)，列顺序 [X, Y, Z]，单位：米

    Returns:
        (lats_deg, lons_deg, alts_m)  均为 shape (N,) ndarray
    """
    x, y, z = ecef_m[:, 0], ecef_m[:, 1], ecef_m[:, 2]
    p = np.sqrt(x ** 2 + y ** 2)          # 到 Z 轴的距离
    lon = np.arctan2(y, x)                 # 经度（弧度）

    # Bowring 迭代：初始近似
    lat = np.arctan2(z, p * (1.0 - _WGS84_E2))

    for _ in range(5):
        sin_lat = np.sin(lat)
        N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)
        lat_new = np.arctan2(z + _WGS84_E2 * N * sin_lat, p)
        if np.max(np.abs(lat_new - lat)) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)

    # 大地高
    # 赤道附近用 p/cos(lat) - N，极附近用 z/sin(lat) - N(1-e²)
    near_pole = np.abs(cos_lat) < 1e-10
    alt = np.where(
        near_pole,
        np.abs(z) / np.abs(np.where(near_pole, np.ones_like(sin_lat), sin_lat))
            - N * (1.0 - _WGS84_E2),
        p / np.where(near_pole, np.ones_like(cos_lat), cos_lat) - N,
    )

    return np.degrees(lat), np.degrees(lon), alt


def teme_to_ecef(
    pos_teme_km: Tuple[float, float, float],
    vel_teme_km_s: Tuple[float, float, float],
    t: datetime,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    TEME（真赤道平春分点）→ ECEF 坐标旋转。

    SGP4 输出位置在 TEME 参考系（km）；本函数将其旋转至 ECEF 并转换为米。

    参考：Vallado, D. A. "Fundamentals of Astrodynamics and Applications",
          Chapter 3.7.

    Returns:
        (pos_ecef_km, vel_ecef_km_s)  ——  均保持原单位（km, km/s）
    """
    gast = compute_gast_rad(t)
    cos_g, sin_g = math.cos(gast), math.sin(gast)

    # Rz(GAST): ECEF = Rz * TEME
    Rz = np.array([
        [ cos_g, sin_g, 0.0],
        [-sin_g, cos_g, 0.0],
        [   0.0,   0.0, 1.0],
    ])

    p = np.array(pos_teme_km, dtype=np.float64)
    v = np.array(vel_teme_km_s, dtype=np.float64)

    pos_ecef = Rz @ p

    # 速度修正：v_ecef = Rz * v_teme - ω × p_ecef
    omega_vec = np.array([0.0, 0.0, _OMEGA_E])  # rad/s（km 尺度下量纲匹配）
    # _OMEGA_E 单位 rad/s，pos_ecef 单位 km → 叉积单位 km/s，正确
    vel_ecef = Rz @ v - np.cross(omega_vec, pos_ecef)

    return pos_ecef, vel_ecef


# ══════════════════════════════════════════════════════════════════════════════
# DEM 采样器（支持文件型 & 内存型，用于测试）
# ══════════════════════════════════════════════════════════════════════════════

class DEMSampler:
    """
    DEM 高程采样器。

    支持两种数据源：
      1. 文件路径（str）：使用 rasterio 读取 GeoTIFF 等格式
      2. 内存字典（dict）：用于单元测试，格式如下：
            {
              'data':      np.ndarray 形状 (rows, cols)，高程值（米）
              'transform': 仿射变换对象，需有 .a .e .c .f 属性
                           （与 rasterio.transform.Affine 接口兼容）
              'bounds':    (lon_min, lat_min, lon_max, lat_max)
              'nodata':    float，无效值（缺省 -9999）
            }
    """

    def __init__(self, dem_source) -> None:
        self._ds = None           # rasterio 数据集
        self._array: Optional[np.ndarray] = None
        self._transform = None
        self._bounds = None
        self._nodata: float = -9999.0

        if isinstance(dem_source, str):
            if not _RASTERIO_AVAILABLE:
                raise ImportError(
                    "rasterio 未安装，无法读取文件型 DEM。"
                    "请运行：pip install rasterio"
                )
            self._ds = rasterio.open(dem_source)
            self._transform = self._ds.transform
            self._bounds = self._ds.bounds
            self._nodata = self._ds.nodata if self._ds.nodata is not None else -9999.0
            logger.info(
                f"DEMSampler: 已打开文件 {dem_source}，"
                f"分辨率 {self._ds.width}×{self._ds.height}"
            )

        elif isinstance(dem_source, dict):
            self._array = np.asarray(dem_source["data"], dtype=np.float64)
            self._transform = dem_source["transform"]
            self._bounds = dem_source["bounds"]          # (lon_min,lat_min,lon_max,lat_max)
            self._nodata = float(dem_source.get("nodata", -9999.0))
            logger.info(
                f"DEMSampler: 内存 DEM，形状 {self._array.shape}"
            )
        else:
            raise TypeError(
                f"不支持的 dem_source 类型：{type(dem_source)}，"
                "请传入文件路径（str）或内存字典（dict）。"
            )

    # ── 公共接口 ──────────────────────────────────────────────────────────────

    def sample_batch(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """
        批量采样经纬度点的高程值。

        Args:
            lats: shape (N,) 纬度数组（度）
            lons: shape (N,) 经度数组（度）

        Returns:
            shape (N,) 高程数组（米）；无效/越界点返回 0.0
        """
        n = len(lats)
        elevations = np.zeros(n, dtype=np.float64)

        if self._ds is not None:
            # rasterio 批量采样
            coords = list(zip(lons.tolist(), lats.tolist()))
            for i, val in enumerate(self._ds.sample(coords)):
                v = float(val[0])
                elevations[i] = 0.0 if (math.isnan(v) or v == self._nodata) else v

        else:
            # 内存数组：双线性插值
            t = self._transform
            rows, cols = self._array.shape

            # 将地理坐标映射到数组行列（支持仿射变换）
            # pixel_width  = t.a,  left = t.c
            # pixel_height = t.e (负数, north-up),  top = t.f
            col_f = (lons - t.c) / t.a      #利用仿射变换矩阵，把经度转换成矩阵的“列索引”。
            row_f = (t.f - lats) / (-t.e)   #把纬度转换成矩阵的“行索引”

            for i in range(n):
                cf, rf = col_f[i], row_f[i]
                # 边界检查
                if cf < 0 or rf < 0 or cf >= cols - 1 or rf >= rows - 1:
                    elevations[i] = 0.0
                    continue

                r0, c0 = int(rf), int(cf)
                dr, dc = rf - r0, cf - c0

                # 双线性插值,找了周围的 4 个整数像素点（v00, v01, v10, v11），按距离权重算出了一个混合高度
                v00 = self._array[r0,     c0]
                v01 = self._array[r0,     c0 + 1]
                v10 = self._array[r0 + 1, c0]
                v11 = self._array[r0 + 1, c0 + 1]
                val = (v00 * (1 - dr) * (1 - dc)
                       + v01 * (1 - dr) * dc
                       + v10 * dr * (1 - dc)
                       + v11 * dr * dc)
                elevations[i] = 0.0 if val == self._nodata else float(val)

        return elevations

    @property
    def array(self) -> Optional[np.ndarray]:
        """
        返回高程矩阵（供模块二 Bresenham 射线追踪使用）。
        文件型 DEM 会触发全波段读取，内存消耗较大，建议仅在小区域使用。
        """
        if self._array is not None:
            return self._array
        if self._ds is not None:
            return self._ds.read(1).astype(np.float64)
        return None

    @property
    def transform(self):
        """返回仿射变换对象（rasterio.Affine 或 MockAffine）。"""
        return self._transform

    @property
    def bounds(self):
        """返回空间范围 (lon_min, lat_min, lon_max, lat_max)。"""
        return self._bounds

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()
            self._ds = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ══════════════════════════════════════════════════════════════════════════════
# TLE 工具
# ══════════════════════════════════════════════════════════════════════════════

def compute_tle_checksum(line: str) -> int:
    """计算 TLE 行校验和（末位数字，对外部 TLE 字符串进行验证）。"""
    total = 0
    for ch in line[:68]:   # 前 68 字符（不含最后的校验位）
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def fix_tle_checksum(line: str) -> str:
    """用正确校验和替换 TLE 行末位字符（测试辅助函数）。"""
    return line[:68] + str(compute_tle_checksum(line))


# ══════════════════════════════════════════════════════════════════════════════
# 模块一主引擎
# ══════════════════════════════════════════════════════════════════════════════

class ScenarioOrbitEngine:
    """
    模块一：区域 H3 网格化与轨道推演引擎。

    Usage::

        engine = ScenarioOrbitEngine(h3_resolution=7)
        grid_collection, ephemeris_list = engine.run(
            region_geojson   = geojson_dict,
            dem_source       = "/path/to/dem.tif",    # 或内存字典
            satellite_tle_list = [("SAT-1", line1, line2), ...],
            start_time       = datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time         = datetime(2024, 1, 2, tzinfo=timezone.utc),
            timestep_seconds = 600,
        )
    """

    def __init__(self, h3_resolution: int = 7) -> None:
        if not _H3_AVAILABLE:
            raise ImportError(
                "h3 库未安装。请运行：pip install h3\n"
                "（同时支持 h3-py v3 和 v4 API）"
            )
        self.h3_resolution = h3_resolution
        logger.info(f"ScenarioOrbitEngine 初始化完成，H3 分辨率 = {h3_resolution}")

    # ── Step 1: H3 网格生成 ──────────────────────────────────────────────────

    def generate_h3_grid(self, region_geojson: Dict) -> List[str]:
        """
        将区域 GeoJSON（Polygon / MultiPolygon / Feature / FeatureCollection）
        转换为 H3 网格索引列表。

        同时兼容 h3-py v3（polyfill_geojson）和 v4（h3shape_to_cells）API。
        """
        import h3

        geom_type = region_geojson.get("type", "")
        cells: set = set()

        if geom_type == "FeatureCollection":
            for feat in region_geojson.get("features", []):
                cells.update(self._fill_geometry(feat["geometry"]))
        elif geom_type == "Feature":
            cells.update(self._fill_geometry(region_geojson["geometry"]))
        else:
            # 裸 Geometry 对象
            cells.update(self._fill_geometry(region_geojson))

        result = list(cells)
        logger.info(
            f"H3 网格生成完成：分辨率 {self.h3_resolution}，"
            f"共 {len(result):,} 个网格"
        )
        return result

    def _fill_geometry(self, geometry: Dict) -> set:
        """内部辅助：填充单个 Geometry 对象。"""
        import h3

        geom_type = geometry["type"]
        cells: set = set()

        # ── 尝试 h3 v4 API ──────────────────────────────────────────────────
        if _H3_V4:
            try:
                # h3 4.x 提供 geo_to_cells，可直接接受 GeoJSON geometry dict
                if hasattr(h3, "geo_to_cells"):
                    cells.update(h3.geo_to_cells(geometry, self.h3_resolution))
                    return cells

                # 备用：LatLngPoly (h3 4.x 旧称 H3Polygon 已改名)
                LatLngPoly = getattr(h3, "LatLngPoly", None) or getattr(h3, "H3Polygon", None)
                if LatLngPoly is None:
                    raise AttributeError("找不到 LatLngPoly/H3Polygon")

                if geom_type == "Polygon":
                    outer = [(lat, lon) for lon, lat in geometry["coordinates"][0]]
                    holes = [
                        [(lat, lon) for lon, lat in ring]
                        for ring in geometry["coordinates"][1:]
                    ]
                    poly = LatLngPoly(outer, *holes)
                    cells.update(h3.h3shape_to_cells(poly, self.h3_resolution))

                elif geom_type == "MultiPolygon":
                    for polygon_coords in geometry["coordinates"]:
                        outer = [(lat, lon) for lon, lat in polygon_coords[0]]
                        holes = [
                            [(lat, lon) for lon, lat in ring]
                            for ring in polygon_coords[1:]
                        ]
                        poly = LatLngPoly(outer, *holes)
                        cells.update(h3.h3shape_to_cells(poly, self.h3_resolution))
                return cells
            except Exception as e:
                logger.warning(f"h3 v4 API 调用失败，回退至 v3：{e}")

        # ── 回退至 h3 v3 API ────────────────────────────────────────────────
        cells.update(h3.polyfill_geojson(geometry, self.h3_resolution))
        return cells

    @staticmethod
    def _h3_cell_to_latlng(h3_index: str) -> Tuple[float, float]:
        """版本兼容：获取 H3 单元中心经纬度。"""
        import h3
        if _H3_V4:
            return h3.cell_to_latlng(h3_index)    # returns (lat, lon)
        else:
            return h3.h3_to_geo(h3_index)          # returns (lat, lon)

    # ── Step 2: DEM 高程采样 ─────────────────────────────────────────────────

    def sample_elevations(
        self,
        h3_indices: List[str],
        dem_sampler: DEMSampler,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        批量获取所有网格中心点的 (lat, lon) 并采样 DEM 高程。

        Returns:
            (lats_deg, lons_deg, elevations_m)  均为 shape (N,) ndarray
        """
        n = len(h3_indices)
        lats = np.zeros(n, dtype=np.float64)
        lons = np.zeros(n, dtype=np.float64)

        for i, idx in enumerate(h3_indices):
            lat, lon = self._h3_cell_to_latlng(idx)
            lats[i] = lat
            lons[i] = lon

        elevations = dem_sampler.sample_batch(lats, lons)
        logger.debug(
            f"DEM 采样完成：高程范围 [{elevations.min():.1f}, "
            f"{elevations.max():.1f}] m"
        )
        return lats, lons, elevations

    # ── Step 3: 构建 GridCollection ──────────────────────────────────────────

    def build_grid_collection(
        self,
        region_geojson: Dict,
        dem_sampler: DEMSampler,
        region_name: str = "Heilongjiang",
    ) -> GridCollection:
        """
        地面数据汇总
        完整流水线：GeoJSON → H3 索引 → DEM 高程 → ECEF 坐标 → GridCollection。
        """
        logger.info("=== 开始构建 GridCollection ===")

        # 生成 H3 网格
        h3_indices = self.generate_h3_grid(region_geojson)

        # 采样高程
        logger.info("正在采样 DEM 高程...")
        lats, lons, elevations = self.sample_elevations(h3_indices, dem_sampler)

        # 批量 ECEF 转换（向量化）
        logger.info("正在批量转换 ECEF 坐标...")
        ecef_matrix = geodetic_to_ecef_batch(lats, lons, elevations)

        # 组装 GridCell 列表
        cells = [
            GridCell(
                h3_index=h3_indices[i],
                center=GeoCoord(lat=lats[i], lon=lons[i], alt=elevations[i]),
                ecef=ECEFCoord(
                    x=ecef_matrix[i, 0],
                    y=ecef_matrix[i, 1],
                    z=ecef_matrix[i, 2],
                ),
            )
            for i in range(len(h3_indices))
        ]

        gc = GridCollection(
            cells=cells,
            h3_resolution=self.h3_resolution,
            region_name=region_name,
        )
        logger.info(f"GridCollection 构建完成：共 {gc.total_count:,} 个网格单元")
        return gc

    # ── Step 4: SGP4 轨道推演 ────────────────────────────────────────────────

    def propagate_satellites(
        self,
        tle_list: List[Tuple[str, str, str]],
        start_time: datetime,
        end_time: datetime,
        timestep_seconds: float = 600.0,
    ) -> List[EphemerisSeries]:
        """
        推演卫星在未来一段时间内的每一时刻的轨迹。传入tle列表，使用SGP4推演器
        对一组 TLE 卫星，在 [start_time, end_time] 时间窗内以 timestep_seconds
        为步长计算 ECEF 位置与速度序列。

        Args:
            tle_list:          [(name, line1, line2), ...] 列表
            start_time:        起始 UTC 时刻（推荐带 tzinfo）
            end_time:          结束 UTC 时刻
            timestep_seconds:  计算步长（秒），默认 600（10 分钟）

        Returns:
            List[EphemerisSeries]，每颗卫星一个元素
        """
        if not _SGP4_AVAILABLE:
            raise ImportError(
                "sgp4 库未安装。请运行：pip install sgp4"
            )

        total_sec = (end_time - start_time).total_seconds()
        n_steps = int(total_sec / timestep_seconds) + 1
        timestamps = [
            start_time + timedelta(seconds=i * timestep_seconds)
            for i in range(n_steps)
        ]

        logger.info(
            f"=== 开始轨道推演：{len(tle_list)} 颗卫星，"
            f"{n_steps} 个时间步，步长 {timestep_seconds}s ==="
        )

        result: List[EphemerisSeries] = []

        for name, line1, line2 in tle_list:
            sat = Satrec.twoline2rv(line1, line2)
            states: List[SatelliteState] = []
            error_count = 0

            for ts in timestamps:
                # 转换为儒略日（整数部分 + 小数部分分开以保持精度）
                jd, fr = _sgp4_jday(
                    ts.year, ts.month, ts.day,
                    ts.hour, ts.minute,
                    ts.second + ts.microsecond * 1e-6,
                )

                err_code, pos_km, vel_km_s = sat.sgp4(jd, fr)

                if err_code != 0:
                    error_count += 1
                    logger.debug(
                        f"SGP4 错误（代码 {err_code}）：卫星 {name}，时刻 {ts}"
                    )
                    continue

                # TEME → ECEF 旋转，并从 km 转换为 m
                pos_ecef_km, vel_ecef_km_s = teme_to_ecef(pos_km, vel_km_s, ts)

                states.append(SatelliteState(
                    timestamp=ts,
                    ecef=ECEFCoord(
                        x=pos_ecef_km[0] * 1000.0,
                        y=pos_ecef_km[1] * 1000.0,
                        z=pos_ecef_km[2] * 1000.0,
                    ),
                    ecef_vel=ECEFCoord(
                        x=vel_ecef_km_s[0] * 1000.0,
                        y=vel_ecef_km_s[1] * 1000.0,
                        z=vel_ecef_km_s[2] * 1000.0,
                    ),
                ))

            if error_count > 0:
                logger.warning(
                    f"卫星 {name.strip()}：{error_count}/{n_steps} 个时间步 SGP4 计算失败"
                )

            result.append(EphemerisSeries(
                satellite_id=name.strip(),
                tle_name=name,
                tle_line1=line1,
                tle_line2=line2,
                states=states,
            ))
            logger.info(
                f"  [{name.strip()}] 完成：{len(states)}/{n_steps} 个有效状态"
            )

        return result

    # ── 模块入口 ─────────────────────────────────────────────────────────────

    def run(
        self,
        region_geojson: Dict,
        dem_source,
        satellite_tle_list: List[Tuple[str, str, str]],
        start_time: datetime,
        end_time: datetime,
        timestep_seconds: float = 600.0,
        region_name: str = "Heilongjiang",
    ) -> Tuple[GridCollection, List[EphemerisSeries]]:
        """
        模块一完整流水线入口。

        Args:
            region_geojson:      区域边界 GeoJSON 字典
            dem_source:          DEM 文件路径（str）或内存字典（dict）
            satellite_tle_list:  [(name, line1, line2), ...]
            start_time:          仿真起始 UTC 时刻
            end_time:            仿真结束 UTC 时刻
            timestep_seconds:    计算步长（秒）
            region_name:         区域标签

        Returns:
            (GridCollection, List[EphemerisSeries])
        """
        with DEMSampler(dem_source) as dem_sampler:
            grid_collection = self.build_grid_collection(
                region_geojson, dem_sampler, region_name
            )

        ephemeris_list = self.propagate_satellites(
            satellite_tle_list, start_time, end_time, timestep_seconds
        )

        logger.info("=== 模块一运行完成 ===")
        return grid_collection, ephemeris_list
