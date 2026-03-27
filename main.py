#!/usr/bin/env python3
"""
main.py — 星地网络覆盖分析系统主入口脚本
==========================================

串联调用四个分析模块：
  Module 1  →  H3 网格化 + SGP4 轨道推演
  Module 2  →  三级可视窗过滤
  Module 3  →  链路预算校验
  Module 4  →  时空融合评估与报表

使用示例：
  python main.py --geojson data/heilongjiang.json \\
                 --tle     data/iridium.txt        \\
                 --start   2025-01-01T00:00:00     \\
                 --end     2025-01-01T06:00:00     \\
                 --resolution 5

  # 使用真实 DEM：
  python main.py --geojson data/heilongjiang.json \\
                 --dem     data/dem_heilongjiang.tif \\
                 --tle     data/iridium.txt          \\
                 --output  results/report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

# 确保 src/ 包可被导入
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from src.module1_scenario import ScenarioOrbitEngine
from src.module2_visibility import TrueVisibilityEngine
from src.module3_link_budget import LinkBudgetEngine
from src.module4_assessment import AssessmentEngine
from src.models import LinkBudgetParams, EnvironmentParams
from src.weather_data import OpenWeatherMapProvider, StaticWeatherProvider

# ══════════════════════════════════════════════════════════════════════════════
# 命令行参数解析
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="星地网络覆盖分析系统 — 主入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── 数据输入 ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--geojson", required=True,
        help="黑龙江省边界 GeoJSON 文件路径",
    )
    parser.add_argument(
        "--tle", required=True,
        help="TLE 卫星轨道数据文件路径（标准 3 行格式）",
    )
    parser.add_argument(
        "--dem", default=None,
        help="DEM GeoTIFF 文件路径（不提供时使用合成 DEM）",
    )

    # ── 仿真参数 ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--start", default="2025-01-01T00:00:00",
        help="仿真起始时刻（UTC，ISO 8601 格式）",
    )
    parser.add_argument(
        "--end", default="2025-01-01T06:00:00",
        help="仿真结束时刻（UTC，ISO 8601 格式）",
    )
    parser.add_argument(
        "--timestep", type=float, default=600.0,
        help="时间步长（秒）",
    )
    parser.add_argument(
        "--resolution", type=int, default=6,
        help="H3 分辨率等级（5=省级, 6=市级推荐, 7=县级精细, 8=超精细）",
    )

    # ── 链路预算参数 ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--min-elevation", type=float, default=15.0,
        help="最小仰角阈值（度）",
    )
    parser.add_argument(
        "--snr-threshold", type=float, default=10.0,
        help="SNR 门限（dB）",
    )
    parser.add_argument(
        "--p-tx", type=float, default=40.0,
        help="发射功率（dBm）",
    )
    parser.add_argument(
        "--g-tx", type=float, default=35.0,
        help="最大发射天线增益（dBi）",
    )
    parser.add_argument(
        "--g-rx", type=float, default=-2.0,
        help="接收天线增益（dBi）",
    )
    parser.add_argument(
        "--frequency", type=float, default=12.0,
        help="载波频率（GHz），默认 Ku 频段",
    )
    parser.add_argument(
        "--bandwidth", type=float, default=20e6,
        help="信道带宽（Hz）",
    )
    parser.add_argument(
        "--rain-rate", type=float, default=50.0,
        help="降雨率（mm/h）",
    )
    parser.add_argument(
        "--weather-api-key", default=None,
        help="OpenWeatherMap API key（使用真实气象数据）",
    )

    # ── 覆盖评估参数 ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--ground-coverage-ratio", type=float, default=0.3,
        help="地面网络覆盖比例（0-1），随机分配给该比例的网格",
    )
    parser.add_argument(
        "--ground-coverage-seed", type=int, default=42,
        help="地面覆盖随机种子（保证结果可复现）",
    )

    # ── 其他控制 ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--max-sats", type=int, default=None,
        help="最多使用的卫星数量（None = 全部）",
    )
    parser.add_argument(
        "--no-terrain", action="store_true",
        help="禁用地形遮挡校验（Level 3），可显著加快计算",
    )
    parser.add_argument(
        "--output", default=None,
        help="报告输出 JSON 文件路径（不指定则仅打印摘要）",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别",
    )
    parser.add_argument(
        "--region-name", default="黑龙江省",
        help="区域名称标签",
    )

    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# 数据加载工具函数
# ══════════════════════════════════════════════════════════════════════════════

def load_geojson(path: str) -> dict:
    """读取并返回 GeoJSON 字典。"""
    with open(path, "r", encoding="utf-8") as f:
        geojson = json.load(f)
    geo_type = geojson.get("type", "unknown")
    logging.info(f"已加载 GeoJSON：{path}（type={geo_type}）")
    return geojson


def load_tle(path: str, max_sats: int | None = None) -> list[tuple[str, str, str]]:
    """
    解析标准 TLE 文件，返回 [(name, line1, line2), ...] 列表。

    支持格式：
      - 3-line TLE（名称行 + 第 1、2 行）
      - 若名称行缺失则以 NONAME_n 补填
    """
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [ln.rstrip() for ln in f.readlines()]

    # 过滤空行
    lines = [ln for ln in raw_lines if ln.strip()]
    satellites: list[tuple[str, str, str]] = []

    i = 0
    while i < len(lines):
        # 判断当前行是否为 TLE 数据行（以 "1 " 或 "2 " 开头）
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            # 无名称行格式
            name = f"NONAME_{len(satellites) + 1}"
            line1 = lines[i]
            line2 = lines[i + 1]
            satellites.append((name, line1, line2))
            i += 2
        elif (
            not lines[i].startswith("1 ")
            and not lines[i].startswith("2 ")
            and i + 2 < len(lines)
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            # 标准 3-line 格式
            name = lines[i].strip()
            line1 = lines[i + 1]
            line2 = lines[i + 2]
            satellites.append((name, line1, line2))
            i += 3
        else:
            i += 1

    if max_sats is not None:
        satellites = satellites[:max_sats]

    logging.info(f"已加载 TLE：{path}，共 {len(satellites)} 颗卫星")
    return satellites


def build_synthetic_dem(bounds: tuple[float, float, float, float]) -> dict:
    """
    为给定经纬度范围构建合成 DEM 字典，模拟黑龙江典型地形。

    Args:
        bounds: (lon_min, lat_min, lon_max, lat_max)

    Returns:
        DEMSampler 兼容的内存字典
    """
    lon_min, lat_min, lon_max, lat_max = bounds
    # 5 弧分分辨率（~9km，兼顾精度与计算速度）
    res_deg = 5.0 / 60.0
    ncols = max(2, int((lon_max - lon_min) / res_deg) + 1)
    nrows = max(2, int((lat_max - lat_min) / res_deg) + 1)

    lons = np.linspace(lon_min, lon_max, ncols)
    lats = np.linspace(lat_max, lat_min, nrows)   # 从北到南（north-up）
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # ── 黑龙江地形模型（简化高斯叠加） ──────────────────────────────────────
    # 小兴安岭（东北偏中）：主峰约 1429m
    mountain_ne = 900 * np.exp(
        -(((lat_grid - 49.0) / 2.0) ** 2 + ((lon_grid - 128.5) / 2.5) ** 2)
    )
    # 大兴安岭（西北）：约 1528m
    mountain_nw = 1100 * np.exp(
        -(((lat_grid - 51.5) / 3.0) ** 2 + ((lon_grid - 123.5) / 3.0) ** 2)
    )
    # 张广才岭（东南）：约 1690m
    mountain_se = 800 * np.exp(
        -(((lat_grid - 45.0) / 1.5) ** 2 + ((lon_grid - 128.0) / 2.0) ** 2)
    )
    # 松嫩平原（西部低地）：100-200m
    plain_west = 150 * np.exp(
        -(((lat_grid - 47.0) / 4.0) ** 2 + ((lon_grid - 124.5) / 2.5) ** 2)
    )
    # 三江平原（东部低地）：50-100m
    plain_east = 80 * np.exp(
        -(((lat_grid - 47.5) / 2.0) ** 2 + ((lon_grid - 133.0) / 2.0) ** 2)
    )
    # 基础高程（100m）+ 随机噪声（±30m）
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 20, (nrows, ncols))
    elevation = np.clip(
        100.0 + mountain_ne + mountain_nw + mountain_se
        - plain_west * 0.5 - plain_east * 0.5 + noise,
        0.0, 2000.0,
    )

    # 仿射变换（north-up GeoTIFF 格式）
    class _Affine:
        def __init__(self, pixel_w, pixel_h, left, top):
            self.a = pixel_w    # pixel width
            self.e = -pixel_h   # pixel height（负值，north-up）
            self.c = left       # left edge longitude
            self.f = top        # top edge latitude

    transform = _Affine(
        pixel_w=(lon_max - lon_min) / max(1, ncols - 1),
        pixel_h=(lat_max - lat_min) / max(1, nrows - 1),
        left=lon_min,
        top=lat_max,
    )

    logging.info(
        f"合成 DEM：{nrows}行×{ncols}列，"
        f"高程范围 [{elevation.min():.0f}, {elevation.max():.0f}] m"
    )
    return {
        "data": elevation,
        "transform": transform,
        "bounds": bounds,
        "nodata": -9999.0,
    }


def build_ground_coverage(
    grid_collection,
    ratio: float,
    seed: int,
) -> dict[str, bool]:
    """
    基于黑龙江省真实地理特征的地面覆盖仿真：
    - 主要城市（哈尔滨、齐齐哈尔、牡丹江等）高覆盖
    - 交通干线（哈大、哈齐、哈牡铁路）沿线中等覆盖
    - 平原地区（松嫩平原、三江平原）基础覆盖
    - 山区和林区（大小兴安岭）低覆盖
    """
    rng = random.Random(seed)
    ground: dict[str, bool] = {}

    # 黑龙江省主要城市坐标（lat, lon）及影响半径（km）
    cities = [
        (45.75, 126.65, 80, 1.0),   # 哈尔滨（省会，最高权重）
        (47.35, 123.95, 50, 0.85),  # 齐齐哈尔
        (44.58, 129.63, 45, 0.80),  # 牡丹江
        (46.58, 124.82, 40, 0.75),  # 大庆
        (47.73, 128.90, 35, 0.70),  # 佳木斯
        (45.13, 127.53, 30, 0.65),  # 鸡西
        (46.64, 130.28, 30, 0.65),  # 鹤岗
        (45.77, 131.02, 30, 0.65),  # 双鸭山
        (48.38, 129.50, 25, 0.60),  # 伊春
    ]

    # 交通干线（起点-终点，影响宽度 km）
    corridors = [
        ((45.75, 126.65), (47.35, 123.95), 30),  # 哈齐线
        ((45.75, 126.65), (44.58, 129.63), 30),  # 哈牡线
        ((45.75, 126.65), (46.64, 130.28), 25),  # 哈鹤线
    ]

    for cell in grid_collection.cells:
        lat, lon = cell.center.lat, cell.center.lon
        weight = 0.0

        # 1. 城市影响（高斯衰减）
        for city_lat, city_lon, radius_km, city_weight in cities:
            dist_km = haversine_distance(lat, lon, city_lat, city_lon)
            if dist_km < radius_km:
                city_influence = city_weight * np.exp(-((dist_km / radius_km) ** 2))
                weight = max(weight, city_influence)

        # 2. 交通干线影响
        for (lat1, lon1), (lat2, lon2), width_km in corridors:
            dist_to_line = point_to_line_distance(lat, lon, lat1, lon1, lat2, lon2)
            if dist_to_line < width_km:
                corridor_influence = 0.5 * (1 - dist_to_line / width_km)
                weight = max(weight, corridor_influence)

        # 3. 地形影响（平原 vs 山区）
        terrain_weight = 0.0
        # 松嫩平原（西部）
        if 123 < lon < 127 and 44 < lat < 48:
            terrain_weight = 0.3
        # 三江平原（东部）
        elif 130 < lon < 135 and 46 < lat < 49:
            terrain_weight = 0.25
        # 大兴安岭（西北山区）
        elif lon < 125 and lat > 50:
            terrain_weight = 0.05
        # 小兴安岭（北部山区）
        elif 127 < lon < 130 and lat > 48:
            terrain_weight = 0.1
        else:
            terrain_weight = 0.15

        # 综合权重（城市/交通优先，地形补充）
        final_weight = max(weight, terrain_weight)

        # 根据权重和目标比例计算覆盖概率
        p = min(1.0, ratio * (0.2 + 1.8 * final_weight))
        ground[cell.h3_index] = rng.random() < p

    covered = sum(1 for v in ground.values() if v)
    logging.info(
        f"地面覆盖分配：{covered}/{len(ground)} 网格 "
        f"({covered/max(1,len(ground)):.1%})"
    )
    return ground


def haversine_distance(lat1, lon1, lat2, lon2):
    """计算两点间球面距离（km）"""
    R = 6371.0
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))


def point_to_line_distance(lat, lon, lat1, lon1, lat2, lon2):
    """计算点到线段的最短距离（km）"""
    # 简化：使用投影距离
    d_total = haversine_distance(lat1, lon1, lat2, lon2)
    if d_total < 1e-6:
        return haversine_distance(lat, lon, lat1, lon1)

    # 计算投影参数 t
    t = max(0, min(1, (
        (lat - lat1) * (lat2 - lat1) + (lon - lon1) * (lon2 - lon1)
    ) / ((lat2 - lat1)**2 + (lon2 - lon1)**2)))

    # 投影点
    proj_lat = lat1 + t * (lat2 - lat1)
    proj_lon = lon1 + t * (lon2 - lon1)

    return haversine_distance(lat, lon, proj_lat, proj_lon)


# ══════════════════════════════════════════════════════════════════════════════
# 时刻解析
# ══════════════════════════════════════════════════════════════════════════════

def parse_datetime(s: str) -> datetime:
    """解析 ISO 8601 字符串为 UTC aware datetime。"""
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间格式：{s}，请使用 YYYY-MM-DDTHH:MM:SS")


# ══════════════════════════════════════════════════════════════════════════════
# 主流水线
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args: argparse.Namespace) -> None:
    """顺序调用四个模块，输出覆盖报表。"""

    # ── 配置日志 ──────────────────────────────────────────────────────────────
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")

    # ── 时间窗口 ──────────────────────────────────────────────────────────────
    start_time = parse_datetime(args.start)
    end_time   = parse_datetime(args.end)
    duration_h = (end_time - start_time).total_seconds() / 3600
    logger.info(
        f"仿真时段：{start_time.isoformat()} → {end_time.isoformat()}"
        f"（{duration_h:.1f} 小时）"
    )

    # ── 加载输入数据 ──────────────────────────────────────────────────────────
    geojson   = load_geojson(args.geojson)
    tle_list  = load_tle(args.tle, args.max_sats)

    if not tle_list:
        logger.error("TLE 文件中未找到有效卫星，程序退出。")
        sys.exit(1)

    # 确定 DEM 数据源
    if args.dem:
        dem_source = args.dem
        logger.info(f"使用文件 DEM：{args.dem}")
    else:
        # 从 GeoJSON 估算边界范围
        bounds = _estimate_bounds(geojson)
        dem_source = build_synthetic_dem(bounds)
        logger.info("未指定 DEM 文件，使用合成 DEM（黑龙江地形模型）")

    # ── 射频链路参数 ──────────────────────────────────────────────────────────
    link_params = LinkBudgetParams(
        p_tx_dbm=args.p_tx,
        g_tx_max_dbi=args.g_tx,
        g_rx_dbi=args.g_rx,
        frequency_ghz=args.frequency,
        bandwidth_hz=args.bandwidth,
    )

    # ── 气象数据获取 ──────────────────────────────────────────────────────────
    if args.weather_api_key:
        logger.info("使用 OpenWeatherMap 真实气象数据（网格级精度）")
        weather_provider = OpenWeatherMapProvider(args.weather_api_key)
        env_params = EnvironmentParams(rain_rate_001_mmh=args.rain_rate)  # 默认值
    else:
        logger.info(f"使用静态气象参数：降雨率 {args.rain_rate} mm/h")
        weather_provider = None
        env_params = EnvironmentParams(rain_rate_001_mmh=args.rain_rate)

    # ══════════════════════════════════════════════════════════════════════════
    # 模块一：H3 网格化 + 轨道推演
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【模块一】H3 网格化 + SGP4 轨道推演")
    logger.info("=" * 60)

    m1_engine = ScenarioOrbitEngine(h3_resolution=args.resolution)
    grid_collection, ephemeris_list = m1_engine.run(
        region_geojson=geojson,
        dem_source=dem_source,
        satellite_tle_list=tle_list,
        start_time=start_time,
        end_time=end_time,
        timestep_seconds=args.timestep,
        region_name=args.region_name,
    )
    logger.info(
        f"▶ 网格总数：{grid_collection.total_count:,}  "
        f"卫星：{len(ephemeris_list)}  "
        f"每颗星历步数：{len(ephemeris_list[0].states) if ephemeris_list else 0}"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 模块二：三级可视窗过滤
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【模块二】三级可视窗过滤（波束→仰角→地形）")
    logger.info("=" * 60)

    m2_engine = TrueVisibilityEngine(
        min_elevation_deg=args.min_elevation,
        enable_terrain_check=not args.no_terrain,
    )
    visible_events = m2_engine.run(
        grid_collection=grid_collection,
        ephemeris_list=ephemeris_list,
        dem_source=dem_source,
        timestep_seconds=args.timestep,
    )
    logger.info(
        f"▶ 可视窗口数：{len(visible_events.events):,}  "
        f"涉及网格：{len(set(e.grid_id for e in visible_events.events)):,}"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 模块三：链路预算校验
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【模块三】星地链路预算计算（ITU-R 高保真版）")
    logger.info("=" * 60)

    m3_engine = LinkBudgetEngine(snr_threshold_db=args.snr_threshold)
    valid_windows = m3_engine.run(
        visible_events,
        link_params,
        env_params,
        grid_collection,
        ephemeris_list,
        weather_provider=weather_provider
    )
    logger.info(
        f"▶ 有效通信窗口：{len(valid_windows.windows):,}  "
        f"（SNR ≥ {args.snr_threshold:.1f} dB）"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 模块四：时空融合评估
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("【模块四】时空融合评估与报表生成")
    logger.info("=" * 60)

    ground_coverage = build_ground_coverage(
        grid_collection,
        ratio=args.ground_coverage_ratio,
        seed=args.ground_coverage_seed,
    )

    m4_engine = AssessmentEngine(timestep_seconds=args.timestep)
    report = m4_engine.run(
        valid_windows=valid_windows,
        grid_collection=grid_collection,
        ground_coverage=ground_coverage,
        analysis_start=start_time,
        analysis_end=end_time,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 输出摘要报告
    # ══════════════════════════════════════════════════════════════════════════
    _print_report(report, link_params, args)

    # 保存 JSON 报告
    if args.output:
        _save_report(report, args.output)
        logger.info(f"▶ 完整报告已保存至：{args.output}")


def _estimate_bounds(geojson: dict) -> tuple[float, float, float, float]:
    """从 GeoJSON 估算经纬度边界框。"""
    coords: list[list[float]] = []

    def _collect(geom: dict) -> None:
        if geom["type"] == "Point":
            coords.append(geom["coordinates"])
        elif geom["type"] in ("LineString", "MultiPoint"):
            coords.extend(geom["coordinates"])
        elif geom["type"] in ("Polygon", "MultiLineString"):
            for ring in geom["coordinates"]:
                coords.extend(ring)
        elif geom["type"] == "MultiPolygon":
            for poly in geom["coordinates"]:
                for ring in poly:
                    coords.extend(ring)

    gtype = geojson.get("type", "")
    if gtype == "FeatureCollection":
        for feat in geojson.get("features", []):
            _collect(feat["geometry"])
    elif gtype == "Feature":
        _collect(geojson["geometry"])
    else:
        _collect(geojson)

    if not coords:
        return (121.0, 43.0, 135.0, 54.0)

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    # 稍微外扩 0.5° 以覆盖边界网格
    return (
        min(lons) - 0.5,
        min(lats) - 0.5,
        max(lons) + 0.5,
        max(lats) + 0.5,
    )


def _print_report(report, link_params: LinkBudgetParams, args: argparse.Namespace) -> None:
    """在终端打印格式化覆盖报告。"""
    sep = "=" * 62
    print()
    print(sep)
    print("  星地网络覆盖分析报告")
    print(sep)
    print(f"  区域：{report.region_name}")
    print(f"  时段：{report.analysis_start.strftime('%Y-%m-%d %H:%M')} UTC"
          f" → {report.analysis_end.strftime('%Y-%m-%d %H:%M')} UTC")
    dur = (report.analysis_end - report.analysis_start).total_seconds() / 3600
    print(f"         ({dur:.1f} 小时)")
    print(f"  H3 分辨率：Level {report.h3_resolution}")
    print(f"  网格总数：{report.total_cells:,}")
    print()
    print("─" * 62)
    print("  卫星链路参数（ITU-R 模型）")
    print("─" * 62)
    print(f"  发射功率：       {link_params.p_tx_dbm:.1f} dBm")
    print(f"  最大发射增益：   {link_params.g_tx_max_dbi:.1f} dBi")
    print(f"  接收天线增益：   {link_params.g_rx_dbi:.1f} dBi")
    print(f"  载波频率：       {link_params.frequency_ghz:.2f} GHz")
    print(f"  信道带宽：       {link_params.bandwidth_hz/1e6:.1f} MHz")
    print(f"  SNR 门限：       {args.snr_threshold:.1f} dB")
    print(f"  最小仰角：       {args.min_elevation:.1f} °")
    print()
    print("─" * 62)
    print("  覆盖率对比")
    print("─" * 62)
    print(f"  仅地面网络覆盖率：  {report.avg_ground_only_coverage:.2%}")
    print(f"  仅卫星网络覆盖率：  {report.avg_satellite_coverage:.2%}")
    print(f"  星地融合覆盖率：    {report.avg_combined_coverage_ratio:.2%}")
    print(f"  覆盖率提升：        {report.coverage_improvement*100:+.2f} 百分点")
    print()
    print("─" * 62)
    print("  网络容量统计")
    print("─" * 62)
    print(f"  地面网络容量：      {report.ground_capacity_mbps:.1f} Mbps")
    print(f"  卫星网络容量：      {report.satellite_capacity_mbps:.1f} Mbps")
    print(f"  综合网络容量：      {report.total_capacity_mbps:.1f} Mbps")
    if report.capacity_improvement_ratio != float('inf'):
        print(f"  容量提升比例：      {report.capacity_improvement_ratio:.2%}")
    else:
        print(f"  容量提升比例：      ∞ (无地面网络)")
    print()
    print("─" * 62)
    print("  综合覆盖统计")
    print("─" * 62)
    print(f"  平均综合覆盖率：    {report.avg_combined_coverage_ratio:.2%}")
    print(f"  最低单格覆盖率：    {report.min_combined_coverage_ratio:.2%}")
    print(f"  覆盖率 P25：        {report.p25_coverage_ratio:.2%}")
    print(f"  覆盖率 P75：        {report.p75_coverage_ratio:.2%}")
    print(f"  覆盖率 ≥ 90% 网格： {report.cells_above_90pct_coverage:,} 个")
    print(f"  零覆盖网格：        {report.cells_no_coverage:,} 个")
    print()
    print("─" * 62)
    print("  连续性统计")
    print("─" * 62)
    print(f"  平均最大中断：      {report.avg_max_gap_hours:.2f} 小时")
    print(f"  最差最大中断：      {report.worst_max_gap_hours:.2f} 小时")
    print(sep)
    print()


def _save_report(report, output_path: str) -> None:
    """将完整报告（含各网格明细）保存为 JSON 文件。"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 摘要 + 网格明细
    data = report.to_summary_dict()
    data["grid_details"] = [
        {
            "h3_index": s.h3_index,
            "has_ground": bool(s.has_ground_network),
            "sat_coverage": round(float(s.satellite_coverage_ratio), 4),
            "ground_coverage": round(float(s.ground_coverage_ratio), 4),
            "combined_coverage": round(float(s.combined_coverage_ratio), 4),
            "max_gap_hours": round(float(s.max_gap_seconds) / 3600, 3),
            "sat_windows": int(s.total_satellite_windows),
        }
        for s in report.grid_stats
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
