"""
星地网络覆盖分析系统 - CZML 演示数据生成脚本
================================================

本脚本用于生成演示用的 CZML 数据文件，可直接用于 Cesium 3D 可视化。

使用方法：
    python scripts/generate_demo_czml.py

输出：
    data/satellite_coverage.czml - CZML 格式的 3D 场景数据
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# 添加项目根目录到路径
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import EphemerisSeries, SatelliteState, ECEFCoord, GridCollection, GridCell, GeoCoord
from src.module5_visualization import generate_satellite_czml


def ecef_from_lla(lat_deg: float, lon_deg: float, alt_m: float) -> tuple:
    """
    将大地坐标 (LLA) 转换为 ECEF 坐标（简化实现）。

    Args:
        lat_deg: 纬度（度）
        lon_deg: 经度（度）
        alt_m: 高度（米）

    Returns:
        (x, y, z) ECEF 坐标（米）
    """
    # WGS84 椭球参数
    a = 6378137.0  # 长半轴（米）
    e2 = 0.00669437999014  # 第一偏心率平方

    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)

    # 卯酉圈曲率半径
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)

    # ECEF 坐标
    x = (N + alt_m) * np.cos(lat) * np.cos(lon)
    y = (N + alt_m) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - e2) + alt_m) * np.sin(lat)

    return x, y, z


def generate_circular_orbit_ecef(
    start_time: datetime,
    duration_seconds: float,
    timestep_seconds: float,
    inclination_deg: float = 45.0,
    altitude_km: float = 1000.0,
    initial_raan_deg: float = 0.0,
) -> list[tuple[datetime, float, float, float]]:
    """
    生成圆形轨道的 ECEF 坐标序列（简化模型）。

    Args:
        start_time: 轨道起始时间
        duration_seconds: 轨道时长（秒）
        timestep_seconds: 时间步长（秒）
        inclination_deg: 轨道倾角（度）
        altitude_km: 轨道高度（千米）
        initial_raan_deg: 初始升交点赤经（度）

    Returns:
        [(时间, x, y, z), ...] 列表
    """
    times = []
    positions = []

    # 地球半径（米）
    R = 6371000.0
    h = altitude_km * 1000.0
    r = R + h

    # 轨道角速度（近似：ω = sqrt(GM / r³)）
    # 地球引力常数 GM ≈ 3.986e14
    GM = 3.986e14
    omega = np.sqrt(GM / r ** 3)

    # 倾角
    inc = np.radians(inclination_deg)
    raan = np.radians(initial_raan_deg)

    # 地球自转角速度（弧度/秒）
    omega_earth = 2 * np.pi / 86164.0905  # 恒星日

    t = 0
    current_time = start_time
    while t <= duration_seconds:
        # 轨道平面内的真近点角（简化：匀速圆周）
        theta = omega * t

        # 轨道平面内坐标
        x_orb = r * np.cos(theta)
        y_orb = r * np.sin(theta)
        z_orb = 0

        # 旋转到 ECI（地心惯性系）
        # 1. 绕 Z 轴旋转 RAAN
        x_raan = x_orb * np.cos(raan) - y_orb * np.sin(raan)
        y_raan = x_orb * np.sin(raan) + y_orb * np.cos(raan)
        z_raan = z_orb

        # 2. 绕 X 轴旋转倾角
        x_incl = x_raan
        y_incl = y_raan * np.cos(inc) - z_raan * np.sin(inc)
        z_incl = y_raan * np.sin(inc) + z_raan * np.cos(inc)

        # 3. 考虑地球自转（ECI → ECEF）
        omega_t = omega_earth * t
        x_ecef = x_incl * np.cos(omega_t) + y_incl * np.sin(omega_t)
        y_ecef = -x_incl * np.sin(omega_t) + y_incl * np.cos(omega_t)
        z_ecef = z_incl

        times.append(current_time)
        positions.append((x_ecef, y_ecef, z_ecef))

        t += timestep_seconds
        current_time += timedelta(seconds=timestep_seconds)

    return list(zip(times, positions))


def create_mock_ephemeris(
    satellite_id: str,
    start_time: datetime,
    duration_minutes: int = 60,
    timestep_seconds: float = 10.0,
    inclination_deg: float = 45.0,
    altitude_km: float = 1000.0,
    initial_raan_deg: float = 0.0,
) -> EphemerisSeries:
    """
    创建模拟的星历数据。

    Args:
        satellite_id: 卫星标识
        start_time: 起始时间
        duration_minutes: 持续时间（分钟）
        timestep_seconds: 时间步长（秒）
        inclination_deg: 轨道倾角（度）
        altitude_km: 轨道高度（千米）
        initial_raan_deg: 初始升交点赤经（度）

    Returns:
        EphemerisSeries 对象
    """
    duration_seconds = duration_minutes * 60

    # 生成轨道坐标
    time_pos_pairs = generate_circular_orbit_ecef(
        start_time=start_time,
        duration_seconds=duration_seconds,
        timestep_seconds=timestep_seconds,
        inclination_deg=inclination_deg,
        altitude_km=altitude_km,
        initial_raan_deg=initial_raan_deg,
    )

    # 构建 SatelliteState 列表
    states = []
    for time, (x, y, z) in time_pos_pairs:
        # 速度（差分近似）
        ecef = ECEFCoord(x=x, y=y, z=z)
        # 简化：使用轨道速度的近似值
        v_mag = np.sqrt(3.986e14 / (6371000.0 + altitude_km * 1000.0))
        # 假设沿切线方向（简化）
        ecef_vel = ECEFCoord(
            x=0,
            y=v_mag * np.cos(np.radians(inclination_deg)),
            z=v_mag * np.sin(np.radians(inclination_deg)),
        )

        states.append(SatelliteState(
            timestamp=time,
            ecef=ecef,
            ecef_vel=ecef_vel,
        ))

    return EphemerisSeries(
        satellite_id=satellite_id,
        tle_name=f"DEMO-{satellite_id}",
        tle_line1="1 99999U 23000A   25001.00000000  .00000000  00000-0  00000-0 0  9999",
        tle_line2="2 99999  45.0000 100.0000 0010000 200.0000 160.0000 15.00000000000000",
        states=states,
    )


def main():
    """主函数：生成演示 CZML 文件。"""
    print("=" * 70)
    print("星地网络覆盖分析系统 - CZML 演示数据生成")
    print("=" * 70)

    # 时间设置
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    duration_minutes = 90  # 仿真时长：90 分钟
    timestep_seconds = 10.0  # 时间步长：10 秒

    print(f"\n仿真参数:")
    print(f"  起始时间: {start_time}")
    print(f"  持续时长: {duration_minutes} 分钟")
    print(f"  时间步长: {timestep_seconds} 秒")

    # 生成多颗卫星（模拟星座）
    ephemeris_list = []

    # 卫星 1: 倾角 45°, 高度 1000 km
    print(f"\n生成卫星 1: 倾角 45°, 高度 1000 km")
    sat1 = create_mock_ephemeris(
        satellite_id="SAT-1",
        start_time=start_time,
        duration_minutes=duration_minutes,
        timestep_seconds=timestep_seconds,
        inclination_deg=45.0,
        altitude_km=1000.0,
        initial_raan_deg=0.0,
    )
    ephemeris_list.append(sat1)
    print(f"  状态点数: {len(sat1.states)}")

    # 卫星 2: 倾角 60°, 高度 800 km, RAAN 偏移 60°
    print(f"\n生成卫星 2: 倾角 60°, 高度 800 km")
    sat2 = create_mock_ephemeris(
        satellite_id="SAT-2",
        start_time=start_time,
        duration_minutes=duration_minutes,
        timestep_seconds=timestep_seconds,
        inclination_deg=60.0,
        altitude_km=800.0,
        initial_raan_deg=60.0,
    )
    ephemeris_list.append(sat2)
    print(f"  状态点数: {len(sat2.states)}")

    # 卫星 3: 倾角 30°, 高度 1200 km, RAAN 偏移 120°
    print(f"\n生成卫星 3: 倾角 30°, 高度 1200 km")
    sat3 = create_mock_ephemeris(
        satellite_id="SAT-3",
        start_time=start_time,
        duration_minutes=duration_minutes,
        timestep_seconds=timestep_seconds,
        inclination_deg=30.0,
        altitude_km=1200.0,
        initial_raan_deg=120.0,
    )
    ephemeris_list.append(sat3)
    print(f"  状态点数: {len(sat3.states)}")

    # 黑龙江省边界（简化多边形）
    heilongjiang_polygon = [
        [121.5, 43.5],  # 西南
        [135.0, 43.5],  # 东南
        [135.0, 53.5],  # 东北
        [121.5, 53.5],  # 西北
        [121.5, 43.5],  # 闭合
    ]

    # 黑龙江省网格（简化：只创建几个关键点）
    grid_cells = []
    key_points = [
        (47.8, 127.5, "哈尔滨"),
        (45.7, 126.6, "齐齐哈尔"),
        (46.6, 124.8, "大庆"),
        (48.4, 129.5, "佳木斯"),
        (50.2, 127.5, "黑河"),
    ]
    for lat, lon, name in key_points:
        center = GeoCoord(lat=float(lat), lon=float(lon), alt=0.0)
        x, y, z = ecef_from_lla(float(lat), float(lon), 0.0)
        grid_cells.append(GridCell(
            h3_index=f"grid_{name}",
            center=center,
            ecef=ECEFCoord(x=float(x), y=float(y), z=float(z))
        ))

    grid_collection = GridCollection(
        cells=grid_cells,
        h3_resolution=5,
        region_name="黑龙江省"
    )

    # 输出路径
    output_path = "data/satellite_coverage.czml"
    print(f"\n生成 CZML 文件: {output_path}")
    print(f"  关键城市: {len(grid_cells)} 个")

    # 生成 CZML
    try:
        from src.module5_visualization import CZMLGenerator

        generator = CZMLGenerator(
            start_time=start_time,
            end_time=start_time + timedelta(minutes=duration_minutes),
            clock_multiplier=100.0,
            beam_half_angle_deg=15.0,
        )

        generator.add_document()

        # 添加卫星（关闭轨迹和波束）
        colors = ["#FFFF00", "#FF00FF", "#00FFFF"]
        for i, eph in enumerate(ephemeris_list):
            generator.add_satellite(eph, color=colors[i], show_path=False, show_beam=False)

        # 添加目标区域
        generator.add_target_region(grid_collection=grid_collection, name="黑龙江省")

        # 保存文件
        generator.to_file(output_path)
        print(f"\n[OK] CZML 文件生成成功！")
        print(f"\n使用说明:")
        print(f"  1. 双击打开 web/index.html 文件")
        print(f"  2. 使用时间轴控制播放进度")
        print(f"  3. 拖拽鼠标旋转视角，滚轮缩放")
        print(f"  4. 点击卫星可查看详细信息")

    except Exception as e:
        print(f"\n[ERROR] 生成失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
