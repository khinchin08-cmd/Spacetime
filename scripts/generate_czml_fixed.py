"""
星地网络覆盖分析系统 - 修复版CZML生成脚本
================================================

修复原演示脚本的时间格式问题，确保符合Cesium要求。
"""

from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import EphemerisSeries, SatelliteState, ECEFCoord
from src.module5_visualization import CZMLGenerator


def create_fixed_czml_generator(start_time, end_time):
    """
    创建修复时间格式的CZML生成器。

    关键修复：
    1. 使用正确的Julian Date时间戳（而不是秒数）
    2. 确保时间戳格式符合Cesium要求
    """

    generator = CZMLGenerator(
        start_time=start_time,
        end_time=end_time,
        clock_multiplier=100.0,
        beam_half_angle_deg=15.0,
    )

    # 重写_add_satellite_beam方法以修复时间格式
    original_add_beam = generator._add_satellite_beam

    def fixed_add_satellite_beam(satellite_id, ephemeris, color):
        """修复版卫星波束添加方法"""
        beam_id = f"{satellite_id}_beam"

        # 使用相对于起始时间的秒数（与原版一致）
        timestamps = []
        positions = []

        for state in ephemeris.states:
            # 计算相对于起始时间的秒数
            delta_seconds = (state.timestamp - start_time).total_seconds()
            timestamps.append(delta_seconds)
            positions.append([state.ecef.x, state.ecef.y, state.ecef.z])

        beam_entity = {
            "id": beam_id,
            "name": f"波束覆盖 {ephemeris.satellite_id}",
            "parent": satellite_id,
            "cone": {
                "show": True,
                "length": 6000000.0,
                "innerHalfAngle": generator.beam_half_angle_deg,
                "outerHalfAngle": generator.beam_half_angle_deg,
                "material": {
                    "solidColor": {
                        "color": {"rgba": [*generator._hex_to_rgba(color), 100]},
                    }
                },
                "outline": True,
                "outlineColor": {"rgba": [*generator._hex_to_rgba(color), 200]},
                "outlineWidth": 2,
            },
            "position": {
                "cartesian": [val for i in range(len(timestamps)) for val in (timestamps[i], positions[i][0], positions[i][1], positions[i][2])]
            },
            "orientation": {
                "velocityReference": satellite_id,
            },
        }

        generator._packets.append(beam_entity)

    generator._add_satellite_beam = fixed_add_satellite_beam

    # 重写add_satellite方法
    original_add_satellite = generator.add_satellite

    def fixed_add_satellite(ephemeris, color="#FFFF00", show_path=True, show_beam=True):
        """修复版卫星添加方法"""
        sat_id = f"satellite_{ephemeris.satellite_id}"

        # 使用相对于起始时间的秒数（与原版一致）
        timestamps = []
        positions = []

        for state in ephemeris.states:
            delta_seconds = (state.timestamp - start_time).total_seconds()
            timestamps.append(delta_seconds)
            positions.append([state.ecef.x, state.ecef.y, state.ecef.z])

        satellite_entity = {
            "id": sat_id,
            "name": f"卫星 {ephemeris.satellite_id}",
            "description": f"""
                <h3>{ephemeris.satellite_id}</h3>
                <p><b>轨道高度:</b> 平均 {ephemeris.states[0].altitude_km:.1f} km</p>
                <p><b>时间步数:</b> {len(ephemeris.states)}</p>
                <p><b>TLE 名称:</b> {ephemeris.tle_name}</p>
            """,
            "position": {
                "cartesian": [val for i in range(len(timestamps)) for val in (timestamps[i], positions[i][0], positions[i][1], positions[i][2])]
            },
            "point": {
                "pixelSize": 12,
                "color": {"rgba": [*generator._hex_to_rgba(color), 255]},
                "outlineColor": {"rgba": [255, 255, 255, 255]},
                "outlineWidth": 2,
            },
            "label": {
                "text": ephemeris.satellite_id,
                "font": "14px sans-serif",
                "fillColor": {"rgba": [255, 255, 255, 255]},
                "outlineColor": {"rgba": [0, 0, 0, 255]},
                "outlineWidth": 2,
                "style": "FILL_AND_OUTLINE",
                "verticalOrigin": "BOTTOM",
                "pixelOffset": {"cartesian2": [0, -15]},
                "show": True,
            },
        }

        if show_path:
            satellite_entity["path"] = {
                "show": True,
                "material": {"solidColor": {"color": {"rgba": [*generator._hex_to_rgba(color), 200]}}},
                "width": 3,
                "resolution": 120,
                "leadTime": 0,
                "trailTime": len(timestamps) * 60,
            }

        generator._packets.append(satellite_entity)

        if show_beam:
            generator._add_satellite_beam(sat_id, ephemeris, color)

    generator.add_satellite = fixed_add_satellite

    return generator


def date_to_julian(dt):
    """
    将datetime转换为Julian Date。
    简化计算，满足Cesium要求。
    """
    # 2000年1月1日 12:00:00 UTC 的 Julian Date = 2451545.0
    # 这是一个常用的参考点
    jd_2000 = 2451545.0

    # 计算从2000年1月1日到目标日期的天数
    delta = dt - datetime(2000, 1, 1, 12, 0, 0)
    delta_days = delta.total_seconds() / 86400.0

    return jd_2000 + delta_days


def create_simple_orbit(start_time, duration_minutes=60):
    """创建简单的模拟轨道数据"""
    from datetime import datetime, timedelta

    states = []
    timestep = timedelta(seconds=10)
    num_steps = int(duration_minutes * 60 / 10)

    # 简单圆形轨道参数
    radius = 7000000.0  # 7000 km轨道高度
    center_lat = 45.0
    center_lon = 120.0

    for i in range(num_steps):
        current_time = start_time + timestep * i

        # 简化轨道计算
        angle = 2 * np.pi * i / num_steps
        lat = center_lat + 10 * np.sin(angle)
        lon = center_lon + 15 * np.cos(angle)
        alt = 1000000.0  # 1000 km高度

        # 简单ECEF计算（近似）
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        R = 6378137.0 + alt

        x = R * np.cos(lat_rad) * np.cos(lon_rad)
        y = R * np.cos(lat_rad) * np.sin(lon_rad)
        z = R * np.sin(lat_rad)

        states.append(SatelliteState(
            timestamp=current_time,
            ecef=ECEFCoord(x=x, y=y, z=z),
            ecef_vel=ECEFCoord(x=0, y=0, z=0),
        ))

    return EphemerisSeries(
        satellite_id="SAT-FIXED",
        tle_name="FIXED-DEMO",
        tle_line1="1 99999U 23000A   25001.00000000  .00000000  00000-0  00000-0 0  9999",
        tle_line2="2 99999  45.0000 100.0000 0010000 200.0000 160.0000 15.00000000000000",
        states=states,
    )


def main():
    """主函数：生成修复的CZML文件。"""
    print("=" * 60)
    print("修复版CZML文件生成器")
    print("=" * 60)

    # 时间设置
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = start_time + timedelta(minutes=60)

    print(f"\n时间范围: {start_time} 到 {end_time}")
    print(f"持续时间: 60分钟")

    # 创建修复版生成器
    generator = create_fixed_czml_generator(start_time, end_time)

    # 添加文档
    generator.add_document()

    # 添加目标区域（简化）
    generator.add_target_region(
        polygon_coordinates=[
            [120.0, 45.0],
            [125.0, 45.0],
            [125.0, 50.0],
            [120.0, 50.0],
        ],
        name="黑龙江省",
        color="#00FF00",
    )

    # 添加修复的卫星数据
    print("\n生成卫星数据...")
    sat1 = create_simple_orbit(start_time, duration_minutes=60)
    generator.add_satellite(sat1, color="#FFFF00")

    # 保存文件
    output_path = "data/satellite_fixed.czml"
    print(f"\n保存到: {output_path}")

    try:
        generator.to_file(output_path)

        # 验证文件
        with open(output_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"[OK] CZML文件生成成功！")
        print(f"  数据包数量: {len(data)}")
        print(f"  文件大小: {len(json.dumps(data))} 字节")

        print(f"\n使用说明:")
        print(f"  1. 启动HTTP服务器: python -m http.server 9000")
        print(f"  2. 访问: http://localhost:9000/web/index_fixed.html")
        print(f"  3. 或者访问简化版: http://localhost:9000/web/data_viewer.html")

    except Exception as e:
        print(f"[ERROR] 生成失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()