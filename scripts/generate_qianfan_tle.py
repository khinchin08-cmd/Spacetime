#!/usr/bin/env python3
"""
生成108颗千帆卫星模拟TLE数据
千帆星座：1156km轨道高度，89°倾角，12个轨道面×9颗星
"""
from datetime import datetime, timezone
import math

def checksum(line):
    """计算TLE校验和"""
    s = 0
    for c in line[:-1]:
        if c.isdigit():
            s += int(c)
        elif c == '-':
            s += 1
    return s % 10

def generate_qianfan_tle(num_sats=108):
    """生成千帆星座TLE"""
    epoch = datetime(2025, 1, 1, tzinfo=timezone.utc)
    epoch_year = epoch.year % 100
    epoch_day = epoch.timetuple().tm_yday + epoch.hour/24 + epoch.minute/1440

    # 千帆参数
    altitude_km = 1156
    inclination = 89.0
    num_planes = 12
    sats_per_plane = 9

    # 计算轨道周期
    earth_radius = 6371.0
    orbit_radius = earth_radius + altitude_km
    period_min = 2 * math.pi * math.sqrt(orbit_radius**3 / 398600.4418) / 60
    mean_motion = 1440 / period_min

    tle_list = []
    sat_id = 59000

    for plane in range(num_planes):
        raan = plane * (360.0 / num_planes)
        for sat in range(sats_per_plane):
            mean_anomaly = sat * (360.0 / sats_per_plane)

            name = f"QIANFAN-{plane+1:02d}-{sat+1:02d}"

            # Line 1
            l1 = f"1 {sat_id:5d}U 24999A   {epoch_year:02d}{epoch_day:012.8f}  .00000000  00000-0  00000-0 0  9999"
            l1 = l1[:68] + str(checksum(l1))

            # Line 2
            l2 = f"2 {sat_id:5d} {inclination:8.4f} {raan:8.4f} 0001000 {mean_anomaly:8.4f} {mean_anomaly:8.4f} {mean_motion:11.8f}    10"
            l2 = l2[:68] + str(checksum(l2))

            tle_list.append((name, l1, l2))
            sat_id += 1

    return tle_list

if __name__ == "__main__":
    tles = generate_qianfan_tle(108)

    with open("data/qianfan_108.txt", "w") as f:
        for name, l1, l2 in tles:
            f.write(f"{name}\n{l1}\n{l2}\n")

    print(f"已生成 {len(tles)} 颗千帆卫星TLE数据 -> data/qianfan_108.txt")
    print(f"轨道配置：12个轨道面 × 9颗星，1156km高度，89°倾角")
