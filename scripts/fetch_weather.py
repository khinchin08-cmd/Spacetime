#!/usr/bin/env python3
"""
获取黑龙江省真实气象数据示例
============================

使用方法：
  python scripts/fetch_weather.py --api-key YOUR_KEY

数据源：
  - OpenWeatherMap API (免费层：60次/分钟)
  - 申请地址：https://openweathermap.org/api
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime, timezone
from src.weather_data import OpenWeatherMapProvider

# 黑龙江省主要城市坐标
CITIES = {
    "哈尔滨": (45.75, 126.65),
    "齐齐哈尔": (47.35, 123.95),
    "牡丹江": (44.58, 129.60),
    "佳木斯": (46.80, 130.32),
    "大庆": (46.58, 125.10),
}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", required=True, help="OpenWeatherMap API key")
    args = parser.parse_args()

    provider = OpenWeatherMapProvider(args.api_key)
    now = datetime.now(timezone.utc)

    print("黑龙江省实时气象数据")
    print("=" * 60)
    for city, (lat, lon) in CITIES.items():
        env = provider.get_weather(lat, lon, now)
        print(f"{city:8s} | 降雨率: {env.rain_rate_001_mmh:5.1f} mm/h | "
              f"温度: {env.temperature_k-273.15:5.1f}°C | "
              f"水汽: {env.water_vapor_density_gm3:5.2f} g/m³")
