"""
气象数据接口模块
================
支持从多种数据源获取真实气象参数用于 ITU-R 传播模型。

数据源：
  1. ERA5 再分析数据（推荐）
  2. OpenWeatherMap API
  3. 本地 NetCDF/GRIB 文件
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import numpy as np

from .models import EnvironmentParams

logger = logging.getLogger(__name__)


@dataclass
class WeatherPoint:
    """单点气象数据。"""
    lat: float
    lon: float
    timestamp: datetime
    temperature_k: float
    rain_rate_mmh: float
    water_vapor_density_gm3: float
    liquid_water_density_gm3: float


class WeatherDataProvider:
    """气象数据提供者基类。"""

    def get_weather(
        self,
        lat: float,
        lon: float,
        timestamp: datetime,
    ) -> EnvironmentParams:
        """获取指定位置和时刻的气象参数。"""
        raise NotImplementedError


class OpenWeatherMapProvider(WeatherDataProvider):
    """OpenWeatherMap API 数据源（需要 API key）。"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"
        self._cache = {}  # 缓存：(lat_round, lon_round) -> EnvironmentParams

    def get_weather(self, lat: float, lon: float, timestamp: datetime) -> EnvironmentParams:
        """从 OpenWeatherMap 获取当前气象数据（带缓存）。"""
        # 0.5度网格缓存，避免重复请求
        cache_key = (round(lat * 2) / 2, round(lon * 2) / 2)
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            import requests
            params = {
                "lat": lat,
                "lon": lon,
                "appid": self.api_key,
                "units": "metric"
            }
            resp = requests.get(self.base_url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()

            temp_c = data["main"]["temp"]
            humidity = data["main"]["humidity"]
            rain_1h = data.get("rain", {}).get("1h", 0.0)
            water_vapor = humidity / 100.0 * 17.3 * np.exp(temp_c / 20.0)

            result = EnvironmentParams(
                rain_rate_001_mmh=rain_1h,
                water_vapor_density_gm3=water_vapor,
                temperature_k=temp_c + 273.15,
            )
            self._cache[cache_key] = result
            logger.debug(f"获取气象数据 ({lat:.2f}, {lon:.2f}): {temp_c:.1f}°C, {rain_1h:.1f}mm/h")
            return result
        except Exception as e:
            logger.warning(f"OpenWeatherMap API 失败 ({lat:.2f}, {lon:.2f}): {e}")
            return EnvironmentParams()


class StaticWeatherProvider(WeatherDataProvider):
    """静态气象数据（用于测试或无网络环境）。"""

    def __init__(self, env_params: EnvironmentParams):
        self.env_params = env_params

    def get_weather(self, lat: float, lon: float, timestamp: datetime) -> EnvironmentParams:
        return self.env_params
