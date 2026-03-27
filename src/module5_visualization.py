"""
星地网络覆盖分析系统 — 模块五：CZML 3D 动态仿真可视化
========================================================

本模块负责将前序模块生成的轨道数据、覆盖状态转换为 CZML 格式，
供 CesiumJS 进行 3D 动态仿真展示。

核心功能：
1. 生成 CZML Document Packet（时钟设置）
2. 生成 Satellite Entities（轨迹、动态位置、波束覆盖）
3. 生成 Target Area Entity（目标区域/网格边界）

依赖：czml3（可选，纯 JSON 字典构建也可）
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional, Any

from .models import EphemerisSeries, GridCollection, ValidCommWindows


# ══════════════════════════════════════════════════════════════════════════════
# CZML 生成器类
# ══════════════════════════════════════════════════════════════════════════════


class CZMLGenerator:
    """
    CZML 格式数据生成器。

    将卫星星历、网格数据和覆盖窗口转换为 CesiumJS 可识别的 CZML JSON 结构。

    Attributes:
        start_time: 仿真开始时间
        end_time: 仿真结束时间
        clock_multiplier: 时间播放倍速（Cesium 时钟）
        beam_half_angle_deg: 波束半角（度），用于绘制圆锥传感器
    """

    def __init__(
        self,
        start_time: datetime,
        end_time: datetime,
        clock_multiplier: float = 100.0,
        beam_half_angle_deg: float = 15.0,
    ):
        """
        初始化 CZML 生成器。

        Args:
            start_time: 仿真起始时刻（UTC）
            end_time: 仿真结束时刻（UTC）
            clock_multiplier: Cesium 时钟播放倍速
            beam_half_angle_deg: 卫星波束半锥角（度）
        """
        self.start_time = start_time
        self.end_time = end_time
        self.clock_multiplier = clock_multiplier
        self.beam_half_angle_deg = beam_half_angle_deg

        # CZML 数据包列表
        self._packets: List[Dict[str, Any]] = []

    # ── 内部辅助方法 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _datetime_to_iso(dt: datetime) -> str:
        """将 datetime 转换为 ISO 8601 字符串（带 'Z' 后缀）。"""
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _ecef_to_cartesian(x: float, y: float, z: float) -> List[float]:
        """将 ECEF 坐标（米）转换为 Cesium 笛卡尔坐标列表 [x, y, z]。"""
        return [x, y, z]

    def _create_document_packet(self) -> Dict[str, Any]:
        """
        创建 CZML Document Packet。

        定义整个场景的时钟设置、名称和版本信息。
        """
        return {
            "id": "document",
            "name": "星地网络覆盖分析仿真",
            "version": "1.0",
            "clock": {
                "interval": (
                    f"{self._datetime_to_iso(self.start_time)}/"
                    f"{self._datetime_to_iso(self.end_time)}"
                ),
                "currentTime": self._datetime_to_iso(self.start_time),
                "multiplier": self.clock_multiplier,
                "range": "LOOP_STOP",
                "step": "SYSTEM_CLOCK_MULTIPLIER",
            },
        }

    # ── 核心生成方法 ────────────────────────────────────────────────────────────

    def add_document(self) -> None:
        """添加 Document Packet（每个 CZML 文件必须首先添加）。"""
        self._packets.append(self._create_document_packet())

    def add_satellite(
        self,
        ephemeris: EphemerisSeries,
        color: str = "#FFFF00",  # 黄色
        show_path: bool = True,
        show_beam: bool = True,
    ) -> None:
        """
        添加卫星实体到 CZML。

        Args:
            ephemeris: 卫星星历序列数据
            color: 卫星颜色（十六进制，如 "#FF0000"）
            show_path: 是否显示轨迹线
            show_beam: 是否显示波束圆锥
        """
        sat_id = f"satellite_{ephemeris.satellite_id}"

        # 时间戳数组（秒数）
        timestamps = [
            (s.timestamp - self.start_time).total_seconds()
            for s in ephemeris.states
        ]

        # 位置数组（ECEF 笛卡尔坐标）
        positions = [
            self._ecef_to_cartesian(s.ecef.x, s.ecef.y, s.ecef.z)
            for s in ephemeris.states
        ]

        # 构建时间串
        iso_timestamps = [
            self._datetime_to_iso(s.timestamp) for s in ephemeris.states
        ]

        # 卫星实体基础属性
        satellite_entity = {
            "id": sat_id,
            "name": f"卫星 {ephemeris.satellite_id}",
            "description": f"""
                <h3>{ephemeris.satellite_id}</h3>
                <p><b>轨道高度:</b> 平均 {ephemeris.states[0].altitude_km:.1f} km</p>
                <p><b>时间步数:</b> {len(ephemeris.states)}</p>
                <p><b>TLE 名称:</b> {ephemeris.tle_name}</p>
            """,
            # 动态位置（使用 Cartesian3）
            "position": {
                "epoch": self._datetime_to_iso(self.start_time),
                "cartesian": [
                    val
                    for t, pos in zip(timestamps, positions)
                    for val in [t, *pos]
                ]
            },
            # 卫星点样式
            "point": {
                "pixelSize": 12,
                "color": {"rgba": [*self._hex_to_rgba(color), 255]},
                "outlineColor": {"rgba": [255, 255, 255, 255]},
                "outlineWidth": 2,
            },
            # 轨迹标签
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

        # 添加轨迹线
        if show_path:
            satellite_entity["path"] = {
                "show": True,
                "material": {"solidColor": {"color": {"rgba": [*self._hex_to_rgba(color), 200]}}},
                "width": 3,
                "resolution": 120,  # 每个时间区间的采样数
                "leadTime": 0,
                "trailTime": len(timestamps) * 60,  # 显示全部历史轨迹
            }

        self._packets.append(satellite_entity)

        # 添加波束圆锥
        if show_beam:
            self._add_satellite_beam(sat_id, ephemeris, color)

    def _add_satellite_beam(
        self,
        satellite_id: str,
        ephemeris: EphemerisSeries,
        color: str,
    ) -> None:
        """
        添加卫星波束圆锥实体。

        Args:
            satellite_id: 关联的卫星 ID
            ephemeris: 卫星星历序列
            color: 波束颜色
        """
        beam_id = f"{satellite_id}_beam"

        # 时间戳和位置
        timestamps = [
            (s.timestamp - self.start_time).total_seconds()
            for s in ephemeris.states
        ]

        positions = [
            self._ecef_to_cartesian(s.ecef.x, s.ecef.y, s.ecef.z)
            for s in ephemeris.states
        ]

        beam_entity = {
            "id": beam_id,
            "name": f"波束覆盖 {ephemeris.satellite_id}",
            "parent": satellite_id,  # 关联到卫星实体
            # 圆锥传感器
            "cone": {
                "show": True,
                "length": 6000000.0,  # 波束长度（6,000 km，指向地面）
                "innerHalfAngle": self.beam_half_angle_deg,  # 半锥角
                "outerHalfAngle": self.beam_half_angle_deg,
                "material": {
                    "solidColor": {
                        "color": {"rgba": [*self._hex_to_rgba(color), 100]},  # 半透明
                    }
                },
                "outline": True,
                "outlineColor": {"rgba": [*self._hex_to_rgba(color), 200]},
                "outlineWidth": 2,
            },
            # 定位：圆锥顶部跟随卫星
            "position": {
                "epoch": self._datetime_to_iso(self.start_time),
                "cartesian": [
                    val
                    for t, pos in zip(timestamps, positions)
                    for val in [t, *pos]
                ]
            },
            # 朝向：指向地心
            "orientation": {
                "velocityReference": satellite_id,  # 基于速度方向
            },
        }

        self._packets.append(beam_entity)

    def add_target_region(
        self,
        grid_collection: Optional[GridCollection] = None,
        polygon_coordinates: Optional[List[List[float]]] = None,
        name: str = "目标区域",
        color: str = "#00FF00",  # 绿色
    ) -> None:
        """
        添加目标区域实体（H3 网格或多边形边界）。

        Args:
            grid_collection: H3 网格集合（优先使用）
            polygon_coordinates: 多边形坐标 [lon, lat] 列表（备用）
            name: 区域名称
            color: 区域填充颜色
        """
        region_id = "target_region"

        if grid_collection is not None and len(grid_collection.cells) > 0:
            # 使用 H3 网格创建多边形点集
            lon_lat_list = [
                [cell.center.lon, cell.center.lat]
                for cell in grid_collection.cells
            ]
        elif polygon_coordinates is not None:
            lon_lat_list = polygon_coordinates
        else:
            return  # 无数据可添加

        # 黑龙江省简化边界（示例数据）
        # 实际项目中应从 GeoJSON 文件读取
        if not lon_lat_list:
            lon_lat_list = [
                [122.0, 48.0], [125.0, 48.0], [128.0, 47.0],
                [130.0, 46.0], [132.0, 46.0], [133.0, 47.0],
                [134.0, 48.0], [135.0, 49.0], [134.0, 51.0],
                [133.0, 52.0], [131.0, 53.0], [129.0, 53.0],
                [127.0, 52.0], [125.0, 51.0], [123.0, 50.0],
                [122.0, 49.0],
            ]

        # 构建多边形层级（Cesium 要求第一个点重复以闭合）
        positions = [
            coord for point in lon_lat_list for coord in point
        ] + lon_lat_list[0]  # 闭合多边形

        region_entity = {
            "id": region_id,
            "name": name,
            "description": f"<p>{name} - 覆盖分析目标区域</p>",
            "polygon": {
                "positions": {
                    "cartographicDegrees": positions,
                },
                "material": {
                    "solidColor": {
                        "color": {"rgba": [*self._hex_to_rgba(color), 100]},  # 半透明
                    }
                },
                "outline": True,
                "outlineColor": {"rgba": [*self._hex_to_rgba(color), 255]},
                "outlineWidth": 2,
                "height": 0,  # 地表高度
                "classificationType": "TERRAIN",
            },
        }

        self._packets.append(region_entity)

    def add_coverage_indicators(
        self,
        comm_windows: Optional[ValidCommWindows] = None,
        grid_collection: Optional[GridCollection] = None,
    ) -> None:
        """
        添加覆盖指示器（高亮显示有覆盖的网格）。

        Args:
            comm_windows: 有效通信窗口（用于确定哪些网格有覆盖）
            grid_collection: H3 网格集合
        """
        if comm_windows is None or grid_collection is None:
            return

        # 找出有覆盖的网格 ID
        covered_grid_ids = set(win.grid_id for win in comm_windows.windows)

        # 为每个有覆盖的网格添加指示点
        for cell in grid_collection.cells:
            if cell.h3_index in covered_grid_ids:
                indicator_id = f"coverage_{cell.h3_index}"
                indicator_entity = {
                    "id": indicator_id,
                    "name": f"覆盖网格 {cell.h3_index}",
                    "position": {
                        "cartographicDegrees": [
                            cell.center.lon,
                            cell.center.lat,
                            cell.center.alt / 1000.0,  # 转换为公里
                        ],
                    },
                    "point": {
                        "pixelSize": 5,
                        "color": {"rgba": [0, 255, 0, 200]},  # 绿色
                        "outlineColor": {"rgba": [255, 255, 255, 255]},
                        "outlineWidth": 1,
                    },
                }
                self._packets.append(indicator_entity)

    # ── 输出方法 ─────────────────────────────────────────────────────────────────

    def generate(self) -> List[Dict[str, Any]]:
        """
        生成完整的 CZML 数据包列表。

        Returns:
            CZML JSON 字典列表
        """
        return self._packets

    def to_json(self, indent: int = 2) -> str:
        """
        将 CZML 数据转换为 JSON 字符串。

        Args:
            indent: JSON 缩进空格数

        Returns:
            CZML JSON 字符串
        """
        return json.dumps(self._packets, indent=indent, ensure_ascii=False)

    def to_file(self, filepath: str) -> None:
        """
        将 CZML 数据保存到文件。

        Args:
            filepath: 输出文件路径（.czml 或 .json）
        """
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    # ── 静态工具方法 ────────────────────────────────────────────────────────────

    @staticmethod
    def _hex_to_rgba(hex_color: str) -> List[int]:
        """
        将十六进制颜色转换为 RGBA 列表。

        Args:
            hex_color: 十六进制颜色（如 "#FF0000" 或 "FF0000"）

        Returns:
            [R, G, B] 整数列表（范围 0-255）
        """
        hex_color = hex_color.lstrip("#")
        if len(hex_color) == 6:
            return [int(hex_color[i:i+2], 16) for i in (0, 2, 4)]
        raise ValueError(f"无效的十六进制颜色: {hex_color}")


# ══════════════════════════════════════════════════════════════════════════════
# 便捷函数
# ══════════════════════════════════════════════════════════════════════════════


def generate_satellite_czml(
    ephemeris_list: List[EphemerisSeries],
    grid_collection: Optional[GridCollection] = None,
    comm_windows: Optional[ValidCommWindows] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    output_path: str = "satellite_coverage.czml",
    clock_multiplier: float = 100.0,
    beam_half_angle_deg: float = 15.0,
) -> str:
    """
    生成卫星覆盖分析的 CZML 文件（便捷函数）。

    Args:
        ephemeris_list: 卫星星历列表（可多颗卫星）
        grid_collection: H3 网格集合（可选）
        comm_windows: 有效通信窗口（可选，用于显示覆盖指示器）
        start_time: 仿真开始时间（可选，默认取第一个星历的时间）
        end_time: 仿真结束时间（可选，默认取最后一个星历的时间）
        output_path: 输出 CZML 文件路径
        clock_multiplier: 时间播放倍速
        beam_half_angle_deg: 波束半锥角（度）

    Returns:
        生成的 CZML 文件路径
    """
    # 确定时间范围
    if start_time is None:
        start_time = min(e.states[0].timestamp for e in ephemeris_list)
    if end_time is None:
        end_time = max(e.states[-1].timestamp for e in ephemeris_list)

    # 创建生成器
    generator = CZMLGenerator(
        start_time=start_time,
        end_time=end_time,
        clock_multiplier=clock_multiplier,
        beam_half_angle_deg=beam_half_angle_deg,
    )

    # 添加基础实体
    generator.add_document()

    # 添加目标区域
    generator.add_target_region(
        grid_collection=grid_collection,
        name="分析区域",
    )

    # 添加覆盖指示器
    generator.add_coverage_indicators(
        comm_windows=comm_windows,
        grid_collection=grid_collection,
    )

    # 添加卫星（使用不同颜色）
    satellite_colors = [
        "#FFFF00",  # 黄色
        "#FF00FF",  # 洋红
        "#00FFFF",  # 青色
        "#FF8800",  # 橙色
        "#FF0088",  # 粉红
    ]

    for i, ephemeris in enumerate(ephemeris_list):
        color = satellite_colors[i % len(satellite_colors)]
        generator.add_satellite(
            ephemeris=ephemeris,
            color=color,
            show_path=True,
            show_beam=True,
        )

    # 保存到文件
    generator.to_file(output_path)

    return output_path
