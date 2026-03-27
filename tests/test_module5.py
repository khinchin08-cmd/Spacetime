"""
星地网络覆盖分析系统 — 模块五单元测试
========================================

测试 CZML 生成器的功能正确性。
"""

from datetime import datetime, timedelta

import pytest

from src.models import EphemerisSeries, SatelliteState, ECEFCoord
from src.module5_visualization import CZMLGenerator, generate_satellite_czml


# ══════════════════════════════════════════════════════════════════════════════
# 测试辅助函数
# ══════════════════════════════════════════════════════════════════════════════


def create_mock_satellite_state(
    timestamp: datetime,
    x: float,
    y: float,
    z: float,
) -> SatelliteState:
    """创建模拟的卫星状态。"""
    return SatelliteState(
        timestamp=timestamp,
        ecef=ECEFCoord(x=x, y=y, z=z),
        ecef_vel=ECEFCoord(x=0, y=0, z=0),
    )


def create_mock_ephemeris(
    satellite_id: str,
    start_time: datetime,
    num_states: int = 10,
) -> EphemerisSeries:
    """创建模拟的星历序列（沿赤道圆周）。"""
    states = []
    R = 7000000.0  # 7000 km 半径
    for i in range(num_states):
        angle = 2 * 3.14159 * i / num_states
        x = R * 3.14159 * (i / num_states)  # 简化
        y = R * 3.14159 * ((i + 1) / num_states)
        z = R * 0.5

        states.append(create_mock_satellite_state(
            timestamp=start_time + timedelta(seconds=i * 60),
            x=x,
            y=y,
            z=z,
        ))

    return EphemerisSeries(
        satellite_id=satellite_id,
        tle_name=f"TEST-{satellite_id}",
        tle_line1="1 99999U 23000A   25001.00000000  .00000000  00000-0  00000-0 0  9999",
        tle_line2="2 99999  00.0000 000.0000 0000000 000.0000 000.0000 15.00000000000000",
        states=states,
    )


# ══════════════════════════════════════════════════════════════════════════════
# CZMLGenerator 类测试
# ══════════════════════════════════════════════════════════════════════════════


def test_czml_generator_init():
    """测试 CZMLGenerator 初始化。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(
        start_time=start_time,
        end_time=end_time,
        clock_multiplier=100.0,
        beam_half_angle_deg=15.0,
    )

    assert generator.start_time == start_time
    assert generator.end_time == end_time
    assert generator.clock_multiplier == 100.0
    assert generator.beam_half_angle_deg == 15.0
    assert len(generator._packets) == 0


def test_datetime_to_iso():
    """测试 datetime 转 ISO 8601 字符串。"""
    dt = datetime(2025, 1, 1, 12, 30, 45)
    iso = CZMLGenerator._datetime_to_iso(dt)
    assert iso == "2025-01-01T12:30:45Z"


def test_ecef_to_cartesian():
    """测试 ECEF 坐标转换为笛卡尔列表。"""
    cartesian = CZMLGenerator._ecef_to_cartesian(1000.0, 2000.0, 3000.0)
    assert cartesian == [1000.0, 2000.0, 3000.0]


def test_create_document_packet():
    """测试 Document Packet 创建。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time, 100.0, 15.0)
    doc = generator._create_document_packet()

    assert doc["id"] == "document"
    assert doc["name"] == "星地网络覆盖分析仿真"
    assert doc["version"] == "1.0"
    assert "clock" in doc
    assert doc["clock"]["multiplier"] == 100.0
    assert doc["clock"]["range"] == "LOOP_STOP"


def test_add_document():
    """测试添加 Document Packet。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time)
    generator.add_document()

    assert len(generator._packets) == 1
    assert generator._packets[0]["id"] == "document"


def test_add_satellite():
    """测试添加卫星实体。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time, 100.0, 15.0)
    generator.add_document()

    ephemeris = create_mock_ephemeris("SAT-1", start_time, num_states=5)
    generator.add_satellite(ephemeris, color="#FF0000", show_path=True, show_beam=True)

    # 检查卫星实体
    sat_entities = [p for p in generator._packets if p["id"] == "satellite_SAT-1"]
    assert len(sat_entities) == 1

    sat_entity = sat_entities[0]
    assert sat_entity["name"] == "卫星 SAT-1"
    assert "position" in sat_entity
    assert "point" in sat_entity
    assert "label" in sat_entity
    assert "path" in sat_entity

    # 检查波束实体
    beam_entities = [p for p in generator._packets if p["id"] == "satellite_SAT-1_beam"]
    assert len(beam_entities) == 1

    beam_entity = beam_entities[0]
    assert beam_entity["name"] == "波束覆盖 SAT-1"
    assert "cone" in beam_entity
    assert "parent" in beam_entity


def test_add_satellite_no_beam():
    """测试添加卫星实体（不显示波束）。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time)
    generator.add_document()

    ephemeris = create_mock_ephemeris("SAT-1", start_time, num_states=5)
    generator.add_satellite(ephemeris, show_path=False, show_beam=False)

    # 应该没有波束实体
    beam_entities = [p for p in generator._packets if "beam" in p["id"]]
    assert len(beam_entities) == 0


def test_add_target_region_with_polygon():
    """测试添加目标区域（使用多边形坐标）。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time)
    generator.add_document()

    polygon_coords = [
        [120.0, 45.0],
        [125.0, 45.0],
        [125.0, 50.0],
        [120.0, 50.0],
    ]

    generator.add_target_region(
        polygon_coordinates=polygon_coords,
        name="测试区域",
        color="#00FF00",
    )

    region_entities = [p for p in generator._packets if p["id"] == "target_region"]
    assert len(region_entities) == 1

    region = region_entities[0]
    assert region["name"] == "测试区域"
    assert "polygon" in region


def test_hex_to_rgba():
    """测试十六进制颜色转换。"""
    # 标准格式
    rgba1 = CZMLGenerator._hex_to_rgba("#FF0000")
    assert rgba1 == [255, 0, 0]

    # 无 # 前缀
    rgba2 = CZMLGenerator._hex_to_rgba("00FF00")
    assert rgba2 == [0, 255, 0]

    # 白色
    rgba3 = CZMLGenerator._hex_to_rgba("#FFFFFF")
    assert rgba3 == [255, 255, 255]


def test_generate():
    """测试生成 CZML 数据包列表。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time)
    generator.add_document()

    ephemeris = create_mock_ephemeris("SAT-1", start_time, num_states=3)
    generator.add_satellite(ephemeris)

    packets = generator.generate()

    assert isinstance(packets, list)
    assert len(packets) > 0
    assert packets[0]["id"] == "document"


def test_to_json():
    """测试生成 JSON 字符串。"""
    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    generator = CZMLGenerator(start_time, end_time)
    generator.add_document()

    json_str = generator.to_json(indent=2)

    assert isinstance(json_str, str)
    assert '"id": "document"' in json_str
    assert '"name": "星地网络覆盖分析仿真"' in json_str


# ══════════════════════════════════════════════════════════════════════════════
# 便捷函数测试
# ══════════════════════════════════════════════════════════════════════════════


def test_generate_satellite_czml(tmp_path):
    """测试生成卫星 CZML 文件的便捷函数。"""
    import os

    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 1, 0, 0)

    # 创建模拟星历
    sat1 = create_mock_ephemeris("SAT-1", start_time, num_states=5)
    sat2 = create_mock_ephemeris("SAT-2", start_time, num_states=5)

    # 输出路径
    output_path = str(tmp_path / "test_output.czml")

    # 生成 CZML
    result_path = generate_satellite_czml(
        ephemeris_list=[sat1, sat2],
        start_time=start_time,
        end_time=end_time,
        output_path=output_path,
        clock_multiplier=100.0,
        beam_half_angle_deg=15.0,
    )

    assert result_path == output_path
    assert os.path.exists(output_path)

    # 读取并验证内容
    import json
    with open(output_path, "r", encoding="utf-8") as f:
        czml = json.load(f)

    assert len(czml) > 0
    assert czml[0]["id"] == "document"

    # 检查是否有卫星实体
    satellite_ids = [p["id"] for p in czml if p["id"].startswith("satellite_")]
    assert len(satellite_ids) >= 2


def test_generate_satellite_czml_auto_time(tmp_path):
    """测试自动推断时间范围的 CZML 生成。"""
    import os

    start_time = datetime(2025, 1, 1, 0, 0, 0)

    sat1 = create_mock_ephemeris("SAT-1", start_time, num_states=10)

    output_path = str(tmp_path / "auto_time.czml")

    # 不指定 start_time 和 end_time，应该自动推断
    result_path = generate_satellite_czml(
        ephemeris_list=[sat1],
        output_path=output_path,
    )

    assert os.path.exists(output_path)

    import json
    with open(output_path, "r", encoding="utf-8") as f:
        czml = json.load(f)

    # 检查时间范围
    clock_interval = czml[0]["clock"]["interval"]
    assert "2025-01-01T00:00:00Z" in clock_interval


# ══════════════════════════════════════════════════════════════════════════════
# 集成测试
# ══════════════════════════════════════════════════════════════════════════════


def test_full_czml_generation_workflow(tmp_path):
    """测试完整的 CZML 生成工作流。"""
    import os
    import json

    start_time = datetime(2025, 1, 1, 0, 0, 0)
    end_time = datetime(2025, 1, 1, 2, 0, 0)

    # 创建生成器
    generator = CZMLGenerator(
        start_time=start_time,
        end_time=end_time,
        clock_multiplier=200.0,
        beam_half_angle_deg=20.0,
    )

    # 添加文档
    generator.add_document()

    # 添加目标区域
    generator.add_target_region(
        polygon_coordinates=[
            [120.0, 45.0],
            [125.0, 45.0],
            [125.0, 50.0],
            [120.0, 50.0],
        ],
        name="黑龙江省",
    )

    # 添加多颗卫星
    for i in range(3):
        sat = create_mock_ephemeris(f"SAT-{i+1}", start_time, num_states=10)
        generator.add_satellite(
            ephemeris=sat,
            color=f"#FF{i*50:02X}00",
            show_path=True,
            show_beam=True,
        )

    # 保存到文件
    output_path = str(tmp_path / "full_test.czml")
    generator.to_file(output_path)

    # 验证文件存在
    assert os.path.exists(output_path)

    # 验证 JSON 格式正确
    with open(output_path, "r", encoding="utf-8") as f:
        czml = json.load(f)

    # 验证结构
    assert len(czml) > 0
    assert czml[0]["id"] == "document"

    # 验证至少有目标区域和 3 颗卫星
    assert len(czml) >= 5  # 1 document + 1 region + 3 satellites + 3 beams

    # 验证时间设置
    clock = czml[0]["clock"]
    assert clock["multiplier"] == 200.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
