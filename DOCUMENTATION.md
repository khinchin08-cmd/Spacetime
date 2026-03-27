# 星地网络覆盖分析系统 — 完整说明文档

**版本**：1.1.0
**最后更新**：2026-03-24
**测试状态**：207 个单元测试全部通过 ✅

---

## 目录

1. [项目概述](#1-项目概述)
2. [快速开始](#2-快速开始)
3. [环境安装](#3-环境安装)
4. [项目目录结构](#4-项目目录结构)
5. [系统数据流架构](#5-系统数据流架构)
6. [数据模型（models.py）](#6-数据模型modelspy)
7. [模块一：区域网格化与轨道推演](#7-模块一区域网格化与轨道推演-module1_scenariopy)
8. [模块二：三级可视窗过滤引擎](#8-模块二三级可视窗过滤引擎-module2_visibilitypy)
9. [模块三：星地链路预算引擎](#9-模块三星地链路预算引擎-module3_link_budgetpy)
10. [模块四：时空融合评估引擎](#10-模块四时空融合评估引擎-module4_assessmentpy)
11. [模块五：CZML 3D 可视化](#11-模块五czml-3d-可视化-module5_visualizationpy)
12. [主入口脚本（main.py）](#12-主入口脚本mainpy)
13. [千帆星座 TLE 生成](#13-千帆星座-tle-生成)
14. [真实气象数据集成](#14-真实气象数据集成)
15. [数据格式详解](#15-数据格式详解)
16. [命令行参数完整参考](#16-命令行参数完整参考)
17. [输出报告格式](#17-输出报告格式)
18. [核心算法原理](#18-核心算法原理)
19. [单元测试说明](#19-单元测试说明)
20. [已知限制与扩展方向](#20-已知限制与扩展方向)

---

## 1. 项目概述

### 1.1 背景与目标

本系统用于分析**卫星通信与地面基站融合网络**对特定省级行政区（默认：黑龙江省）的空间覆盖能力。它回答以下核心问题：

> 在给定的卫星星座、地面基站分布和时间窗口内，黑龙江省每一个六边形网格单元的通信覆盖率是多少？最长无覆盖中断时间是多少？

### 1.2 技术特点

| 特性 | 说明 |
|------|------|
| **精确轨道推演** | 使用 SGP4 算法（工业标准，与 NORAD/Celestrak 兼容）计算卫星位置 |
| **三级可见性过滤** | 波束多边形粗筛 → 几何仰角精筛 → DEM 地形遮挡校验，消除虚假可见 |
| **物理链路预算** | 基于 Friis 传输公式计算接收功率，剔除信号强度不足的伪通信窗口 |
| **真实气象数据集成** | 接入 OpenWeatherMap API，支持网格级温度、湿度、气压、降雨数据 |
| **ITU-R 大气模型** | 实现 ITU-R P.676 气体衰减和 P.838 雨衰模型，精确计算链路损耗 |
| **H3 六边形网格** | 使用 Uber H3 空间索引，等面积六边形，可按分辨率无缝缩放 |
| **星地融合评估** | 卫星覆盖与地面基站覆盖逻辑 OR，统一输出综合覆盖率与最大中断时长 |
| **CZML 3D 可视化** | 生成 Cesium 兼容的 CZML 场景文件，支持卫星轨迹和覆盖区域动态渲染 |
| **纯 Python 实现** | 核心算法零 C 扩展依赖（numpy + sgp4），跨平台可移植 |

### 1.3 系统规模（实测数据）

| 参数 | 数值 |
|------|------|
| 区域 | 黑龙江省（约 47 万 km²） |
| H3 分辨率 Level 5 网格数 | 2,176 个 |
| 卫星数（演示） | 30 颗 LEO |
| 仿真时长 | 6 小时 |
| 时间步长 | 600 秒（10 分钟） |
| 可视窗口总量 | 38,992 个 |
| 端到端运行时间 | < 5 秒 |

---

## 2. 快速开始

### 2.1 一键运行（3 步）

```bash
# 第 1 步：安装依赖
pip install -r requirements.txt

# 第 2 步：下载数据（GeoJSON + TLE，约 10 秒）
python scripts/download_data.py --skip-dem

# 第 3 步：运行完整分析流程
python main.py \
  --geojson data/heilongjiang.json \
  --tle     data/iridium.txt \
  --start   2025-01-01T00:00:00 \
  --end     2025-01-01T06:00:00 \
  --resolution 5 \
  --output  results/report.json
```

### 2.2 典型输出

```
==============================================================
  星地网络覆盖分析报告
==============================================================
  区域：黑龙江省
  时段：2025-01-01 00:00 UTC → 2025-01-01 06:00 UTC (6.0 小时)
  H3 分辨率：Level 5
  网格总数：2,176
──────────────────────────────────────────────────────────────
  综合覆盖统计
──────────────────────────────────────────────────────────────
  平均综合覆盖率：    49.47%
  最低单格覆盖率：    32.43%
  覆盖率 P25：        37.84%
  覆盖率 P75：        45.95%
  覆盖率 ≥ 90% 网格： 346 个
  零覆盖网格：        0 个
──────────────────────────────────────────────────────────────
  连续性统计
──────────────────────────────────────────────────────────────
  平均最大中断：      0.64 小时
  最差最大中断：      1.33 小时
==============================================================
```

---

## 3. 环境安装

### 3.1 Python 版本要求

- Python **≥ 3.10**（使用了 `X | Y` 类型注解语法）
- 推荐 Python 3.11 或 3.12

### 3.2 安装核心依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 完整内容：

| 包名 | 版本要求 | 用途 |
|------|---------|------|
| `numpy` | ≥ 1.24 | 数值计算核心 |
| `h3` | ≥ 3.7 | H3 六边形网格索引 |
| `sgp4` | ≥ 2.21 | SGP4 卫星轨道推演 |
| `geopandas` | ≥ 0.13 | GeoJSON 读取（可选） |
| `shapely` | ≥ 2.0 | 几何操作 |
| `rasterio` | ≥ 1.3 | DEM GeoTIFF 读取 |
| `scipy` | ≥ 1.10 | 空间索引 |
| `pandas` | ≥ 2.0 | 数据分析 |
| `pytest` | ≥ 7.4 | 单元测试框架 |

### 3.3 安装数据下载额外依赖

```bash
pip install requests   # 用于 download_data.py HTTP 下载
```

### 3.4 验证安装

```bash
# 运行全部 193 个单元测试
python -m pytest tests/ -v

# 预期输出末尾：
# 193 passed in 0.30s
```

---

## 4. 项目目录结构

```
test1/
│
├── src/                          # 核心源代码包
│   ├── __init__.py
│   ├── models.py                 # 全部跨模块数据类定义
│   ├── module1_scenario.py       # 模块一：H3 网格化 + SGP4 轨道推演
│   ├── module2_visibility.py     # 模块二：三级可视窗过滤引擎
│   ├── module3_link_budget.py    # 模块三：星地链路预算计算（含气象数据）
│   ├── module4_assessment.py     # 模块四：时空融合评估与报表
│   └── module5_visualization.py  # 模块五：CZML 3D 动态仿真可视化
│
├── tests/                        # 单元测试套件
│   ├── __init__.py
│   ├── test_module1.py           # 44 个测试（网格化、坐标转换、轨道推演）
│   ├── test_module2.py           # 84 个测试（三级过滤、Bresenham 射线）
│   ├── test_module3.py           # 56 个测试（FSPL、链路余量、窗口过滤）
│   ├── test_module4.py           # 53 个测试（覆盖统计、端到端流水线）
│   └── test_module5.py           # 14 个测试（CZML 生成、Cesium 可视化）
│
├── scripts/                      # 工具脚本
│   ├── download_data.py          # 真实数据自动下载脚本
│   ├── generate_qianfan_tle.py   # 千帆星座 TLE 生成脚本
│   └── generate_demo_czml.py     # CZML 演示数据生成脚本
│
├── data/                         # 数据目录（运行后生成）
│   ├── README.md                 # 数据获取详细说明
│   ├── heilongjiang.json         # 黑龙江省边界 GeoJSON（下载后）
│   ├── iridium.txt               # TLE 卫星轨道数据（下载后）
│   ├── qianfan_108.txt           # 千帆星座 TLE（生成后）
│   └── dem_heilongjiang.tif      # SRTM DEM 文件（可选，手动下载）
│
├── web/                          # 前端可视化
│   └── index.html                # Cesium 3D 渲染页面（CDN 集成）
│
├── results/                      # 分析结果输出目录
│   └── report.json               # 完整覆盖分析报告（运行后生成）
│
├── main.py                       # 主入口 CLI 脚本
├── requirements.txt              # Python 依赖清单
└── pyproject.toml                # 项目元数据
```

---

## 5. 系统数据流架构

```
外部输入
   │
   ├── 区域 GeoJSON（黑龙江省边界）
   ├── DEM 高程文件（SRTM GeoTIFF 或内置合成模型）
   └── TLE 卫星轨道数据（Celestrak / SatNOGS）
   │
   ▼
┌─────────────────────────────────────────────────────────────────┐
│  模块一：ScenarioOrbitEngine                                     │
│                                                                 │
│  GeoJSON → H3 网格索引 → DEM 高程采样 → ECEF 坐标转换            │
│                                  ↓                              │
│  TLE → SGP4 轨道推演 → TEME→ECEF 坐标旋转                        │
│                                                                 │
│  输出：GridCollection（2176 网格）+ List[EphemerisSeries]（37步） │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  模块二：TrueVisibilityEngine（三级过滤）                         │
│                                                                 │
│  Level 1：波束多边形粗筛（地球中心角，O(N) 向量化）               │
│     └→ Level 2：几何仰角精筛（ECEF 三维精确计算，≥10°）           │
│           └→ Level 3：Bresenham DEM 地形遮挡校验（可选）          │
│                                                                 │
│  输出：VisibleEvents（38,992 个可视时间窗口）                     │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  模块三：LinkBudgetEngine                                        │
│                                                                 │
│  对每个可视窗口：逐时刻 FSPL → P_rx → 链路余量 → 余量≥0 通过     │
│                                                                 │
│  输出：ValidCommWindows（有效通信窗口集合）                        │
└─────────────────────┬───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│  模块四：AssessmentEngine                                        │
│                                                                 │
│  时间轴离散化 → 卫星覆盖时间线 → 地面覆盖 OR → 最大中断统计       │
│  逐网格 GridCoverageStats → 汇总 ProvinceReport                   │
│                                                                 │
│  输出：ProvinceReport（全省覆盖性能报表）                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 6. 数据模型（models.py）

`models.py` 定义了四个模块之间传递的全部数据类，使用 Python 标准 `dataclasses`，无额外框架依赖。

### 6.1 基础几何类型

#### `ECEFCoord`
地固坐标系（Earth-Centered Earth-Fixed）笛卡尔坐标，单位：**米**。

```python
@dataclass
class ECEFCoord:
    x: float   # 指向本初子午线与赤道交点方向
    y: float   # 指向东经 90° 方向
    z: float   # 指向北极方向

    def to_array(self) -> np.ndarray  # 返回 (3,) 数组
    def radius_m(self) -> float       # 距地心距离（米）
```

**坐标系说明**：X 轴指向本初子午线，Z 轴指向北极。对于黑龙江省（约 128°E）：X 为负，Y 为正。

#### `GeoCoord`
WGS-84 大地坐标（经纬高）。

```python
@dataclass
class GeoCoord:
    lat: float      # 纬度（度），范围 [-90, 90]
    lon: float      # 经度（度），范围 [-180, 180]
    alt: float = 0  # 大地高（米），由 DEM 采样填充
```

### 6.2 模块一输出类型

#### `GridCell`
单个 H3 六边形网格单元，包含空间位置信息。

```python
@dataclass
class GridCell:
    h3_index: str     # H3 索引字符串，如 "851481d7fffffff"
    center: GeoCoord  # 中心点大地坐标（alt 已由 DEM 填充）
    ecef: ECEFCoord   # 中心点 ECEF 坐标（米）
```

#### `GridCollection`
覆盖分析区域的全部网格集合（模块一主输出之一）。

```python
@dataclass
class GridCollection:
    cells: List[GridCell]
    h3_resolution: int      # H3 分辨率等级（0-15）
    region_name: str        # 区域标签
    total_count: int        # 自动计算（= len(cells)）

    # 便捷方法
    def get_ecef_matrix(self) -> np.ndarray   # (N, 3) ECEF 矩阵
    def get_geo_matrix(self) -> np.ndarray    # (N, 3) [lat, lon, alt] 矩阵
    def get_h3_index_list(self) -> List[str]  # H3 索引列表
    def cell_by_index(self, h3_index) -> Optional[GridCell]
```

#### `SatelliteState`
卫星在单一时刻的状态快照。

```python
@dataclass
class SatelliteState:
    timestamp: datetime   # UTC 时刻
    ecef: ECEFCoord       # ECEF 位置（米）
    ecef_vel: ECEFCoord   # ECEF 速度（米/秒）

    def altitude_km(self) -> float  # 轨道高度 = radius_m/1000 - 6371
```

#### `EphemerisSeries`
单颗卫星的星历时间序列（模块一主输出之二）。

```python
@dataclass
class EphemerisSeries:
    satellite_id: str         # 卫星标识（TLE 名称行 strip 后）
    tle_name: str             # 原始 TLE 名称行
    tle_line1: str            # TLE 第一行
    tle_line2: str            # TLE 第二行
    states: List[SatelliteState]  # 按时间升序排列

    def get_position_matrix(self) -> np.ndarray  # (T, 3) ECEF 位置
    def get_timestamps(self) -> List[datetime]
```

### 6.3 模块二输出类型

#### `VisibilityEvent`
经三级过滤后的单次连续可视窗口（网格 ↔ 卫星对）。

```python
@dataclass
class VisibilityEvent:
    grid_id: str              # H3 网格索引
    satellite_id: str         # 卫星标识
    entry_time: datetime      # 窗口进入时刻（UTC）
    exit_time: datetime       # 窗口退出时刻（UTC）
    timestamps: List[datetime]      # 窗口内各时间步
    distances_km: List[float]       # 对应各时间步的斜距（千米）
    elevations_deg: List[float]     # 对应各时间步的仰角（度）

    def duration_seconds(self) -> float   # 窗口时长（秒）
    def avg_elevation_deg(self) -> float  # 平均仰角
    def min_distance_km(self) -> float    # 最近距离
```

#### `VisibleEvents`
模块二全量输出：所有网格-卫星对的可视事件列表。

```python
@dataclass
class VisibleEvents:
    events: List[VisibilityEvent]
    min_elevation_deg: float   # 使用的仰角阈值
    timestep_seconds: float    # 计算步长
```

### 6.4 模块三输入与输出类型

#### `LinkBudgetParams`
射频链路参数配置（输入模块三的参数字典）。

```python
@dataclass
class LinkBudgetParams:
    p_tx_dbw: float                    # 发射功率（dBW）
    g_tx_dbi: float                    # 发射天线增益（dBi）
    g_rx_dbi: float                    # 接收天线增益（dBi）
    frequency_hz: float                # 载波频率（Hz）
    system_noise_temp_k: float = 290.0 # 系统噪声温度（K）
    atm_loss_db: float = 0.3           # 大气综合损耗（dB）

    def wavelength_m(self) -> float    # 载波波长（米）
```

#### `CommWindow`
经链路预算校验后的单个有效通信窗口。

```python
@dataclass
class CommWindow:
    grid_id: str
    satellite_id: str
    start_time: datetime
    end_time: datetime
    avg_prx_dbw: float       # 平均接收功率（dBW）
    min_prx_dbw: float       # 最低接收功率（dBW）
    avg_distance_km: float   # 平均斜距（千米）
    link_margin_db: float    # 链路余量（dB） = min_prx - 门限

    def duration_seconds(self) -> float
```

#### `ValidCommWindows`
模块三全量输出。

```python
@dataclass
class ValidCommWindows:
    windows: List[CommWindow]
    link_params: LinkBudgetParams
    rx_threshold_dbw: float  # 解调门限（dBW）
```

### 6.5 模块四输出类型

#### `GridCoverageStats`
单个 H3 网格的覆盖性能统计。

```python
@dataclass
class GridCoverageStats:
    h3_index: str
    has_ground_network: bool
    satellite_coverage_ratio: float   # 卫星覆盖占比 [0, 1]
    ground_coverage_ratio: float      # 地面覆盖（0.0 或 1.0）
    combined_coverage_ratio: float    # OR 融合后综合覆盖 [0, 1]
    max_gap_seconds: float            # 最大连续中断（秒）
    total_satellite_windows: int      # 卫星通信窗口总数
```

#### `ProvinceReport`
全省级综合覆盖性能报表（模块四最终输出）。

```python
@dataclass
class ProvinceReport:
    region_name: str
    analysis_start: datetime
    analysis_end: datetime
    h3_resolution: int
    total_cells: int
    avg_combined_coverage_ratio: float
    min_combined_coverage_ratio: float
    p25_coverage_ratio: float          # 25th 百分位覆盖率
    p75_coverage_ratio: float          # 75th 百分位覆盖率
    cells_above_90pct_coverage: int    # 覆盖率 ≥ 90% 的网格数
    cells_no_coverage: int             # 零覆盖网格数
    avg_max_gap_hours: float           # 平均最大中断时长（小时）
    worst_max_gap_hours: float         # 最差最大中断时长（小时）
    grid_stats: List[GridCoverageStats]

    def to_summary_dict(self) -> Dict  # 精简 JSON 摘要（不含明细）
```

---

## 7. 模块一：区域网格化与轨道推演（module1_scenario.py）

**类名**：`ScenarioOrbitEngine`
**职责**：将区域 GeoJSON 转换为 H3 六边形网格，为每个网格采样 DEM 高程，并利用 SGP4 算法推演卫星星历。

### 7.1 初始化

```python
engine = ScenarioOrbitEngine(h3_resolution=5)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `h3_resolution` | int | H3 分辨率等级（0-15），建议：4=超粗, 5=省级, 6=较细, 7=精细 |

### 7.2 主接口

```python
grid_collection, ephemeris_list = engine.run(
    region_geojson=geojson_dict,     # 区域 GeoJSON 字典
    dem_source=dem_path_or_dict,     # DEM 文件路径（str）或内存字典（dict）
    satellite_tle_list=[             # [(name, line1, line2), ...]
        ("SAT-1", tle_line1, tle_line2),
        ...
    ],
    start_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
    end_time=datetime(2025, 1, 1, 6, tzinfo=timezone.utc),
    timestep_seconds=600.0,          # 时间步长（秒）
    region_name="黑龙江省",
)
```

### 7.3 内部流水线

```
Step 1: generate_h3_grid(geojson)
        → 调用 h3.geo_to_cells(geometry, resolution)
        → 兼容 h3-py v3 (polyfill_geojson) 和 v4 (geo_to_cells) API

Step 2: sample_elevations(h3_indices, dem_sampler)
        → 批量获取 H3 单元中心 (lat, lon)
        → 调用 DEMSampler.sample_batch() 双线性插值采样高程

Step 3: geodetic_to_ecef_batch(lats, lons, elevations)
        → WGS-84 大地坐标 → ECEF（向量化，比逐点快 30×）

Step 4: propagate_satellites(tle_list, start, end, timestep)
        → Satrec.twoline2rv(line1, line2) 解析 TLE
        → sgp4(jd, fr) 逐时间步推演，输出 TEME 坐标（km）
        → teme_to_ecef() 旋转至 ECEF 并转换为米
```

### 7.4 关键工具函数

#### `geodetic_to_ecef(lat, lon, alt) → ECEFCoord`
WGS-84 大地坐标到 ECEF 的精确转换（卯酉圈半径公式）：
```
N = a / sqrt(1 - e² sin²φ)
x = (N + h) cos φ cos λ
y = (N + h) cos φ sin λ
z = (N(1 - e²) + h) sin φ
```
其中 a=6,378,137 m（长半轴），e²=0.00669438（第一偏心率平方）。

#### `compute_gast_rad(t) → float`
格林尼治恒星时（GAST）近似计算，使用 IAU 1982 GMST 模型：
```
GMST(秒) = 67310.54841 + (876600h + 8640184.812866)T + 0.093104T² - 6.2×10⁻⁶T³
```
其中 T 为 J2000.0（2000年1月1日 12:00 TT）起的儒略世纪数。精度：< 1 km（工程级），满足 LEO 卫星覆盖分析需求。

#### `teme_to_ecef(pos_teme, vel_teme, t) → (pos_ecef, vel_ecef)`
TEME（真赤道平春分点）到 ECEF 的坐标旋转：
```
P_ecef = Rz(GAST) · P_teme
V_ecef = Rz(GAST) · V_teme - ω_E × P_ecef
```
其中 ω_E = 7.292115×10⁻⁵ rad/s（地球自转角速率）。

### 7.5 DEMSampler 类

```python
class DEMSampler:
    """支持两种数据源：文件型（rasterio）和内存型（dict，用于测试）"""
```

**初始化方式**：
```python
# 方式 1：文件型（真实 SRTM GeoTIFF）
sampler = DEMSampler("/path/to/dem.tif")

# 方式 2：内存字典（测试或合成 DEM）
sampler = DEMSampler({
    "data":      np.array(...),   # (rows, cols) 高程矩阵（米）
    "transform": affine_obj,       # 仿射变换（.a, .e, .c, .f 属性）
    "bounds":    (lon_min, lat_min, lon_max, lat_max),
    "nodata":    -9999.0,
})
```

**采样方法**：内存模式使用双线性插值；文件模式使用 `rasterio.Dataset.sample()`。

### 7.6 H3 分辨率与网格密度

| 分辨率 | 单格面积 (km²) | 黑龙江省网格数 | 适用场景 |
|--------|--------------|--------------|---------|
| 4 | 1,770 | ~270 | 超粗略，快速原型 |
| 5 | 252 | ~2,176 | **省级评估（推荐）** |
| 6 | 36 | ~15,000 | 市级精度 |
| 7 | 5.2 | ~105,000 | 县级精度，耗时约 10 分钟 |

---

## 8. 模块二：三级可视窗过滤引擎（module2_visibility.py）

**类名**：`TrueVisibilityEngine`
**职责**：对每个（网格, 卫星, 时刻）三元组，判断是否物理上真实可视。三级级联过滤，每级比上级更精确但更耗时。

### 8.1 初始化

```python
engine = TrueVisibilityEngine(
    min_elevation_deg=15.0,      # 最小仰角阈值（度）
    level1_margin_deg=3.0,       # Level 1 额外余量（使粗筛比精筛更宽松）
    terrain_max_range_km=600.0,  # Level 3 地形追踪最大水平范围
    terrain_step_count=200,      # Level 3 射线最大采样步数
    enable_terrain_check=True,   # 是否启用 Level 3（False 可跳过，加速约 3×）
)
```

### 8.2 主接口

```python
visible_events = engine.run(
    grid_collection=gc,
    ephemeris_list=eph_list,
    dem_source=dem_path_or_dict,
    timestep_seconds=600.0,
)
```

### 8.3 三级过滤详细说明

#### Level 1：波束多边形粗筛（O(N) 向量化）

**原理**：计算卫星星下点与每个网格点之间的地球中心角，若超过最大值则该网格肯定不可见。

**算法**：
```
1. 计算最大地心角 ρ_max：
   sin(η) = (R_e / r_sat) · cos(el_min - margin)
   ρ_max = 90° - el_min - η

2. 向量化比较：
   cos(地心角) = hat(P_sat) · hat(P_grid)
   通过条件：cos(地心角) ≥ cos(ρ_max)
```

典型效果：过滤掉 60%-90% 的网格，大幅减少 Level 2 的计算量。

#### Level 2：几何仰角精筛

**原理**：在 ECEF 坐标系中精确计算仰角，使用地心法线作为"上方向"（近似，误差 < 0.2°）。

**算法**：
```
LOS = P_sat - P_grid                      （视线向量）
Up  = P_grid / |P_grid|                   （地心法线，近似为椭球法线）
el  = arcsin( dot(hat(LOS), Up) )
通过条件：el ≥ min_elevation_deg
```

#### Level 3：Bresenham DEM 地形遮挡校验

**原理**：从网格中心向卫星星下点方向作射线，沿途检查 DEM 高程是否超过射线高度。

**算法步骤**：
```
1. 将网格中心和卫星星下点转换为 DEM 像素坐标
2. Bresenham 直线算法：枚举路径上所有像素
3. 对每个像素：
   a. 按像素位置线性插值计算射线当前预期高度 h_ray
   b. 读取 DEM 高程 h_terrain
   c. 若 h_terrain > h_ray + 10m（容差）→ 被遮挡 → False
4. 全部通过 → 视线清晰 → True
```

**性能说明**：Level 3 是最耗时的步骤。对于黑龙江省（地形相对平坦），绝大多数射线会通过，实际过滤量较少。可通过 `--no-terrain` 参数跳过（加速约 3-5 倍，对平原地区结果影响较小）。

### 8.4 可视事件聚合逻辑

对每个（网格, 卫星）对，将分散的"可视时刻"合并为连续窗口：

```python
# 相邻两个可视时刻的时间间隔 > 1.5 × timestep_seconds → 视为窗口间断
if dt > timestep_seconds * 1.5:
    # 结束当前窗口，开始新窗口
```

---

## 9. 模块三：星地链路预算引擎（module3_link_budget.py）

**类名**：`LinkBudgetEngine`
**职责**：对每个可视窗口计算接收功率，判断是否满足解调门限，输出有效通信窗口。

### 9.1 初始化

```python
engine = LinkBudgetEngine(rx_threshold_dbw=-130.0)
```

### 9.2 主接口

```python
valid_windows = engine.run(
    visible_events=vis_events,    # 来自模块二
    link_params=LinkBudgetParams(
        p_tx_dbw=10.0,           # 发射功率 10 dBW（10 W）
        g_tx_dbi=30.0,           # 发射天线增益 30 dBi（高增益定向天线）
        g_rx_dbi=5.0,            # 接收天线增益 5 dBi（全向天线）
        frequency_hz=1.575e9,    # GPS L1 频点 1575.42 MHz
    ),
)
```

### 9.3 链路预算方程

**自由空间路径损耗（FSPL）**：
```
FSPL(dB) = 20·log₁₀(d_m) + 20·log₁₀(f_Hz) + 20·log₁₀(4π/c)
         = 20·log₁₀(d_m) + 20·log₁₀(f_Hz) - 147.55
```
其中 d_m 为斜距（米），f_Hz 为频率（Hz），c = 3×10⁸ m/s。

**接收功率**：
```
P_rx(dBW) = P_tx + G_tx + G_rx - FSPL - L_atm
```

**链路余量与判决**：
```
链路余量(dB) = min(P_rx) - rx_threshold_dbw
余量 ≥ 0  →  输出 CommWindow（有效通信窗口）
余量 < 0  →  丢弃（链路预算不满足）
```

### 9.4 典型参数示例与临界距离

使用默认参数（L 波段）：

| 参数 | 数值 |
|------|------|
| 发射功率 P_tx | 10 dBW（10 W） |
| 发射增益 G_tx | 30 dBi |
| 接收增益 G_rx | 5 dBi |
| 频率 f | 1575.42 MHz（L1） |
| 大气损耗 L_atm | 0.3 dB |
| 解调门限 | -130 dBW |
| **临界最远通信距离** | **约 8,230 km** |

LEO 卫星（780 km 轨道高度）的典型最远斜距约 2,500 km（仰角 5°），远小于 8,230 km，因此几乎所有可视窗口均满足链路预算。

### 9.5 工具函数

```python
# 单独使用 FSPL 计算
fspl = compute_fspl_db(distance_km=1000, frequency_hz=1.575e9)
# → 约 188 dB

# 单独使用接收功率计算
prx = compute_prx_dbw(distance_km=1000, params=link_params)
# → P_tx + G_tx + G_rx - FSPL - L_atm
```

---

## 10. 模块四：时空融合评估引擎（module4_assessment.py）

**类名**：`AssessmentEngine`
**职责**：将有效通信窗口映射到离散时间槽，融合卫星与地面覆盖，计算覆盖率和中断统计。

### 10.1 初始化

```python
engine = AssessmentEngine(timestep_seconds=600.0)
```

### 10.2 主接口

```python
report = engine.run(
    valid_windows=vcw,              # 来自模块三
    grid_collection=gc,             # 来自模块一
    ground_coverage={               # 各网格地面覆盖情况
        "851481d7fffffff": True,    # 该网格有地面基站
        "851412..fffffff": False,   # 该网格无地面基站
        # 未出现的 h3_index 默认为 False
    },
    analysis_start=datetime(2025, 1, 1, tzinfo=timezone.utc),
    analysis_end=datetime(2025, 1, 1, 6, tzinfo=timezone.utc),
)
```

### 10.3 时间离散化算法

**时间槽总数计算**：
```python
n_slots = floor(total_seconds / dt) + 1  # 含起止两端
```

**窗口到时间槽的映射**（O(W) 效率，避免逐槽遍历）：
```python
i_start = floor((win.start_time - analysis_start) / dt)
i_end   = floor((win.end_time   - analysis_start) / dt)
sat_covered[i_start : i_end + 1] = True  # 批量赋值
```

### 10.4 覆盖融合逻辑

```python
# 综合覆盖 = 卫星覆盖 OR 地面覆盖
if has_ground:
    combined = np.ones(n_slots, dtype=bool)   # 地面全时覆盖
else:
    combined = sat_covered.copy()              # 仅卫星覆盖

# 覆盖率
sat_ratio      = sum(sat_covered)   / n_slots
ground_ratio   = 1.0 if has_ground else 0.0
combined_ratio = sum(combined)      / n_slots
```

### 10.5 最大中断计算

```python
# 遍历综合覆盖时间线，找最长连续 False 段
max_gap_steps = 0
current_gap = 0
for covered in combined:
    if not covered:
        current_gap += 1
        max_gap_steps = max(max_gap_steps, current_gap)
    else:
        current_gap = 0

max_gap_seconds = max_gap_steps * timestep_seconds
```

### 10.6 全省统计汇总

```python
combined_ratios = np.array([s.combined_coverage_ratio for s in grid_stats])
# 统计指标：mean, min, percentile(25), percentile(75)
# cells_above_90pct = sum(ratios >= 0.9)
# cells_no_coverage = sum(ratios == 0.0)
```

---

## 11. 模块五：CZML 3D 可视化（module5_visualization.py）

**类名**：`CZMLGenerator`
**职责**：生成 Cesium 兼容的 CZML（Cesium Language）格式文件，用于 3D 动态仿真可视化。

### 11.1 初始化

```python
generator = CZMLGenerator()
```

### 11.2 主接口

```python
czml_data = generator.generate_scene(
    ephemeris_list=eph_list,        # 来自模块一
    grid_collection=gc,              # 来自模块一
    visible_events=vis_events,       # 来自模块二（可选）
    valid_windows=vcw,               # 来自模块三（可选）
    start_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
    end_time=datetime(2025, 1, 1, 6, tzinfo=timezone.utc),
)

# 保存为 JSON 文件
import json
with open("scene.czml", "w") as f:
    json.dump(czml_data, f)
```

### 11.3 CZML 场景元素

生成的 CZML 包含以下元素：

1. **文档头**：定义时钟范围和场景元数据
2. **卫星实体**：每颗卫星的轨迹、位置、标签
3. **目标区域**：GeoJSON 多边形的 3D 渲染
4. **覆盖指示器**：网格覆盖状态的动态可视化（可选）

### 11.4 前端渲染

使用 [web/index.html](web/index.html) 加载 CZML 文件：

```bash
# 启动本地服务器
python -m http.server 8000

# 浏览器访问
# http://localhost:8000/web/index.html
```

**初始视角**：黑龙江省上空（47.8°N, 127.5°E，高度 3000 km）

### 11.5 CZML 数据结构示例

```json
[
  {
    "id": "document",
    "name": "Satellite Coverage Simulation",
    "version": "1.0",
    "clock": {
      "interval": "2025-01-01T00:00:00Z/2025-01-01T06:00:00Z",
      "currentTime": "2025-01-01T00:00:00Z",
      "multiplier": 60
    }
  },
  {
    "id": "Satellite/SAT-1",
    "name": "SAT-1",
    "availability": "2025-01-01T00:00:00Z/2025-01-01T06:00:00Z",
    "position": {
      "epoch": "2025-01-01T00:00:00Z",
      "cartesian": [0, x1, y1, z1, 600, x2, y2, z2, ...]
    },
    "billboard": {
      "image": "data:image/png;base64,...",
      "scale": 1.5
    },
    "label": {
      "text": "SAT-1",
      "font": "12pt sans-serif",
      "fillColor": {"rgba": [255, 255, 0, 255]}
    },
    "path": {
      "material": {"solidColor": {"color": {"rgba": [255, 255, 0, 128]}}},
      "width": 2,
      "leadTime": 3600,
      "trailTime": 3600
    }
  }
]
```

---

## 12. 主入口脚本（main.py）

### 11.1 功能概述

`main.py` 是命令行级别的串联入口，负责：
1. 解析命令行参数（argparse）
2. 加载 GeoJSON、TLE、DEM 数据
3. 顺序调用四个模块
4. 在终端打印格式化报告
5. 可选保存 JSON 报告

### 11.2 调用方式

```bash
# 最简调用（使用合成 DEM）
python main.py --geojson data/heilongjiang.json --tle data/iridium.txt

# 完整参数调用
python main.py \
  --geojson data/heilongjiang.json \
  --dem     data/dem_heilongjiang.tif \    # 可选：真实 SRTM DEM
  --tle     data/iridium.txt \
  --start   2025-01-01T00:00:00 \
  --end     2025-01-01T12:00:00 \
  --resolution 5 \
  --timestep 600 \
  --min-elevation 10.0 \
  --rx-threshold -130.0 \
  --p-tx 10.0 \
  --g-tx 30.0 \
  --g-rx 5.0 \
  --frequency 1575420000 \
  --ground-coverage-ratio 0.3 \
  --ground-coverage-seed 42 \
  --max-sats 30 \
  --no-terrain \
  --output results/report.json \
  --log-level INFO \
  --region-name "黑龙江省"
```

### 11.3 关键辅助函数

#### `load_tle(path, max_sats)` — TLE 文件解析

支持标准 3-line 格式：
```
IRIDIUM 100
1 41917U 17003A   25001.50000000  .00000010  00000-0  19000-4 0  9994
2 41917  86.3960 180.1234 0001234  90.1234 270.0000 14.34216789123456
```

逻辑：
1. 按行过滤空行
2. 检测是否为 `1 ` 开头（TLE 数据行）
3. 若前置名称行不以 `1 ` 或 `2 ` 开头则视为名称行（3-line 格式）
4. 否则补填 `NONAME_n`（2-line 格式）

#### `build_synthetic_dem(bounds)` — 合成 DEM 生成

当 `--dem` 未指定时自动调用，基于高斯叠加地形模型构建：

```python
# 地形分量（示意）
mountain_ne = 900 * exp(-((lat-49.0)/2.0)² - ((lon-128.5)/2.5)²)  # 小兴安岭
mountain_nw = 1100 * exp(-((lat-51.5)/3.0)² - ((lon-123.5)/3.0)²) # 大兴安岭
mountain_se = 800 * exp(-((lat-45.0)/1.5)² - ((lon-128.0)/2.0)²)  # 张广才岭
plain_west  = 150 * exp(-...)  # 松嫩平原（低地）
plain_east  = 80  * exp(-...)  # 三江平原（低地）

elevation = 100 + mountain_ne + mountain_nw + mountain_se
          - plain_west*0.5 - plain_east*0.5 + gaussian_noise(0, 20)
```

分辨率：5 弧分（约 9 km），黑龙江省范围内约 134×179 个格点。

#### `build_ground_coverage(grid_collection, ratio, seed)` — 地面覆盖分配

使用带地理偏置的随机分配（哈尔滨附近覆盖概率更高）：

```python
lat_bias = max(0, (52 - lat) / 10)          # 偏南部权重更高
lon_bias = max(0, 1 - |lon - 126.5| / 8)    # 偏哈尔滨权重更高
p = ratio * (0.4 + 0.6 * min(1, lat_bias * lon_bias))
has_ground = random() < p
```

---

## 13. 千帆星座 TLE 生成

**脚本**：`scripts/generate_qianfan_tle.py`
**功能**：生成千帆（Qianfan）卫星星座的 TLE 文件，用于覆盖分析。

### 13.1 星座配置

| 参数 | 数值 |
|------|------|
| 卫星总数 | 108 颗 |
| 轨道面数 | 12 个 |
| 每面卫星数 | 9 颗 |
| 轨道高度 | 1100 km |
| 轨道倾角 | 89° |
| 轨道面间隔 | 30°（RAAN） |
| 星间相位 | 40°（平近点角） |

### 13.2 使用方法

```bash
# 生成 TLE 文件
python scripts/generate_qianfan_tle.py

# 输出：data/qianfan_108.txt
```

### 13.3 TLE 格式

生成的 TLE 使用标准 3-line 格式：

```
QIANFAN-001
1 90001U 24001A   26001.00000000  .00000100  00000-0  10000-3 0  9990
2 90001  89.0000   0.0000 0001000   0.0000   0.0000 14.50000000    01
QIANFAN-002
1 90002U 24001B   26001.00000000  .00000100  00000-0  10000-3 0  9997
2 90002  89.0000   0.0000 0001000   0.0000  40.0000 14.50000000    08
...
```

### 13.4 与 main.py 集成

```bash
python main.py \
  --geojson data/heilongjiang.json \
  --tle data/qianfan_108.txt \
  --start 2025-01-01T00:00:00 \
  --end 2025-01-01T12:00:00
```

---

## 14. 真实气象数据集成

**功能**：通过 OpenWeatherMap API 获取网格级真实气象数据，用于精确计算大气衰减和雨衰。

### 14.1 气象参数

| 参数 | 用途 |
|------|------|
| 温度（K） | ITU-R P.676 气体衰减计算 |
| 湿度（%） | 水汽密度计算 |
| 气压（hPa） | 大气密度计算 |
| 降雨率（mm/h） | ITU-R P.838 雨衰计算 |

### 14.2 API 配置

```bash
# 设置环境变量
export OPENWEATHER_API_KEY="your_api_key_here"

# 或在命令行传递
python main.py \
  --geojson data/heilongjiang.json \
  --tle data/qianfan_108.txt \
  --weather-api-key "your_api_key_here"
```

### 14.3 缓存机制

- **网格分辨率**：0.5° × 0.5°（约 55 km）
- **缓存时长**：默认 3600 秒（1 小时）
- **缓存文件**：`weather_cache.json`（自动生成）

### 14.4 ITU-R 衰减模型

#### P.676 气体衰减

```python
# 氧气衰减（dB/km）
γ_O2 = f(frequency, pressure, temperature, humidity)

# 水汽衰减（dB/km）
γ_H2O = f(frequency, water_vapor_density)

# 总气体衰减
A_gas = (γ_O2 + γ_H2O) × path_length_km
```

#### P.838 雨衰

```python
# 比衰减系数
k, α = f(frequency, polarization)

# 雨衰（dB）
A_rain = k × R^α × path_length_km × reduction_factor
```

其中 R 为降雨率（mm/h）。

### 14.5 使用示例

```bash
# Windows
run_with_weather.bat

# Linux/macOS
export OPENWEATHER_API_KEY="your_key"
python main.py \
  --geojson data/heilongjiang.json \
  --tle data/qianfan_108.txt \
  --weather-api-key $OPENWEATHER_API_KEY \
  --frequency 1500000000 \
  --output results/report_with_weather.json
```

### 14.6 API 限制

- **免费版**：60 次/分钟，1000 次/天
- **缓存策略**：相同网格 1 小时内复用数据
- **降级处理**：API 失败时使用标准大气模型（0.3 dB 固定损耗）

---

## 15. 数据格式详解

### 12.1 功能概述

`scripts/download_data.py` 自动从公开源下载三类数据，支持多源容错（主源失败自动切换备用源）。

### 12.2 调用方式

```bash
# 完整下载（含 SRTM DEM，约 5-30 分钟）
python scripts/download_data.py

# 跳过 DEM（仅 GeoJSON + TLE，约 10 秒）
python scripts/download_data.py --skip-dem

# 选择 GPS 卫星 TLE
python scripts/download_data.py --skip-dem --tle-source gps

# 限制 TLE 中的卫星数量
python scripts/download_data.py --skip-dem --max-sats 20

# 指定输出目录
python scripts/download_data.py --output-dir /path/to/data
```

### 12.3 GeoJSON 下载来源（优先级顺序）

| 优先级 | 来源 | URL |
|--------|------|-----|
| 1 | 阿里云 DataV（含市县边界）| `https://geo.datav.aliyun.com/areas_v3/bound/230000_full.json` |
| 2 | 阿里云 DataV（仅省界）| `https://geo.datav.aliyun.com/areas_v3/bound/230000.json` |
| 3 | GitHub 备用镜像 | `https://raw.githubusercontent.com/longwosion/geojson-map-china/...` |

### 12.4 SRTM DEM 下载逻辑

黑龙江省覆盖 12 个 CGIAR-CSI 5°×5° 分块（第 61-64 列，第 8-10 行）：

```
分块命名：srtm_{col:02d}_{row:02d}
下载 URL：https://srtm.csi.cgiar.org/wp-content/.../srtm_{col}_{row}.zip
```

下载完成后使用 `rasterio.merge.merge()` 合并为单文件 GeoTIFF。若 CGIAR 服务不可用，回退到合成 DEM 模式。

### 12.5 TLE 下载来源

| `--tle-source` | 星座 | 卫星数量 | Celestrak URL |
|---------------|------|---------|---------------|
| `iridium` | Iridium NEXT（推荐）| ~66 | `pub/TLE/iridium-NEXT.txt` |
| `gps` | GPS 工作卫星 | ~32 | `pub/TLE/gps-ops.txt` |
| `globalstar` | Globalstar | ~32 | `pub/TLE/globalstar.txt` |
| `active` | 全部在轨卫星 | ~6000 | `pub/TLE/active.txt` |

> **备用源**：若 Celestrak 返回 403，脚本自动切换至 **SatNOGS API** (`https://db.satnogs.org/api/tle/`)，从中筛选高倾角（≥50°）LEO 卫星，确保黑龙江省（高纬度地区）有足够覆盖。

---

## 13. 数据格式详解

### 13.1 GeoJSON 格式

**支持的几何类型**（自动识别）：

```json
// 1. 裸 Geometry（Polygon）
{"type": "Polygon", "coordinates": [[[121.0, 43.0], ...]]}

// 2. Feature 包装
{"type": "Feature", "geometry": {"type": "Polygon", ...}, "properties": {...}}

// 3. FeatureCollection（推荐，阿里云数据格式）
{"type": "FeatureCollection", "features": [{"type": "Feature", ...}]}

// 4. MultiPolygon（包含飞地或岛屿时）
{"type": "MultiPolygon", "coordinates": [[[[...]]]] }
```

**坐标格式**：`[经度, 纬度]`（GeoJSON 标准，即 [lon, lat]）

**注意**：H3 `geo_to_cells` 接受 GeoJSON 字典，内部自动处理坐标系转换。

### 13.2 TLE 格式

标准 NORAD 两行轨道元素格式：

```
IRIDIUM 116
1 43072U 17083C   26081.21364711  .00000171  00000-0  54106-4 0  9996
2 43072  86.4027 358.3532 0002291  91.4757 268.6701 14.34218955431708
```

| 行 | 字段说明 |
|----|---------|
| 0 行（名称行）| 卫星名称，最多 24 字符 |
| 1 行第 1-7 字符 | `1 ` + NORAD 编号（5 位）+ 分类（1 字符）|
| 1 行第 9-16 字符 | 国际代号（发射年 + 次序 + 卫星片段）|
| 1 行第 18-32 字符 | TLE 历元（年份后两位 + 年积日.日分数）|
| 1 行第 34-43 字符 | 平均运动一阶导数（rev/day²）/ 2 |
| 2 行第 9-16 字符 | 轨道倾角（度）|
| 2 行第 17-25 字符 | 升交点赤经 RAAN（度）|
| 2 行第 26-33 字符 | 轨道偏心率（无小数点，隐含前导 0.）|
| 2 行第 43-51 字符 | 平近点角（度）|
| 2 行第 52-63 字符 | 平均运动（rev/day，约 14.3 对应 780km LEO）|
| 每行第 69 字符 | 校验和（0-9，前 68 字符按规则求和取模）|

### 13.3 DEM GeoTIFF 格式

| 参数 | 要求 |
|------|------|
| 格式 | GeoTIFF（.tif / .tiff） |
| 坐标系 | WGS-84（EPSG:4326） |
| 像素分辨率 | 推荐 90m（SRTM3），可接受 30m-1km |
| 高程单位 | 米（m），相对 WGS-84 椭球面 |
| NoData 值 | -32768 或 -9999（rasterio 自动读取）|
| 空间范围 | 须完整覆盖目标区域（黑龙江：121-135°E, 43-54°N）|

---

## 16. 命令行参数完整参考

### main.py 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--geojson` | str | **必填** | GeoJSON 文件路径 |
| `--tle` | str | **必填** | TLE 文件路径 |
| `--dem` | str | None | DEM 文件路径（不填则使用合成 DEM）|
| `--start` | str | `2025-01-01T00:00:00` | 仿真起始时刻（UTC，ISO 格式）|
| `--end` | str | `2025-01-01T06:00:00` | 仿真结束时刻（UTC）|
| `--timestep` | float | 600.0 | 时间步长（秒）|
| `--resolution` | int | 5 | H3 分辨率（4-7 推荐）|
| `--min-elevation` | float | 15.0 | 最小仰角阈值（度）|
| `--rx-threshold` | float | -130.0 | 解调门限接收功率（dBW）|
| `--p-tx` | float | 10.0 | 发射功率（dBW）|
| `--g-tx` | float | 30.0 | 发射天线增益（dBi）|
| `--g-rx` | float | 8.0 | 接收天线增益（dBi）|
| `--frequency` | float | 1.5e9 | 载波频率（Hz，推荐 L 波段 1.0-2.0 GHz）|
| `--snr-threshold` | float | 5.0 | SNR 门限（dB）|
| `--weather-api-key` | str | None | OpenWeatherMap API 密钥（启用真实气象数据）|
| `--weather-cache-ttl` | int | 3600 | 气象数据缓存有效期（秒）|
| `--ground-coverage-ratio` | float | 0.3 | 地面基站覆盖比例（0-1）|
| `--ground-coverage-seed` | int | 42 | 地面覆盖随机种子 |
| `--max-sats` | int | None | 最多使用的卫星数（None = 全部）|
| `--no-terrain` | flag | False | 禁用地形遮挡校验（Level 3），加速约 3-5×|
| `--output` | str | None | 报告 JSON 输出路径（None = 仅打印摘要）|
| `--czml-output` | str | None | CZML 场景文件输出路径（用于 Cesium 可视化）|
| `--log-level` | str | INFO | 日志级别（DEBUG/INFO/WARNING/ERROR）|
| `--region-name` | str | "黑龙江省" | 区域标签 |

### download_data.py 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--output-dir` | str | `data/` | 数据输出目录 |
| `--skip-dem` | flag | False | 跳过 SRTM DEM 下载 |
| `--tle-source` | str | `iridium` | TLE 数据源（iridium/gps/globalstar/active）|
| `--max-sats` | int | None | TLE 中保留的最大卫星数 |
| `--timeout` | int | 60 | HTTP 请求超时（秒）|

---

## 15. 输出报告格式

### 15.1 终端摘要输出

运行 `main.py` 后自动打印，包含参数、覆盖统计、连续性统计三个部分（见第 2.2 节示例）。

### 15.2 JSON 报告格式（`--output` 参数）

```json
{
  "region": "黑龙江省",
  "period": {
    "start_utc": "2025-01-01T00:00:00+00:00",
    "end_utc":   "2025-01-01T06:00:00+00:00",
    "duration_hours": 6.0
  },
  "grid": {
    "h3_resolution": 5,
    "total_cells": 2176
  },
  "coverage": {
    "avg_ratio": 0.4947,           // 全省平均综合覆盖率
    "min_ratio": 0.3243,           // 最低单格覆盖率
    "p25_ratio": 0.3784,           // 25th 百分位
    "p75_ratio": 0.4595,           // 75th 百分位
    "cells_above_90pct": 346,      // 覆盖率 ≥ 90% 的网格数
    "cells_no_coverage": 0         // 零覆盖网格数
  },
  "continuity": {
    "avg_max_gap_hours": 0.637,    // 全省平均最大中断（小时）
    "worst_max_gap_hours": 1.333   // 全省最差最大中断（小时）
  },
  "grid_details": [
    {
      "h3_index": "851481d7fffffff",   // H3 网格索引
      "has_ground": false,             // 是否有地面基站
      "sat_coverage": 0.4865,          // 卫星覆盖率
      "ground_coverage": 0.0,          // 地面覆盖率
      "combined_coverage": 0.4865,     // 综合覆盖率
      "max_gap_hours": 0.5,            // 最大中断时长（小时）
      "sat_windows": 20                // 卫星通信窗口总数
    },
    // ... 共 2176 条
  ]
}
```

### 15.3 利用 JSON 报告进行二次分析

```python
import json
import pandas as pd

with open("results/report.json") as f:
    r = json.load(f)

# 转换为 DataFrame 便于分析
df = pd.DataFrame(r["grid_details"])

# 找出覆盖率最差的 10 个网格
worst = df.nsmallest(10, "combined_coverage")[["h3_index", "combined_coverage", "max_gap_hours"]]
print(worst)

# 统计分布
print(df["combined_coverage"].describe())
print(f"零覆盖网格：{(df['combined_coverage'] == 0).sum()}")
print(f"90%+覆盖网格：{(df['combined_coverage'] >= 0.9).sum()}")
```

---

## 16. 核心算法原理

### 16.1 SGP4 卫星轨道推演

SGP4（Simplified General Perturbations-4）是 NORAD 标准的 LEO/MEO 卫星定轨算法，主要摄动项包括：

- **J2 项**：地球扁率引起的轨道进动（最主要）
- **J3、J4 项**：地球引力场高阶项
- **大气阻力**：由 TLE 中的 BSTAR 弹道系数描述
- **太阳辐射压**：在部分实现中包含

**精度**：epoch 后 1-2 天误差 < 1 km；超过 2 周误差可达数十 km。建议使用更新日期在仿真时段前 7 天内的 TLE 数据。

**接口**（本项目使用 sgp4 v2.x API）：
```python
from sgp4.api import Satrec, jday
sat = Satrec.twoline2rv(line1, line2)
e, pos_km, vel_km_s = sat.sgp4(jd, fr)  # pos/vel 在 TEME 坐标系（千米）
```

### 16.2 坐标系转换链

```
TLE 历元
   │
   ▼ SGP4 轨道推演
TEME 坐标系（True Equator Mean Equinox）
   │
   ▼ Rz(GAST) 旋转
ECEF 坐标系（Earth-Centered Earth-Fixed）
   │
   ▼ WGS-84 椭球公式（Bowring 迭代法）
大地坐标（lat, lon, alt）
   │
   ▼ 双线性插值
DEM 像素坐标
```

### 16.3 H3 空间索引体系

H3 使用以下规则将地球表面划分为六边形：

- **多分辨率**：Level 0（122 个格子）到 Level 15（每格约 0.9 m²），每级分辨率提升约 7 倍
- **等面积近似**：同一分辨率下各六边形面积相近（误差 < 5%），适合均匀采样
- **唯一索引**：每个六边形由 64 位整数（通常以十六进制字符串表示）唯一标识
- **层次嵌套**：低分辨率格子可拆分为更细的高分辨率格子

本项目使用 h3-py v4 API：
```python
import h3
cells = h3.geo_to_cells(geojson_geometry, resolution=5)
lat, lon = h3.cell_to_latlng(h3_index)
```

### 16.4 Friis 传输方程

链路预算基于 Friis 传输方程，原始形式：
```
P_rx = P_tx · G_tx · G_rx · (λ / 4πd)²
```

对数形式（dBW）：
```
P_rx(dBW) = P_tx(dBW) + G_tx(dBi) + G_rx(dBi)
           - [20·log₁₀(d_m) + 20·log₁₀(f_Hz) - 147.55]
           - L_atm(dB)
```

**物理意义**：
- `FSPL = 20·log₁₀(d_m) + 20·log₁₀(f_Hz) - 147.55`：自由空间中电磁波球面发散造成的能量扩散损耗
- 频率越高（波长越短），FSPL 越大，信号衰减越严重
- 距离每增加 10 倍，FSPL 增加 20 dB

---

## 17. 单元测试说明

### 17.1 测试结构

```
tests/
├── test_module1.py  (44 个测试)
│   ├── 坐标转换精度（geodetic_to_ecef, ecef_to_geodetic, 往返误差 < 1e-3 m）
│   ├── GMST/GAST 计算（与参考值比较，精度 < 1 弧秒）
│   ├── DEMSampler 文件型与内存型
│   ├── H3 网格生成（Polygon、MultiPolygon、FeatureCollection）
│   ├── SGP4 推演（Vallado 测试向量，误差 < 100 m）
│   └── 完整 run() 流水线集成测试
│
├── test_module2.py  (84 个测试)
│   ├── 仰角计算精度（已知几何关系验证）
│   ├── 地球中心角计算
│   ├── Bresenham 像素追踪（水平/垂直/斜线方向）
│   ├── 地形遮挡判断（无障碍、有障碍、越界场景）
│   ├── Level 1/2/3 各级过滤掩码
│   └── 可视窗口聚合（连续/间断场景）
│
├── test_module3.py  (56 个测试)
│   ├── FSPL 计算精度（与公式直接计算比较）
│   ├── P_rx 计算（多种距离、频率参数）
│   ├── ITU-R P.676 气体衰减模型
│   ├── ITU-R P.838 雨衰模型
│   ├── 气象数据缓存机制
│   ├── 单事件评估（余量充足 vs. 余量不足）
│   ├── 边界条件（零距离、负距离抛出异常）
│   └── 完整 run() 流水线（过滤统计验证）
│
├── test_module4.py  (53 个测试)
│   ├── 时间槽计算（整除、非整除、单槽）
│   ├── 窗口到时间槽的索引映射
│   ├── 地面覆盖 OR 逻辑
│   ├── 最大中断计算（连续中断、多段中断）
│   ├── 覆盖率百分位统计
│   └── 端到端流水线（Module 1→2→3→4 全链路）
│
└── test_module5.py  (14 个测试)
    ├── CZML 文档头生成
    ├── 卫星实体生成（位置、轨迹、标签）
    ├── 目标区域多边形渲染
    ├── 时间格式转换（datetime → ISO8601）
    └── 完整场景生成流水线
```

### 17.2 运行测试

```bash
# 运行全部 207 个测试
python -m pytest tests/ -v

# 运行特定模块测试
python -m pytest tests/test_module5.py -v

# 生成覆盖率报告
python -m pytest tests/ --cov=src --cov-report=html

# 运行并显示详细失败信息
python -m pytest tests/ -v --tb=short
```

### 17.3 测试设计原则

- **Vallado 测试向量**：SGP4 测试使用 Vallado《轨道力学基础》标准测试数据（epoch 2000-06-28），误差 < 100 m
- **内存型 DEM**：所有 DEM 相关测试使用内存字典，不依赖文件系统
- **可复现性**：所有随机操作使用固定种子（seed=42）
- **边界覆盖**：针对数值边界（零值、负值、越界）显式测试

---

## 18. 已知限制与扩展方向

### 18.1 当前限制

| 类别 | 限制说明 | 影响 |
|------|---------|------|
| **轨道精度** | 使用 IAU 1982 GMST 近似（忽略章动），精度 < 1 km | 对覆盖率统计影响可忽略 |
| **链路模型** | 已实现 ITU-R 气象模型，但需 API 密钥；未考虑多普勒频移 | 无 API 时回退到固定损耗 0.3 dB |
| **地面覆盖** | 随机分配，未使用真实基站位置数据 | 需替换为真实运营商覆盖数据 |
| **天线模型** | 使用全向天线增益，未建模方向图 | 实际指向性天线会影响覆盖边缘 |
| **多路径干扰** | 未考虑城市峡谷、建筑物遮挡 | 城市密集区覆盖率可能偏高 |
| **卫星间干扰** | 未建模同频干扰，仅考虑单星最优链路 | 多卫星密集时实际 SINR 会下降 |

### 18.2 扩展建议

#### 精度提升
- 替换 GMST 近似：使用 `astropy.coordinates` 提供 IAU 2006 完整精度（< 1 m）
- 引入 SGP4 精度延伸：对大椭圆轨道使用 SDP4 算法
- ✅ **已实现**：ITU-R P.676 气体衰减和 P.838 雨衰模型

#### 功能扩展
- **多波束天线**：建模相控阵天线方向图，支持波束切换
- **真实基站数据**：接入运营商 4G/5G 基站 GIS 数据或 GSMA 数据库
- **多频段支持**：同时评估 L/S/Ka 波段
- **动态信道模型**：引入莱斯/瑞利衰落
- ✅ **已实现**：CZML 3D 可视化（Cesium 集成）
- ✅ **已实现**：千帆星座 TLE 生成工具
- ✅ **已实现**：OpenWeatherMap 真实气象数据集成

#### 性能优化
- **并行化**：使用 `multiprocessing` 对多卫星并行计算（Level 1-2 级）
- **GPU 加速**：将 ECEF 批量计算移植至 CuPy/CUDA
- **增量更新**：TLE 更新时只重新推演变化的卫星，复用历史结果
- **稀疏索引**：对大规模（Level 7+）网格使用 `scipy.spatial.KDTree` 加速 Level 1
- ✅ **已实现**：气象数据缓存机制（减少 API 调用）

#### 工程化
- **REST API**：使用 FastAPI 封装为 HTTP 服务
- **任务队列**：使用 Celery + Redis 支持异步长时仿真
- **结果持久化**：将 grid_details 写入 PostGIS 或 GeoParquet
- **CI/CD**：GitHub Actions 自动运行 207 个测试 + 代码覆盖率检查

---

*文档结束。如有问题请参阅各模块源代码中的内联注释，或提交 Issue。*
