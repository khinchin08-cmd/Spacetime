# data/ 目录 — 真实数据获取说明

本目录存放运行星地网络覆盖分析系统所需的三类外部数据：
1. 黑龙江省行政边界 GeoJSON
2. SRTM DEM 高程文件
3. TLE 卫星轨道数据

---

## 1. 黑龙江省 GeoJSON 边界

### 推荐来源

#### 方案 A：阿里云 DataV 地图服务（国内访问快，推荐）
```
URL：https://geo.datav.aliyun.com/areas_v3/bound/230000_full.json
说明：230000 为黑龙江省行政区划代码；_full 后缀表示包含内部市县边界
```

脚本下载：
```bash
curl -o data/heilongjiang.json \
     "https://geo.datav.aliyun.com/areas_v3/bound/230000_full.json"
```

#### 方案 B：GADM 全球行政区划数据库（高精度，国际通用）
```
下载页：https://gadm.org/download_country.html
步骤：选择 China → GeoJSON → Level 1（省级）
文件：gadm41_CHN_1.json（全国所有省份）
过滤：保留 NAME_1 == "Heilongjiang" 的要素
```

#### 方案 C：自动下载脚本（推荐）
```bash
python scripts/download_data.py --skip-dem
```
脚本自动尝试阿里云源，失败时回退至 GitHub 备用源。

### 格式要求

- **格式**：GeoJSON，文件编码 UTF-8
- **几何类型**：`Polygon` 或 `MultiPolygon`（支持 `Feature` / `FeatureCollection` 包装）
- **坐标系**：WGS-84（EPSG:4326），经纬度单位为度
- **坐标顺序**：[经度, 纬度]（GeoJSON 标准，即 [lon, lat]）

### 黑龙江省地理范围参考
- 纬度：43.4°N ~ 53.6°N
- 经度：121.2°E ~ 135.1°E
- 面积：约 47 万 km²

---

## 2. DEM 高程数据（SRTM）

### 什么是 SRTM？
SRTM（Shuttle Radar Topography Mission）是 NASA 2000 年航天飞机雷达测绘任务获取的全球数字高程数据，目前最新版本精度可达 30m（SRTM1/GL1）或 90m（SRTM3/GL3）。

### 推荐来源

#### 方案 A：CGIAR-CSI SRTM 90m（直接下载，推荐）
```
网站：https://srtm.csi.cgiar.org/
格式：GeoTIFF，5°×5° 分块，空洞已填补
下载：https://srtm.csi.cgiar.org/wp-content/uploads/files/srtm_5x5/TIFF/
```

黑龙江省所需 SRTM 分块（共 12 块，每块约 18MB 压缩）：
| 瓦片名称      | 经度范围       | 纬度范围      |
|--------------|--------------|-------------|
| srtm_61_08   | 120°E~125°E  | 50°N~55°N   |
| srtm_61_09   | 120°E~125°E  | 45°N~50°N   |
| srtm_61_10   | 120°E~125°E  | 40°N~45°N   |
| srtm_62_08   | 125°E~130°E  | 50°N~55°N   |
| srtm_62_09   | 125°E~130°E  | 45°N~50°N   |
| srtm_62_10   | 125°E~130°E  | 40°N~45°N   |
| srtm_63_08   | 130°E~135°E  | 50°N~55°N   |
| srtm_63_09   | 130°E~135°E  | 45°N~50°N   |
| srtm_63_10   | 130°E~135°E  | 40°N~45°N   |
| srtm_64_08   | 135°E~140°E  | 50°N~55°N   |
| srtm_64_09   | 135°E~140°E  | 45°N~50°N   |
| srtm_64_10   | 135°E~140°E  | 40°N~45°N   |

下载后使用 rasterio 合并（`rasterio.merge.merge`）并裁剪至省界范围。

#### 方案 B：NASA Earthdata（30m 高精度）
```
网址：https://earthdata.nasa.gov/
数据集：SRTMGL1（30m）或 SRTMGL3（90m）
格式：HGT（分 1°×1° 瓦片，文件名如 N47E127.SRTMGL1.hgt.zip）
注意：需注册免费账号
```

#### 方案 C：OpenTopography API（推荐，一键下载整个省域）
```
网址：https://portal.opentopography.org/
API：POST https://portal.opentopography.org/API/globaldem
参数：demtype=SRTMGL3&south=43&north=54&west=121&east=135&outputFormat=GTiff
注意：需申请免费 API Key（网站注册即可获取）
```

#### 方案 D：elevation Python 包（自动下载合并）
```bash
pip install elevation
# 一行命令下载并合并黑龙江省 DEM
eio clip -o data/dem_heilongjiang.tif \
    --bounds 121 43 135 54 \
    --product SRTM3
```

#### 方案 E：自动下载脚本
```bash
python scripts/download_data.py
```
脚本先尝试 CGIAR-CSI 下载并合并，失败时生成合成 DEM（地形模型精度约 ±200m）。

### 格式要求
- **格式**：GeoTIFF（`.tif` / `.tiff`）
- **坐标系**：WGS-84（EPSG:4326）
- **像素分辨率**：≤ 90m（推荐 SRTM3 标准 90m）
- **高程单位**：米（m），相对于 WGS-84 椭球面
- **NoData 值**：-32768 或 -9999（rasterio 会自动读取）
- **空间范围**：须完整覆盖黑龙江省（121°E~135°E, 43°N~54°N）

---

## 3. TLE 卫星轨道数据

### 什么是 TLE？
TLE（Two-Line Element）是国际标准的卫星轨道表示格式，每颗卫星由三行组成：
- 第 0 行：卫星名称（最多 24 字符）
- 第 1 行：轨道元素第一行（弹道系数、轨道衰减率等）
- 第 2 行：轨道元素第二行（倾角、升交点赤经、偏心率、近地点幅角、平近点角、平均运动）

### 推荐来源：Celestrak

Celestrak 是最权威的公开 TLE 数据源，每日更新，无需注册：
```
主网站：https://celestrak.org/
直接下载（示例）：
```

| 星座/用途         | URL                                              | 卫星数量 |
|----------------|--------------------------------------------------|--------|
| Iridium NEXT    | https://celestrak.org/pub/TLE/iridium-NEXT.txt  | ~66    |
| 铱星（旧版）      | https://celestrak.org/pub/TLE/iridium.txt        | ~70    |
| GPS 在轨         | https://celestrak.org/pub/TLE/gps-ops.txt        | ~32    |
| Globalstar       | https://celestrak.org/pub/TLE/globalstar.txt     | ~32    |
| 一网（OneWeb）    | https://celestrak.org/pub/TLE/oneweb.txt         | ~600   |
| Starlink         | https://celestrak.org/pub/TLE/starlink.txt       | 5000+  |
| 全部在轨卫星      | https://celestrak.org/pub/TLE/active.txt         | 6000+  |

**LEO 覆盖仿真推荐：Iridium NEXT**（轨道高度 ~780km，倾角 86.4°，全球覆盖，L 波段通信）

### 格式说明

标准 3-line TLE 示例：
```
IRIDIUM 100
1 41917U 17003A   24001.50000000  .00000010  00000-0  19000-4 0  9995
2 41917  86.3960 180.1234 0001234  90.1234 270.0000 14.34216789123456
```

- 校验和：每行末尾数字（0-9），程序会自动验证
- 更新频率：建议每天或每次运行前更新（卫星轨道会逐渐偏离）
- 时效性：TLE 精度在 epoch 后 1-2 周内可接受，超过一个月误差显著增大

### 下载示例
```bash
# 下载 Iridium NEXT TLE（推荐用于黑龙江覆盖分析）
curl -o data/iridium.txt \
     "https://celestrak.org/pub/TLE/iridium-NEXT.txt"

# 或使用脚本自动下载
python scripts/download_data.py --tle-source iridium
```

---

## 4. 快速开始

运行以下命令一次性准备好所有数据：

```bash
# 安装额外依赖（如尚未安装）
pip install requests

# 自动下载（GeoJSON + TLE，DEM 使用合成模型）
python scripts/download_data.py --skip-dem

# 或完整下载（含 SRTM DEM，耗时约 5-15 分钟）
python scripts/download_data.py

# 验证数据文件
ls data/
# 预期输出：
#   heilongjiang.json    # 省界 GeoJSON
#   iridium.txt          # TLE 数据
#   dem_heilongjiang.tif # DEM（真实 SRTM 或合成模型）
```

---

## 5. 目录结构（数据文件下载后）

```
data/
├── README.md                # 本说明文件
├── heilongjiang.json        # 黑龙江省 GeoJSON 边界（下载后）
├── iridium.txt              # Iridium NEXT TLE 数据（下载后）
└── dem_heilongjiang.tif     # SRTM DEM GeoTIFF（下载后，可选）
```
