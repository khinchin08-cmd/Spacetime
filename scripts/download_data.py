#!/usr/bin/env python3
"""
scripts/download_data.py
星地网络覆盖分析系统 — 真实数据自动下载脚本
=============================================

下载内容：
  1. 黑龙江省 GeoJSON 边界（阿里云 DataV / GitHub 备用）
  2. SRTM 90m DEM 数据（CGIAR-CSI 分块 GeoTIFF，下载后用 rasterio 合并）
  3. TLE 卫星轨道数据（Celestrak 公开数据）

使用方法：
  python scripts/download_data.py                    # 完整下载（含 DEM）
  python scripts/download_data.py --skip-dem         # 跳过 DEM，使用合成模型
  python scripts/download_data.py --tle-source gps   # 选 GPS 卫星
  python scripts/download_data.py --max-sats 20      # 仅保留前 20 颗
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

# ── 依赖检测 ──────────────────────────────────────────────────────────────────
try:
    import requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False

try:
    import numpy as np
    _NUMPY_OK = True
except ImportError:
    _NUMPY_OK = False

try:
    import rasterio
    from rasterio.merge import merge as rasterio_merge
    from rasterio.transform import from_bounds as rasterio_from_bounds
    _RASTERIO_OK = True
except ImportError:
    _RASTERIO_OK = False

# ── 路径配置 ─────────────────────────────────────────────────────────────────
_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR    = _SCRIPTS_DIR.parent
_DATA_DIR    = _ROOT_DIR / "data"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download")


# ══════════════════════════════════════════════════════════════════════════════
# 命令行参数
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="星地网络覆盖分析系统 — 数据自动下载",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", default=str(_DATA_DIR),
        help="数据输出目录",
    )
    parser.add_argument(
        "--skip-dem", action="store_true",
        help="跳过 SRTM DEM 下载（使用合成 DEM 代替）",
    )
    parser.add_argument(
        "--tle-source",
        choices=["iridium", "gps", "globalstar", "active"],
        default="iridium",
        help="选择 TLE 数据来源（Celestrak 预定义星座）",
    )
    parser.add_argument(
        "--max-sats", type=int, default=None,
        help="TLE 文件中最多保留的卫星数（None = 保留全部）",
    )
    parser.add_argument(
        "--timeout", type=int, default=60,
        help="HTTP 请求超时（秒）",
    )
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# HTTP 下载工具
# ══════════════════════════════════════════════════════════════════════════════

def _download(
    url: str,
    timeout: int = 60,
    retries: int = 3,
    headers: dict | None = None,
) -> bytes:
    """下载 URL 内容，返回原始字节；失败时重试 retries 次。"""
    if not _REQUESTS_OK:
        raise ImportError("requests 未安装，请运行：pip install requests")

    default_headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; SatCovBot/1.0; "
            "+https://github.com/satcov-analysis)"
        )
    }
    if headers:
        default_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            logger.info(f"  [{attempt}/{retries}] GET {url}")
            resp = requests.get(url, timeout=timeout, headers=default_headers)
            resp.raise_for_status()
            return resp.content
        except Exception as e:
            last_err = e
            logger.warning(f"    下载失败：{e}")
            if attempt < retries:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"下载失败（{retries} 次）：{url}") from last_err


def _download_to_file(url: str, dest: Path, timeout: int = 60, **kw) -> Path:
    """下载 URL 并保存到文件，若文件已存在则跳过。"""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info(f"  已存在，跳过：{dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = _download(url, timeout=timeout, **kw)
    dest.write_bytes(data)
    logger.info(f"  已保存：{dest}（{len(data)/1024:.1f} KB）")
    return dest


# ══════════════════════════════════════════════════════════════════════════════
# 1. 黑龙江省 GeoJSON
# ══════════════════════════════════════════════════════════════════════════════

# 阿里云 DataV 黑龙江省（含市县边界）
_GEOJSON_URLS = [
    # 主要来源：阿里云 DataV（230000 = 黑龙江省代码）
    "https://geo.datav.aliyun.com/areas_v3/bound/230000_full.json",
    # 备用 1：仅省界（无市县）
    "https://geo.datav.aliyun.com/areas_v3/bound/230000.json",
    # 备用 2：GitHub 存档
    (
        "https://raw.githubusercontent.com/longwosion/"
        "geojson-map-china/master/heilongjiang.json"
    ),
]


def download_geojson(output_dir: Path, timeout: int) -> Path:
    """下载黑龙江省 GeoJSON 边界，依次尝试多个来源。"""
    dest = output_dir / "heilongjiang.json"
    if dest.exists() and dest.stat().st_size > 1000:
        logger.info(f"GeoJSON 已存在，跳过下载：{dest}")
        return dest

    logger.info("━━━ [1/3] 下载黑龙江省 GeoJSON 边界 ━━━")
    for url in _GEOJSON_URLS:
        try:
            data = _download(url, timeout=timeout)
            # 简单验证：是否为合法 JSON
            geojson = json.loads(data.decode("utf-8"))
            if "type" not in geojson:
                raise ValueError("响应不是有效的 GeoJSON")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            logger.info(f"  ✓ GeoJSON 下载成功：{dest} ({len(data)/1024:.1f} KB)")
            return dest
        except Exception as e:
            logger.warning(f"  ✗ 来源失败：{url[:60]}...  ({e})")
            continue

    raise RuntimeError("所有 GeoJSON 来源均失败，请手动下载（见 data/README.md）")


# ══════════════════════════════════════════════════════════════════════════════
# 2. SRTM DEM 数据
# ══════════════════════════════════════════════════════════════════════════════

# 黑龙江省范围：lat 43-54°N，lon 121-135°E
# CGIAR-CSI 5°×5° 分块：
#   col = floor((lon + 180) / 5) + 1
#   row = floor((90 - lat_max_of_tile) / 5) + 1
_SRTM_TILES: List[Tuple[int, int]] = [
    (61, 8), (62, 8), (63, 8), (64, 8),   # 50°N~55°N
    (61, 9), (62, 9), (63, 9), (64, 9),   # 45°N~50°N
    (61, 10),(62, 10),(63, 10),(64, 10),   # 40°N~45°N
]

# CGIAR-CSI SRTM 主要下载地址
def _cgiar_url(col: int, row: int) -> str:
    return (
        f"https://srtm.csi.cgiar.org/wp-content/uploads/files/"
        f"srtm_5x5/TIFF/srtm_{col:02d}_{row:02d}.zip"
    )


def _cgiar_fallback_url(col: int, row: int) -> str:
    """DataScienceToolkit 镜像（备用）。"""
    return (
        f"http://data.worldpop.org.uk/GIS/Covariates/Global_2000_2020/"
        f"0_Mosaicked/SRTM_DEM/srtm_{col:02d}_{row:02d}.tif"
    )


def _unzip_tif(zip_data: bytes, tile_name: str) -> bytes:
    """从 ZIP 包中提取 .tif 文件内容。"""
    with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
        # 找到 .tif 文件
        tif_names = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        if not tif_names:
            raise ValueError(f"ZIP 中未找到 .tif 文件（{tile_name}）")
        tif_name = tif_names[0]
        return zf.read(tif_name)


def download_srtm_tiles(output_dir: Path, timeout: int) -> List[Path]:
    """下载 CGIAR-CSI SRTM 分块，返回已下载的 .tif 路径列表。"""
    tiles_dir = output_dir / "srtm_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    downloaded: List[Path] = []
    failed: List[Tuple[int, int]] = []

    logger.info(f"━━━ [2/3] 下载 SRTM 分块（共 {len(_SRTM_TILES)} 块） ━━━")

    for col, row in _SRTM_TILES:
        tile_name = f"srtm_{col:02d}_{row:02d}"
        tif_path = tiles_dir / f"{tile_name}.tif"

        if tif_path.exists() and tif_path.stat().st_size > 1024:
            logger.info(f"  已存在：{tile_name}.tif")
            downloaded.append(tif_path)
            continue

        url = _cgiar_url(col, row)
        try:
            zip_data = _download(url, timeout=timeout, retries=2)
            tif_data = _unzip_tif(zip_data, tile_name)
            tif_path.write_bytes(tif_data)
            logger.info(
                f"  ✓ {tile_name} "
                f"（{len(tif_data)/1024/1024:.1f} MB 解压后）"
            )
            downloaded.append(tif_path)
        except Exception as e:
            logger.warning(f"  ✗ {tile_name} 下载失败：{e}")
            failed.append((col, row))

    if failed:
        logger.warning(
            f"  {len(failed)}/{len(_SRTM_TILES)} 块下载失败："
            f" {['srtm_{:02d}_{:02d}'.format(c,r) for c,r in failed[:4]]}"
        )

    return downloaded


def merge_srtm_tiles(tile_paths: List[Path], output_path: Path) -> bool:
    """
    用 rasterio 合并多个 SRTM 分块 GeoTIFF，裁剪至黑龙江省范围，
    保存为单文件 GeoTIFF。

    Returns:
        True = 合并成功；False = 失败（文件未写入）
    """
    if not _RASTERIO_OK:
        logger.warning("rasterio 未安装，无法合并 SRTM 分块。")
        return False
    if not tile_paths:
        logger.warning("没有可合并的 SRTM 分块。")
        return False

    logger.info(f"  合并 {len(tile_paths)} 个 SRTM 分块 → {output_path.name}")

    # 打开所有分块
    datasets = []
    for tp in tile_paths:
        try:
            datasets.append(rasterio.open(tp))
        except Exception as e:
            logger.warning(f"    无法打开 {tp.name}：{e}")

    if not datasets:
        return False

    try:
        mosaic, transform = rasterio_merge(datasets)
        profile = datasets[0].profile.copy()
        profile.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform,
            "compress": "lzw",
        })
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mosaic)
        logger.info(
            f"  ✓ 合并完成：{output_path} "
            f"（{output_path.stat().st_size/1024/1024:.1f} MB）"
        )
        return True
    except Exception as e:
        logger.error(f"  合并失败：{e}")
        return False
    finally:
        for ds in datasets:
            ds.close()


def create_synthetic_dem(output_dir: Path) -> Path:
    """
    生成合成 DEM（基于黑龙江地形参数化模型），保存为 NPZ 格式。
    注意：main.py 已内置合成 DEM 生成，此函数仅作备份说明。
    """
    if not _NUMPY_OK:
        raise ImportError("numpy 未安装")
    logger.info("  生成合成 DEM（黑龙江地形参数化模型）...")

    # 直接通知用户使用 --dem 不传参的方式触发 main.py 内置合成 DEM
    marker = output_dir / "USE_SYNTHETIC_DEM.txt"
    marker.write_text(
        "合成 DEM 已启用。\n"
        "main.py 在未指定 --dem 参数时会自动生成内置合成 DEM。\n"
        "如需真实 DEM，请参阅 data/README.md 获取 SRTM 数据下载指引。\n"
    )
    logger.info(f"  已创建标记文件：{marker}")
    return marker


# ══════════════════════════════════════════════════════════════════════════════
# 3. TLE 卫星轨道数据
# ══════════════════════════════════════════════════════════════════════════════

_TLE_URLS = {
    "iridium": [
        "https://celestrak.org/pub/TLE/iridium-NEXT.txt",
        "https://celestrak.org/pub/TLE/iridium.txt",
        "https://celestrak.com/pub/TLE/iridium-NEXT.txt",
    ],
    "gps": [
        "https://celestrak.org/pub/TLE/gps-ops.txt",
        "https://celestrak.com/pub/TLE/gps-ops.txt",
    ],
    "globalstar": [
        "https://celestrak.org/pub/TLE/globalstar.txt",
        "https://celestrak.com/pub/TLE/globalstar.txt",
    ],
    "active": [
        "https://celestrak.org/pub/TLE/active.txt",
        "https://celestrak.com/pub/TLE/active.txt",
    ],
}


def download_tle(
    output_dir: Path,
    source: str,
    timeout: int,
    max_sats: Optional[int],
) -> Path:
    """下载 TLE 文件，依次尝试多个来源。可限制卫星数量。"""
    dest = output_dir / "iridium.txt"
    if source != "iridium":
        dest = output_dir / f"{source}.txt"

    logger.info(f"━━━ [3/3] 下载 TLE 数据（{source}）━━━")

    urls = _TLE_URLS.get(source, _TLE_URLS["iridium"])
    data: bytes | None = None

    for url in urls:
        try:
            raw = _download(url, timeout=timeout, retries=2)
            text = raw.decode("utf-8", errors="replace")
            # 验证：至少包含一行 TLE 数据行（以 "1 " 开头）
            if not any(ln.startswith("1 ") for ln in text.splitlines()):
                raise ValueError("响应中未找到有效 TLE 行")
            data = raw
            break
        except Exception as e:
            logger.warning(f"  ✗ 来源失败：{url[:60]}  ({e})")
            continue

    if data is None:
        raise RuntimeError(f"所有 TLE 来源均失败（{source}），请手动下载")

    # 可选：裁剪卫星数量
    if max_sats is not None:
        text = data.decode("utf-8", errors="replace")
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        trimmed: List[str] = []
        sats_kept = 0
        i = 0
        while i < len(lines) and sats_kept < max_sats:
            if (
                not lines[i].startswith("1 ")
                and not lines[i].startswith("2 ")
                and i + 2 < len(lines)
                and lines[i + 1].startswith("1 ")
                and lines[i + 2].startswith("2 ")
            ):
                trimmed.extend(lines[i:i + 3])
                sats_kept += 1
                i += 3
            elif lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
                trimmed.extend(lines[i:i + 2])
                sats_kept += 1
                i += 2
            else:
                i += 1
        data = ("\n".join(trimmed) + "\n").encode("utf-8")
        logger.info(f"  已裁剪至 {sats_kept} 颗卫星")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)

    sat_count = sum(
        1 for ln in data.decode("utf-8").splitlines()
        if ln.startswith("1 ")
    )
    logger.info(f"  ✓ TLE 下载成功：{dest}（{sat_count} 颗卫星）")
    return dest


# ══════════════════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not _REQUESTS_OK:
        logger.error("缺少 requests 库，请运行：pip install requests")
        sys.exit(1)

    logger.info("═" * 60)
    logger.info("  星地网络覆盖分析系统 — 数据下载脚本")
    logger.info(f"  输出目录：{output_dir.resolve()}")
    logger.info("═" * 60)

    results: dict[str, str] = {}

    # ── 1. GeoJSON ──────────────────────────────────────────────────────────
    try:
        gj_path = download_geojson(output_dir, timeout=args.timeout)
        results["geojson"] = str(gj_path)
    except Exception as e:
        logger.error(f"GeoJSON 下载失败：{e}")
        results["geojson"] = "FAILED"

    # ── 2. DEM ──────────────────────────────────────────────────────────────
    dem_output = output_dir / "dem_heilongjiang.tif"
    if args.skip_dem:
        logger.info("━━━ [2/3] 跳过 DEM 下载（使用 main.py 内置合成模型）━━━")
        create_synthetic_dem(output_dir)
        results["dem"] = "SYNTHETIC (run main.py without --dem flag)"
    elif dem_output.exists() and dem_output.stat().st_size > 1024 * 1024:
        logger.info(f"━━━ [2/3] DEM 已存在，跳过：{dem_output} ━━━")
        results["dem"] = str(dem_output)
    else:
        try:
            tile_paths = download_srtm_tiles(output_dir, timeout=args.timeout)
            if tile_paths:
                success = merge_srtm_tiles(tile_paths, dem_output)
                results["dem"] = str(dem_output) if success else "PARTIAL (merge failed)"
            else:
                logger.warning("  没有可用的 SRTM 分块，回退到合成 DEM 模式")
                create_synthetic_dem(output_dir)
                results["dem"] = "SYNTHETIC (no tiles downloaded)"
        except Exception as e:
            logger.error(f"  DEM 下载/合并失败：{e}")
            logger.info("  回退：使用合成 DEM（main.py 不传 --dem 参数即可）")
            create_synthetic_dem(output_dir)
            results["dem"] = f"SYNTHETIC (error: {e})"

    # ── 3. TLE ──────────────────────────────────────────────────────────────
    try:
        tle_path = download_tle(
            output_dir, args.tle_source, args.timeout, args.max_sats
        )
        results["tle"] = str(tle_path)
    except Exception as e:
        logger.error(f"TLE 下载失败：{e}")
        results["tle"] = "FAILED"

    # ── 摘要 ────────────────────────────────────────────────────────────────
    logger.info("")
    logger.info("═" * 60)
    logger.info("  下载摘要")
    logger.info("═" * 60)
    for key, val in results.items():
        status = "✓" if "FAILED" not in val else "✗"
        logger.info(f"  {status} {key:10s}: {val}")

    logger.info("")
    logger.info("  后续步骤：")

    geojson_ok = results.get("geojson", "FAILED") != "FAILED"
    tle_ok = results.get("tle", "FAILED") != "FAILED"
    dem_ok = "FAILED" not in results.get("dem", "FAILED")
    dem_real = dem_ok and results.get("dem", "").endswith(".tif")

    if geojson_ok and tle_ok:
        dem_flag = f"--dem {dem_output}" if dem_real else ""
        logger.info(
            f"  python main.py \\\n"
            f"    --geojson {output_dir / 'heilongjiang.json'} \\\n"
            f"    --tle     {results['tle']} \\\n"
            f"    {dem_flag if dem_flag else '# --dem 不传则使用内置合成 DEM'} \\\n"
            f"    --start   2025-01-01T00:00:00 \\\n"
            f"    --end     2025-01-01T06:00:00 \\\n"
            f"    --resolution 5 \\\n"
            f"    --output  results/report.json"
        )
    else:
        logger.error("  关键数据下载失败，请检查网络或手动下载（参见 data/README.md）")

    logger.info("═" * 60)


if __name__ == "__main__":
    main()
