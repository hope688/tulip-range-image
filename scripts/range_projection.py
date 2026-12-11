"""
points2range.py
================
点云 <-> 距离图 互转。支持：
  · 忠实复现官方 create_range_map 的投影（KITTI 64 线）
  · 任意线束配置（VLP-16 / VLP-32 / 自定义），用于"真实线束几何"实验

只依赖 numpy。

用法
----
# 1) 自检（不读数据）
python points2range.py --self_test

# 2) 批量把 KITTI .bin 转成 64x1024 距离图（GT）
python points2range.py --mode kitti \
    --bin_dir sequences/00/velodyne --out ./rimg/00 --limit 100

# 3) 用 VLP-16 的真实仰角采样，生成"真实几何"输入
python points2range.py --mode vlp16 \
    --bin_dir sequences/00/velodyne --out ./rimg/00_vlp16 --limit 100
"""
import argparse
import glob
import os
import sys

import numpy as np

# ---------------------------------------------------------------- 网格定义
# 与官方 create_range_map / img_to_pcd_kitti 完全一致：
#   row 0   -> 仰角 -24.8°
#   row 63  -> 仰角 +2.0°
#   64 行共 26.8° 垂直视场
GRID_KITTI = dict(rows=64, cols=1024, elev_min=-24.8, elev_max=2.0, max_range=80.0)

# 真实传感器的线束仰角（度）
BEAMS = {
    "vlp16": [-15.0 + 2.0 * i for i in range(16)],          # -15 ~ +15，2° 间隔
    "vlp32": [-25.0 + (40.0 / 31) * i for i in range(32)],  # -25 ~ +15
    "hdl64": [-24.8 + (26.8 / 63) * i for i in range(64)],
}


# ---------------------------------------------------------------- 基础工具
def load_bin(path):
    """KITTI .bin -> (N,4) float32 [x,y,z,intensity]"""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def elev_azim_range(points):
    """返回 (仰角deg, 方位角deg, 距离m)，全部 1-D"""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    elev = np.degrees(np.arctan2(z, np.sqrt(x * x + y * y)))
    azim = np.degrees(np.arctan2(x, y))
    return elev, azim, r


# ---------------------------------------------------------------- 正投影
def project(points, grid=GRID_KITTI, beams=None, beam_tol=None, keep_intensity=False):
    """
    点云 -> 距离图 (rows, cols) 或 (rows, cols, 2)[range, intensity]

    beams      : None 表示不做线束采样（官方做法）；给列表表示模拟真实传感器
    beam_tol   : 点与最近线束的仰角容差（度），None 时自动取线束间隔的一半
    """
    rows, cols = grid["rows"], grid["cols"]
    elev_min, elev_max = grid["elev_min"], grid["elev_max"]
    max_range = grid["max_range"]

    elev, azim, rng = elev_azim_range(points)
    intensity = points[:, 3].copy() if points.shape[1] > 3 else np.zeros(len(points), np.float32)

    if beams is not None:
        beams = np.asarray(beams, dtype=np.float64)
        # 每条线束映射到网格行；超出视场的线束丢弃
        res = (elev_max - elev_min) / (rows - 1)
        beam_rows = np.rint((beams - elev_min) / res).astype(int)
        valid_beam = (beam_rows >= 0) & (beam_rows < rows)
        if not valid_beam.any():
            raise ValueError("所有权束都落在视场外，检查 elev_min/elev_max")
        beams = beams[valid_beam]
        beam_rows = beam_rows[valid_beam]

        # 最近线束
        d = np.abs(elev[:, None] - beams[None, :])
        nearest = d.argmin(1)
        min_d = d[np.arange(len(elev)), nearest]
        if beam_tol is None:
            gap = np.diff(np.sort(beams))
            beam_tol = float(gap.min()) / 2.0 if len(gap) else 1.0
        keep = min_d <= beam_tol

        row = beam_rows[nearest]          # 吸附到线束所在行
        elev, azim, rng, intensity = elev[keep], azim[keep], rng[keep], intensity[keep]
        row = row[keep]
    else:
        res = (elev_max - elev_min) / (rows - 1)
        row = np.rint((elev - elev_min) / res).astype(np.int64)

    az_res = 360.0 / cols
    col = (-np.trunc((azim - 90.0) / az_res)).astype(np.int64) + cols // 2
    col = np.mod(col, cols)

    # 距离截断
    valid_r = (rng <= max_range)
    rng = np.where(valid_r, rng, 0.0).astype(np.float32)
    intensity = np.where(valid_r, intensity, 0.0).astype(np.float32)

    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)

    img_r = np.zeros((rows, cols), np.float32)
    img_r[row[valid], col[valid]] = rng[valid]

    if keep_intensity:
        img_i = np.zeros((rows, cols), np.float32)
        img_i[row[valid], col[valid]] = intensity[valid]
        return np.stack([img_r, img_i], -1)

    return img_r


# ---------------------------------------------------------------- 反投影
def unproject(img, grid=GRID_KITTI):
    """
    距离图 -> 点云 (N,3)。与官方 img_to_pcd_kitti 的公式一致。
    只返回 range>0 的像素。
    """
    rows, cols = img.shape[:2]
    elev_min, elev_max = grid["elev_min"], grid["elev_max"]

    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    elev = np.radians(elev_min + rr * (elev_max - elev_min) / (rows - 1))
    azim = np.radians(90.0 - (cc + 1 - cols / 2.0) * (360.0 / cols))

    r = img.reshape(rows, cols).astype(np.float64)
    x = np.sin(azim) * np.cos(elev) * r
    y = np.cos(azim) * np.cos(elev) * r
    z = np.sin(elev) * r

    pts = np.stack([x, y, z], -1).reshape(-1, 3)
    return pts[r.reshape(-1) > 0]


# ---------------------------------------------------------------- 降采样（论文协议）
def downsample_uniform(img, factor=4):
    """官方做法：每隔 factor 行抽 1 行"""
    return img[::factor, :]


# ---------------------------------------------------------------- IO
def convert_dir(bin_dir, out_dir, grid, beams=None, limit=None, workers=None, channels=1):
    files = sorted(glob.glob(os.path.join(bin_dir, "*.bin")))
    if limit:
        files = files[:limit]
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{os.path.basename(out_dir)}] {len(files)} 帧 -> {out_dir}  ({channels} 通道)")

    for i, f in enumerate(files):
        pts = load_bin(f)
        img = project(pts, grid=grid, beams=beams, keep_intensity=(channels == 2))
        np.save(os.path.join(out_dir, f"{i:06d}.npy"), img)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)


# ---------------------------------------------------------------- 自检
def self_test():
    print("=== points2range self test ===")
    # 构造一个"前面 10 米有堵墙"的合成场景
    n = 20000
    az = np.random.uniform(-np.pi, np.pi, n)
    el = np.radians(np.random.uniform(-24.8, 2.0, n))
    r = np.full(n, 10.0)
    pts = np.stack([
        r * np.sin(az) * np.cos(el),
        r * np.cos(az) * np.cos(el),
        r * np.sin(el),
        np.random.rand(n),
    ], -1).astype(np.float32)

    img = project(pts, keep_intensity=True)
    assert img.shape == (64, 1024, 2), img.shape
    assert img.dtype == np.float32
    assert abs(img[..., 0][img[..., 0] > 0].mean() - 10.0) < 0.5
    print("  kitti 投影:", img.shape, "有效像素", int((img[..., 0] > 0).sum()))

    # 反投影回去，距离应约为 10
    p2 = unproject(img[..., 0])
    rr = np.linalg.norm(p2, axis=1)
    assert abs(rr.mean() - 10.0) < 0.5, rr.mean()
    print("  反投影点数:", len(p2), "平均距离", round(float(rr.mean()), 3))

    # 真实线束：行数应该明显少于 64
    img16 = project(pts, beams=BEAMS["vlp16"])
    used_rows = int((img16.sum(0) > 0).sum() > 0)
    occupied = int((img16 > 0).any(1).sum())
    assert occupied < 20, occupied
    print("  VLP-16 采样后有效行数:", occupied, "（应 < 20）")

    # 均匀降采样
    lr = downsample_uniform(img[..., 0], 4)
    assert lr.shape == (16, 1024)
    print("  均匀降采样:", lr.shape)

    print("=== 全部通过 ===")


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mode", default="kitti", choices=["kitti", "vlp16", "vlp32"])
    ap.add_argument("--bin_dir")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--channels", type=int, default=1, choices=[1, 2],
                    help="1=(H,W) 只存距离；2=(H,W,2) 距离+强度（对齐官方数据格式）")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.bin_dir or not args.out:
        ap.error("需要 --bin_dir 和 --out（或 --self_test）")

    beams = None if args.mode == "kitti" else BEAMS[args.mode]
    convert_dir(args.bin_dir, args.out, GRID_KITTI, beams=beams,
                limit=args.limit, channels=args.channels)


if __name__ == "__main__":
    main()
