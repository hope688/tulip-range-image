"""
metrics.py
==========
TULIP 论文的三个评价指标，纯 numpy / scipy 实现（不依赖 chamfer_distance 的 CUDA 扩展）：

  MAE  : 距离图像素级平均绝对误差（归一化 0~1）
  IoU  : 体素占据交并比（体素 0.1 m，官方协议）
  CD   : Chamfer Distance（双向最近邻平均距离之和）

用法
----
# 自检
python metrics.py --self_test

# 批量评测两个文件夹（pred / gt 都是 (64,1024) 的 .npy，单位：米）
python metrics.py --pred_dir ./pred --gt_dir ./gt --max_range 80 --limit 100
"""
import argparse
import glob
import os

import numpy as np


# ---------------------------------------------------------------- 距离图指标
def mae(pred_norm, gt_norm):
    """输入为归一化到 0~1 的距离图"""
    return float(np.mean(np.abs(np.asarray(pred_norm) - np.asarray(gt_norm))))


# ---------------------------------------------------------------- 体素化
def _voxel_keys(points, grid_size, origin, dims):
    idx = np.floor((points - origin) / grid_size).astype(np.int64)
    idx = np.clip(idx, 0, dims - 1)
    key = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    return np.unique(key)


def iou_voxel(pred_pts, gt_pts, grid_size=0.1):
    """
    官方协议：先取两片点云的联合包围盒，用 grid_size 体素化，
    再计算占据体素的 IoU / precision / recall。
    """
    allp = np.vstack([pred_pts, gt_pts])
    origin = allp.min(0)
    dims = np.floor((allp.max(0) - origin) / grid_size).astype(np.int64) + 2

    kp = _voxel_keys(pred_pts, grid_size, origin, dims)
    kg = _voxel_keys(gt_pts, grid_size, origin, dims)

    inter = np.intersect1d(kp, kg, assume_unique=True).size
    union = np.union1d(kp, kg).size
    iou = inter / union if union else 0.0
    precision = inter / kp.size if kp.size else 0.0
    recall = inter / kg.size if kg.size else 0.0
    return float(iou), float(precision), float(recall)


# ---------------------------------------------------------------- Chamfer
def chamfer(pred_pts, gt_pts, max_points=None, seed=0):
    """
    官方定义：mean(min_dist(pred->gt)) + mean(min_dist(gt->pred))
    用 KD-Tree 加速；max_points 可对超大点云随机降采样以省时间。
    """
    from scipy.spatial import cKDTree

    p, g = np.asarray(pred_pts, np.float64), np.asarray(gt_pts, np.float64)
    if len(p) == 0 or len(g) == 0:
        return float("nan")

    if max_points and (len(p) > max_points or len(g) > max_points):
        rng = np.random.default_rng(seed)
        if len(p) > max_points:
            p = p[rng.choice(len(p), max_points, replace=False)]
        if len(g) > max_points:
            g = g[rng.choice(len(g), max_points, replace=False)]

    tp, tg = cKDTree(p), cKDTree(g)
    d1, _ = tg.query(p, k=1)   # pred -> gt
    d2, _ = tp.query(g, k=1)   # gt  -> pred
    return float(d1.mean() + d2.mean())


# ---------------------------------------------------------------- 组合评测
def evaluate_pair(pred_img, gt_img, grid, max_range=80.0, max_points=None, low_res_rows=None):
    """
    输入两张距离图（单位：米）。完整复现官方评测流程：
      1) 截断到 [0, max_range]，归一化
      2) （可选）把低分辨率行回填为真值 —— 官方 engine_upsampling.py 的做法
      3) 反投影成点云，算 CD / IoU
    """
    from range_projection import unproject, GRID_KITTI

    g = dict(GRID_KITTI)
    g["max_range"] = max_range

    pred = np.asarray(pred_img, np.float32).copy()
    gt = np.asarray(gt_img, np.float32).copy()
    pred[pred > max_range] = 0
    pred[pred < 2.0] = 0          # KITTI 官方阈值 2/80

    if low_res_rows is not None:
        pred[low_res_rows, :] = gt[low_res_rows, :]

    m = mae(np.clip(pred / max_range, 0, 1), np.clip(gt / max_range, 0, 1))

    pcd_p, pcd_g = unproject(pred, g), unproject(gt, g)
    iou, prec, rec = iou_voxel(pcd_p, pcd_g, 0.1)
    cd = chamfer(pcd_p, pcd_g, max_points=max_points)

    return dict(mae=m, iou=iou, precision=prec, recall=rec, cd=cd,
                n_pred=len(pcd_p), n_gt=len(pcd_g))


# ---------------------------------------------------------------- 批量
def run_dir(pred_dir, gt_dir, max_range=80.0, limit=None, max_points=None, backfill=True):
    preds = sorted(glob.glob(os.path.join(pred_dir, "*.npy")))
    gts = sorted(glob.glob(os.path.join(gt_dir, "*.npy")))
    n = min(len(preds), len(gts))
    if limit:
        n = min(n, limit)
    if n == 0:
        raise SystemExit("没找到 .npy，检查 --pred_dir / --gt_dir")

    acc = []
    for i in range(n):
        p = np.load(preds[i]).astype(np.float32)
        g = np.load(gts[i]).astype(np.float32)
        if p.ndim == 3:
            p = p[..., 0]
        if g.ndim == 3:
            g = g[..., 0]
        low = np.arange(0, p.shape[0], 4) if backfill else None
        acc.append(evaluate_pair(p, g, None, max_range, max_points, low))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n}", flush=True)

    keys = ["mae", "iou", "precision", "recall", "cd", "n_pred", "n_gt"]
    out = {k: float(np.nanmean([a[k] for a in acc])) for k in keys}
    print("\n===== 平均结果 =====")
    print(f"帧数     : {n}")
    print(f"MAE  ↓   : {out['mae']:.4f} (归一化)  /  {out['mae']*max_range:.3f} m   (论文 0.4185)")
    print(f"IoU  ↑   : {out['iou']:.4f}   (论文 0.4174)")
    print(f"CD   ↓   : {out['cd']:.4f}   (论文 0.1207)")
    print(f"点数 pred/gt: {out['n_pred']:.0f} / {out['n_gt']:.0f}")
    return out


# ---------------------------------------------------------------- 自检
def self_test():
    print("=== metrics self test ===")

    # 1) 自己 vs 自己：CD 应为 0，IoU 应为 1
    rng = np.random.default_rng(0)
    pts = rng.uniform(-5, 5, (2000, 3))
    assert chamfer(pts, pts) == 0.0, chamfer(pts, pts)[:5]
    iou, _, _ = iou_voxel(pts, pts)
    assert abs(iou - 1.0) < 1e-9, iou
    print(f"  自比较: CD={chamfer(pts, pts):.6f}  IoU={iou:.4f}")

    # 2) 两个相距 1 米的平行平面：最近邻距离≈1，CD 应约为 2（双向各 1）
    #    注意：不能用周期点阵做这个测试——平移量是格距整数倍时会自我重合，近邻距离为 0
    rng2 = np.random.default_rng(1)
    yz = rng2.uniform(0, 2, (5000, 2))
    plane_a = np.column_stack([np.zeros(5000), yz])
    plane_b = np.column_stack([np.ones(5000), yz])
    cd = chamfer(plane_a, plane_b)
    assert 1.99 < cd < 2.01, cd
    print(f"  平行平面间距1m: CD={cd:.4f}（应约 2.0）")

    # 3) MAE
    a = np.zeros((64, 1024), np.float32)
    b = np.ones_like(a)
    assert abs(mae(a, b) - 1.0) < 1e-6
    print(f"  MAE: {mae(a, b):.4f}（应为 1.0）")

    print("=== 全部通过 ===")


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--pred_dir")
    ap.add_argument("--gt_dir")
    ap.add_argument("--max_range", type=float, default=80.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_points", type=int, default=None,
                    help="CD 计算的随机采样上限，加速用（官方不用）")
    ap.add_argument("--no_backfill", action="store_true",
                    help="不做低分辨率行回填（默认做，和官方一致）")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.pred_dir or not args.gt_dir:
        ap.error("需要 --pred_dir 和 --gt_dir（或 --self_test）")

    run_dir(args.pred_dir, args.gt_dir, args.max_range, args.limit,
            args.max_points, backfill=not args.no_backfill)


if __name__ == "__main__":
    main()
