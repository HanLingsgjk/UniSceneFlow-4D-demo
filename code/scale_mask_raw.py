# 12-06 4D 拼接第一步：逐帧动静分割 + 相邻帧尺度一致化（只用网络输出和 MoGe 深度；oxts 真值只拿来评价）
# 动静：网络光流 / τ 和"网络背景位姿 + MoGe 深度"算出的刚体光流 / τ 比残差
#   候选：残差 > 2 px + 5%·|刚体光流里平移那部分|，或 |ln τ − ln τ刚体| > 0.03 + 5%·|ln τ刚体|（30 m 内），深度边缘不算；开运算，连通块 ≥ 400 像素
#   每个候选块允许 MoGe 深度整体差 κ ∈ [0.8, 1.25]（近处停着的车 MoGe 常差 10–20%）：调 κ 后块内残差中位在容差内 → 静，否则 → 动
#   拼地图用的点（mapable）：深度有效、不是深度边缘、不在动的块外扩 4 像素以内（候选但被 κ 解释的也进地图）
#   算尺度比用的严格静态点：残差 < 1 px + 3%·|刚体光流| 且 |Δln τ| < 0.015，且不在任何候选块里
# 尺度：静态像素上把第 t 帧 MoGe 深度用位姿推到 t+1，与 t+1 帧 MoGe 在落点的深度比，取中位得相邻帧尺度比 ρ_t
#   串起来 log s_{t+1} = (1−α)(log s_t + log ρ_t)；α = 0 纯串（会漂），α = 1 等于每帧 MoGe 原样
#   拼接时第 t 帧深度 = s_t·MoGe，第 t 对的平移 = s_t·t
# 用法（seaflow3d 环境）：python scale_mask_raw.py <drive>；输出 masks.npz、scale.npz、mask_montage.png
import os.path as osp
import sys
from glob import glob

import numpy as np
from PIL import Image
from scipy import ndimage

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
OUT = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
ALPHAS = [0.0, 0.02, 0.05, 0.1, 0.2, 1.0]
KAPPAS = np.exp(np.linspace(np.log(0.8), np.log(1.25), 31))
drive = sys.argv[1]
date = drive[:10]
np.seterr(divide='ignore', invalid='ignore')

with open(osp.join(RAW, date, 'calib_cam_to_cam.txt')) as f:
    P = [np.array(line.split()[1:], dtype=np.float64).reshape(3, 4) for line in f if line.startswith('P_rect_02:')][0]
fx, fy, cx, cy = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
images = sorted(glob(osp.join(RAW, date, drive, 'image_02', 'data', '*.png')))
pairs = sorted(glob(osp.join(OUT, drive, 'pairs', '*.npz')))
gt = np.load(osp.join(OUT, drive, 'traj.npz'))['gt']
H, W = np.array(Image.open(images[0])).shape[:2]
u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def moge(index):
    z = np.load(osp.join(OUT, drive, 'moge3_depth', osp.basename(images[index])[:-4] + '.npy')).astype(np.float32)
    z[~np.isfinite(z)] = 0
    return z


def edge_of(z):
    # 3×3 邻域里最大 / 最小 > 1.08 当深度边缘（飞点），挨着无效处（天空）的也算
    zmax = ndimage.maximum_filter(z, 3)
    zmin = ndimage.minimum_filter(z, 3)
    return (zmin <= 0) | (zmax > 1.08 * zmin)


n_pairs = len(pairs)
dynamic = np.zeros((n_pairs, H, W), dtype=bool)
static = np.zeros((n_pairs, H, W), dtype=bool)
mapable = np.zeros((n_pairs, H, W), dtype=bool)
rescued_frames = []
kappa_log = []
log_rho = np.zeros(n_pairs)
Ts = np.zeros((n_pairs, 4, 4))
stats = []
z2, edge2 = moge(0), None
edge2 = edge_of(z2)
for t in range(n_pairs):
    z1, edge1 = z2, edge2
    z2 = moge(t + 1)
    edge2 = edge_of(z2)
    p = np.load(pairs[t])
    flow = p['flow'].astype(np.float32)
    tau = p['tau'].astype(np.float32)
    T = p['T']
    Ts[t] = T
    R, tr = T[:3, :3], T[:3, 3]
    X = (u - cx) / fx * z1
    Y = (v - cy) / fy * z1
    X2 = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * z1 + tr[0]
    Y2 = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * z1 + tr[1]
    Z2 = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * z1 + tr[2]
    u2 = fx * X2 / Z2 + cx
    v2 = fy * Y2 / Z2 + cy
    rigid_flow_mag = np.hypot(u2 - u, v2 - v)
    # 只转不平移的刚体光流与深度无关；平移那部分随 MoGe 深度误差按比例错，容差给它 12%
    Xr = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * z1
    Yr = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * z1
    Zr = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * z1
    translation_flow_mag = np.hypot(u2 - (fx * Xr / Zr + cx), v2 - (fy * Yr / Zr + cy))
    residual = np.hypot(flow[0] - (u2 - u), flow[1] - (v2 - v))
    log_tau_rigid = np.log(Z2 / z1)
    dlog_tau = np.abs(np.log(tau) - log_tau_rigid)
    inside = (u2 >= 0) & (u2 <= W - 1) & (v2 >= 0) & (v2 <= H - 1) & (Z2 > 0.5)
    valid = (z1 > 0) & inside & np.isfinite(tau) & (tau > 0)

    # 候选：残差 > 2 px + 5%·平移光流，或 |Δln τ| > 0.03 + 5%·|ln τ刚体|（30 m 内）；深度边缘不算；开运算，连通块 ≥ 400 像素
    candidate = valid & ~edge1 & ((residual > 2.0 + 0.05 * translation_flow_mag) |
                                  ((dlog_tau > 0.03 + 0.05 * np.abs(log_tau_rigid)) & (z1 < 30)))
    candidate = ndimage.binary_opening(candidate, np.ones((3, 3), dtype=bool))
    labels, n_labels = ndimage.label(candidate)
    moving = np.zeros((H, W), dtype=bool)
    rescued = np.zeros((H, W), dtype=bool)
    for k, box in enumerate(ndimage.find_objects(labels), start=1):
        inside_box = labels[box] == k
        if inside_box.sum() < 400:
            continue
        # 每个连通块允许 MoGe 深度整体差 κ ∈ [0.8, 1.25]：调 κ 后能被背景位姿解释（剩余残差在容差内）就算静
        ys, xs = np.nonzero(inside_box)
        ys, xs = ys + box[0].start, xs + box[1].start
        xn, yn, z = (xs - cx) / fx, (ys - cy) / fy, z1[ys, xs]
        rot_x = R[0, 0] * xn + R[0, 1] * yn + R[0, 2]
        rot_y = R[1, 0] * xn + R[1, 1] * yn + R[1, 2]
        rot_z = R[2, 0] * xn + R[2, 1] * yn + R[2, 2]
        zk = KAPPAS[:, None] * z[None]
        Zk = rot_z * zk + tr[2]
        uk = fx * (rot_x * zk + tr[0]) / Zk + cx
        vk = fy * (rot_y * zk + tr[1]) / Zk + cy
        res_k = np.hypot(flow[0, ys, xs] - (uk - xs), flow[1, ys, xs] - (vk - ys))
        trans_k = np.hypot(uk - (fx * rot_x / rot_z + cx), vk - (fy * rot_y / rot_z + cy))
        log_tau_k = np.log(Zk / zk)
        dlt_k = np.abs(np.log(tau[ys, xs]) - log_tau_k) * (z < 30)
        score = np.median(np.maximum(res_k / (2.0 + 0.05 * trans_k), dlt_k / (0.03 + 0.05 * np.abs(log_tau_k))), axis=1)
        if score.min() <= 1:
            rescued[ys, xs] = True
            kappa_log.append(KAPPAS[score.argmin()])
        else:
            moving[ys, xs] = True
    dynamic[t] = moving
    near_moving = ndimage.binary_dilation(moving, iterations=4)
    mapable[t] = (z1 > 0) & ~edge1 & ~near_moving
    rescued_frames.append(rescued)
    static[t] = valid & ~edge1 & ~near_moving & ~rescued & (residual < 1.0 + 0.03 * rigid_flow_mag) & (dlog_tau < 0.015)

    sel = static[t] & (z1 > 1) & (z1 < 30)
    iu = np.rint(u2[sel]).astype(np.int64)
    iv = np.rint(v2[sel]).astype(np.int64)
    target = z2[iv, iu]
    ok = (target > 0) & ~edge2[iv, iu]
    log_rho[t] = np.median(np.log(Z2[sel][ok] / target[ok]))
    stats.append((valid.mean(), static[t].mean(), moving.mean(), ok.sum(), bool(p['pose_valid'])))

stats = np.array(stats, dtype=np.float64)
print('%s：%d 对；位姿无效 %d 对' % (drive, n_pairs, int((stats[:, 4] == 0).sum())))
print('每帧占比（中位）：可判 %.3f，静 %.3f，动 %.4f；动 > 1%% 的帧 %d 个；尺度比用的像素数中位 %d' % (
    np.median(stats[:, 0]), np.median(stats[:, 1]), np.median(stats[:, 2]), int((stats[:, 2] > 0.01).sum()), int(np.median(stats[:, 3]))))
print('被 κ 解释成静的候选块 %d 个，κ 中位 %.3f，四分位 %.3f–%.3f；地图可用像素占比中位 %.3f' % (
    len(kappa_log), np.median(kappa_log), np.percentile(kappa_log, 25), np.percentile(kappa_log, 75), np.median(mapable.mean((1, 2)))))
print('相邻帧尺度比 ln ρ：中位 %.4f，标准差 %.4f，|ln ρ| 最大 %.4f；纯串 226 对累计 %.3f' % (
    np.median(log_rho), log_rho.std(), np.abs(log_rho).max(), log_rho.sum()))


def scales(alpha):
    log_s = np.zeros(n_pairs + 1)
    for t in range(n_pairs):
        log_s[t + 1] = (1 - alpha) * (log_s[t] + log_rho[t])
    return np.exp(log_s)


def umeyama(Xs, Ys):
    mx, my = Xs.mean(0), Ys.mean(0)
    Xc, Yc = Xs - mx, Ys - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(Xs))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (Xc ** 2).sum() * len(Xs)
    return s, R, my - s * R @ mx


true = gt[:n_pairs + 1, :3, 3]
step_true = np.linalg.norm(np.diff(true, axis=0), axis=1)
moving_steps = step_true > 0.2
gt_log_ratio = None
print('α     逐帧平移比中位  四分位距   ln 比的 MAD·1.48   Sim3 ATE(m)  尺度')
for alpha in ALPHAS:
    s = scales(alpha)
    C = [np.eye(4)]
    for t in range(n_pairs):
        T = Ts[t].copy()
        T[:3, 3] *= s[t]
        C.append(C[-1] @ np.linalg.inv(T))
    ours = np.array([c[:3, 3] for c in C])
    ratio = np.linalg.norm(np.diff(ours, axis=0), axis=1)[moving_steps] / step_true[moving_steps]
    log_ratio = np.log(ratio)
    k, R, tt = umeyama(ours, true)
    ate = np.sqrt((((k * (R @ ours.T)).T + tt - true) ** 2).sum(1).mean())
    print('%-5.2f %.3f          %.3f      %.4f             %.2f         %.3f' % (
        alpha, np.median(ratio), np.percentile(ratio, 75) - np.percentile(ratio, 25),
        1.4826 * np.median(np.abs(log_ratio - np.median(log_ratio))), ate, k))
    if alpha == 1.0:
        gt_log_ratio = np.full(n_pairs, np.nan)
        gt_log_ratio[moving_steps] = log_ratio

# MoGe 逐帧尺度抖动是不是真的：ln ρ_t 应约等于 ln(比_t) − ln(比_{t+1})（比 = 原样平移 / 真值平移）
diff = gt_log_ratio[:-1] - gt_log_ratio[1:]
both = np.isfinite(diff)
print('ln ρ 与真值算出的相邻尺度变化的相关系数 %.3f（%d 对）；真值相邻变化标准差 %.4f' % (
    np.corrcoef(log_rho[:-1][both], diff[both])[0, 1], both.sum(), diff[both].std()))

np.savez_compressed(osp.join(OUT, drive, 'masks.npz'), dynamic=dynamic, static=static, mapable=mapable)
np.savez(osp.join(OUT, drive, 'scale.npz'), log_rho=log_rho, alphas=np.array(ALPHAS),
         s=np.array([scales(a) for a in ALPHAS]), stats=stats)

# 看图：12 帧，红 = 动，黄 = 候选但被 κ 解释成静，蓝 = 不进地图（深度无效、边缘、动的外圈），原色 = 进地图
panels = []
for t in np.linspace(0, n_pairs - 1, 12).astype(int):
    image = np.array(Image.open(images[t]))[..., :3].astype(np.float32)
    excluded = ~mapable[t] & ~dynamic[t]
    image[dynamic[t]] = 0.45 * image[dynamic[t]] + 0.55 * np.array([255, 0, 0])
    image[rescued_frames[t]] = 0.5 * image[rescued_frames[t]] + 0.5 * np.array([255, 220, 0])
    image[excluded] = 0.6 * image[excluded] + 0.4 * np.array([0, 60, 255])
    panel = Image.fromarray(image.astype(np.uint8)).resize((W // 2, H // 2))
    panels.append(np.array(panel))
rows = [np.concatenate(panels[i:i + 2], axis=1) for i in range(0, 12, 2)]
Image.fromarray(np.concatenate(rows, axis=0)).save(osp.join(OUT, drive, 'mask_montage.png'))
print('已存 masks.npz、scale.npz、mask_montage.png')
