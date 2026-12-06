# 12-06 三档对比用的融合脚本：从 raw4d/fuse_raw.py（τ 传递版）拷来，只改"修正场 ratio 取多平滑"这一处，其余（传、门限、往回拉、轨迹、地图候选）没动
# 深度都写成 D = MoGe·e^ℓ，三档只差 ℓ 里"相对全帧中位的偏差"怎么取：
#   global   第 1 档：没有偏差，ℓ 只有全帧一个数（当帧 MoGe × 全帧尺度）
#   pixel    第 2 档：逐像素，传到哪个像素就用它自己的比例（fuse_raw.py 原样，输出应和 raw4d/<drive>/fused 相同）
#   layer    第 3 档带宽取无穷大的极限：每个 MoGe 深度层一个数，比第 1 档多的只是"比例可以随深度变"
#   <σ>      第 3 档：低分辨率平滑场，高斯带宽 σ 像素，只在 MoGe 深度相近的像素之间平均（分层同 layered_field）；
#            形状全用当帧 MoGe，往下传的只有这张平滑场；细缝和新出现的像素直接读这张场，不单独处理
# 读 raw4d/<drive>/ 下的 pairs、moge3_depth、masks.npz、scale.npz、traj.npz（只读），写 raw4d_levels/<drive>/<档名>/
# 第三个参数 keep（可不给，只对 layer / σ）：传来的像素除了读平滑场，自己相对平滑场的逐像素偏差再留 keep 这么多；0 = 纯第 3 档，1 ≈ 第 2 档
# 用法（seaflow3d 环境）：python fuse_levels.py <drive> <global|pixel|layer|σ> [keep]
# ---- 以下是 fuse_raw.py 原来的说明 ----
# 12-06 4D 拼接第二版的第一步："用 τ 拼"——逐像素深度沿网络光流用 τ 往下传，单目深度只管两件事：给新出现的像素初值、慢慢把长期漂移拉住
# 每个像素带一个"相对当帧 MoGe 的对数比例" ℓ（深度 D = MoGe·e^ℓ），第 0 帧 ℓ = 0。t → t+1：
#   1. 传：落点 x' = x + 光流（不取整），传过去的深度 τ(x)·D_t(x)；同一像素有多个源落到时取最近的（z 缓冲）。
#      落点处新的比例 lr = ln(τ·D_t) − ln MoGe_{t+1}(x')，MoGe 在亚像素落点上双线性取（斜面上取整一行就差百分之几），落点邻域有无效 / 深度边缘时退回最近像素
#   2. 拉：lr 拆成"全帧中位 c"（整体尺度）和"相对中位的偏差 lr − c"（局部形状），ℓ_{t+1} = (1 − 0.05)·c + (1 − β)·(lr − c)
#      整体尺度每帧往当帧 MoGe 拉 5%（把尺度锚在 MoGe 的米制上）；局部偏差按深度拉，β = 1.5 / 深度(m)，夹在 0.05–0.3——
#      MoGe 的帧间跳动随深度变大（5–10 m 约 0.8%，30–40 m 约 2.5%），τ 每帧的误差基本不随深度变（0.1–0.2%），该拉多少就是两者之比：近处多信 MoGe，远处多信 τ
#   3. 补：光流拉伸出的细缝，lr 取周围已传到像素的 lr 的局部平均——只在 MoGe 深度相近的邻居里平均
#      （按 ln 深度分 7 个软层，高斯 σ = 4 px，支撑不够退到 σ = 15 px，再不够退到全帧中位），遮挡边上前景、背景不混；
#      真的新出现的像素，lr 直接取全帧中位 c（= 当帧 MoGe × 全帧比例）
#   这两处的取法是拿双目（Fast-FoundationStereo，只当参照）核对后定的（eval_new_raw.py）：全图统一拉 5%、新像素也用局部平均时，
#   τ 传下来的深度比当帧 MoGe 差（10–20 m 中位误差 4.1% 对 2.7%），新像素差一倍多（6.3% 对 2.6%，遮挡边上邻居的比例本身不准）；改成现在这样后和当帧 MoGe 基本持平、远处一样稳
#   4. 门限：传过来的 lr 和局部平均差 > 0.2 的（光流 / τ 错、遮挡没处理对）不要，这个像素按新出现处理
# 轨迹：网络位姿的平移是"第 t 帧 MoGe 米"，乘一个倍数换到融合后的尺度再串起来；倍数取"让 τ 传过去的静态点在世界系里不动"的那个（见循环里的说明）
# 地图候选："最后一次看到的位置"——一条轨迹结束（出画、被挡住、落到 MoGe 无效处）时把它最后的世界坐标记下来；
#   要求连续跟了 ≥ 3 帧、基本没被判成动、不在深度边缘、深度 1–25 m；被别的源挤掉但深度差不到 10% 的算合并，不记
# 输出：fused/%06d.npz（depth float16、age、flag：0 = τ 传来，1 = 细缝，2 = 新出现）、fuse.npz（C、g、地图候选）；
#   打印静态点在世界系里相邻帧的位移（旧版每帧 MoGe × 全帧尺度 对 新版），以及轨迹和 oxts 的比较
import os
import os.path as osp
import sys
import time
from glob import glob

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
SRC = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
DST = '/mnt/hdd/home/linghan/tmp_uni/raw4d_levels'
BETA_GLOBAL = 0.05
GATE = 0.2
LAYER_CENTERS = np.log([3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0])
MAP_ZMAX = 25.0
MIN_AGE = 3
BINS = [1, 5, 10, 20, 30, 40]

drive, FIELD = sys.argv[1], sys.argv[2]
KEEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
TAG = {'global': 'L1_global', 'pixel': 'L2_pixel', 'layer': 'L3_layer'}.get(FIELD, 'L3_s' + FIELD) + ('k' + sys.argv[3] if len(sys.argv) > 3 else '')
date = drive[:10]
base = osp.join(SRC, drive)
out = osp.join(DST, drive, TAG)
np.seterr(divide='ignore', invalid='ignore')
with open(osp.join(RAW, date, 'calib_cam_to_cam.txt')) as f:
    P = [np.array(line.split()[1:], dtype=np.float64).reshape(3, 4) for line in f if line.startswith('P_rect_02:')][0]
fx, fy, cx, cy = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
images = sorted(glob(osp.join(RAW, date, drive, 'image_02', 'data', '*.png')))
pairs = sorted(glob(osp.join(base, 'pairs', '*.npz')))
n = len(pairs)
masks = np.load(osp.join(base, 'masks.npz'))
dynamic, static, mapable = masks['dynamic'], masks['static'], masks['mapable']
scale = np.load(osp.join(base, 'scale.npz'))
s_old = scale['s'][list(scale['alphas']).index(0.05)]
gt = np.load(osp.join(base, 'traj.npz'))['gt']
H, W = dynamic.shape[1:]
u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
os.makedirs(osp.join(out, 'fused'), exist_ok=True)


def moge(index):
    z = np.load(osp.join(base, 'moge3_depth', osp.basename(images[index])[:-4] + '.npy')).astype(np.float32)
    z[~np.isfinite(z)] = 0
    return z


def edge_of(z):
    zmax = ndimage.maximum_filter(z, 3)
    zmin = ndimage.minimum_filter(z, 3)
    return (zmin <= 0) | (zmax > 1.08 * zmin)


def backproject(x, y, depth, pose):
    pc = np.stack([(x - cx) / fx * depth, (y - cy) / fy * depth, depth], 1).astype(np.float64)
    return pc @ pose[:3, :3].T + pose[:3, 3]


def layered_field(lr, known, M, fallback):
    # lr 在 known 像素上已知；每个像素只用 MoGe 深度相近的已知邻居做高斯加权平均（软分层，层间线性插值）
    position = np.interp(np.log(np.clip(M, 1e-3, None)), LAYER_CENTERS, np.arange(len(LAYER_CENTERS)))
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, len(LAYER_CENTERS) - 1)
    w_high = (position - low).astype(np.float32)
    w_low = 1 - w_high
    num = {4: np.zeros((H, W), np.float32), 15: np.zeros((H, W), np.float32)}
    den = {4: np.zeros((H, W), np.float32), 15: np.zeros((H, W), np.float32)}
    for k in range(len(LAYER_CENTERS)):
        weight = np.where(low == k, w_low, 0) + np.where((high == k) & (high != low), w_high, 0)
        a = (weight * known).astype(np.float32)
        if a.sum() == 0:
            continue
        for sigma in (4, 15):
            num[sigma] += weight * cv2.GaussianBlur(a * lr, (0, 0), sigma)
            den[sigma] += weight * cv2.GaussianBlur(a, (0, 0), sigma)
    out = np.full((H, W), fallback, dtype=np.float32)
    out = np.where(den[15] > 0.02, num[15] / den[15], out)
    out = np.where(den[4] > 0.1, num[4] / den[4], out)
    return out


def layer_field(lr, known, M, fallback):
    # 没有空间带宽：每个 MoGe 深度层取已知像素的加权平均，像素按自己所在的两层线性插值；某层已知像素太少就用全帧中位
    position = np.interp(np.log(np.clip(M, 1e-3, None)), LAYER_CENTERS, np.arange(len(LAYER_CENTERS)))
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, len(LAYER_CENTERS) - 1)
    w_high = (position - low).astype(np.float32)
    value = np.full(len(LAYER_CENTERS), fallback, dtype=np.float32)
    for k in range(len(LAYER_CENTERS)):
        a = (np.where(low == k, 1 - w_high, 0) + np.where((high == k) & (high != low), w_high, 0)) * known
        if a.sum() > 1000:
            value[k] = (a * lr).sum() / a.sum()
    return (1 - w_high) * value[low] + w_high * value[high]


def lowres_field(lr, known, M, sigma, fallback):
    # 第 3 档的修正场：分层和 layered_field 一样，带宽换成 sigma；支撑不够（同层已知像素折合不到 30 个）退到 4·sigma，再不够退到全帧中位
    # 带宽大，先把每层缩到 1/4 再做高斯、放大回来，比全分辨率做快一个量级
    position = np.interp(np.log(np.clip(M, 1e-3, None)), LAYER_CENTERS, np.arange(len(LAYER_CENTERS)))
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, len(LAYER_CENTERS) - 1)
    w_high = (position - low).astype(np.float32)
    w_low = 1 - w_high
    small = (W // 4, H // 4)
    num = {1: np.zeros((H, W), np.float32), 4: np.zeros((H, W), np.float32)}
    den = {1: np.zeros((H, W), np.float32), 4: np.zeros((H, W), np.float32)}
    for k in range(len(LAYER_CENTERS)):
        weight = np.where(low == k, w_low, 0) + np.where((high == k) & (high != low), w_high, 0)
        a = (weight * known).astype(np.float32)
        if a.sum() == 0:
            continue
        a_small = cv2.resize(a, small, interpolation=cv2.INTER_AREA)
        b_small = cv2.resize(a * lr, small, interpolation=cv2.INTER_AREA)
        for wide in (1, 4):
            num[wide] += weight * cv2.resize(cv2.GaussianBlur(b_small, (0, 0), wide * sigma / 4), (W, H), interpolation=cv2.INTER_LINEAR)
            den[wide] += weight * cv2.resize(cv2.GaussianBlur(a_small, (0, 0), wide * sigma / 4), (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.full((H, W), fallback, dtype=np.float32)
    out = np.where(den[4] > 30 / (2 * np.pi * (4 * sigma) ** 2), num[4] / den[4], out)
    out = np.where(den[1] > 30 / (2 * np.pi * sigma ** 2), num[1] / den[1], out)
    return out


def save_frame(index, D, age, flag):
    np.savez(osp.join(out, 'fused', '%06d.npz' % index), depth=D.reshape(H, W).astype(np.float16),
             age=np.clip(age, 0, 255).astype(np.uint8).reshape(H, W), flag=flag.reshape(H, W))


# 旧版轨迹（每帧 MoGe × 全帧尺度 s_t），只用来对比
C_old = [np.eye(4)]
for t in range(n):
    T = np.load(pairs[t])['T'].copy()
    T[:3, 3] *= s_old[t]
    C_old.append(C_old[-1] @ np.linalg.inv(T))

start = time.time()
print('档位 %s → %s' % (FIELD, out), flush=True)
M = moge(0)
D = M.ravel().copy()
age = np.zeros(H * W, dtype=np.int32)
dyn = np.zeros(H * W, dtype=np.int32)
flag = np.full(H * W, 2, dtype=np.uint8)
C = [np.eye(4)]
g_all, stats = [], []
map_pos, map_col, map_end, map_depth = [], [], [], []
jump_old = {k: [] for k in range(len(BINS) - 1)}
jump_new = {k: [] for k in range(len(BINS) - 1)}
uf, vf = u.ravel(), v.ravel()
g_ratio = 1.0
scale_log = []
C_ratio = [np.eye(4)]
save_frame(0, D, age, flag)
for t in range(n):
    p = np.load(pairs[t])
    flow, tau, T = p['flow'].astype(np.float32), p['tau'].astype(np.float32).ravel(), p['T'].copy()
    image = np.array(Image.open(images[t]))[..., :3].reshape(-1, 3)
    Dm = D.reshape(H, W)

    # 1. 传
    M2 = moge(t + 1)
    edge2 = edge_of(M2)
    valid2 = (M2 > 0).ravel()
    xf, yf = uf + flow[0].ravel(), vf + flow[1].ravel()
    iu, iv = np.rint(xf).astype(np.int64), np.rint(yf).astype(np.int64)
    dyn_t = dyn + dynamic[t].ravel()
    valid = D > 0
    movable = valid & np.isfinite(tau) & (tau > 0) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    ended = valid & ~movable
    M2_sub = cv2.remap(M2, xf.reshape(H, W), yf.reshape(H, W), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()
    bad_sub = cv2.remap(((M2 <= 0) | edge2).astype(np.float32), xf.reshape(H, W), yf.reshape(H, W), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=1).ravel() > 1e-4

    # 平移尺度：网络位姿的平移是"第 t 帧 MoGe 米"，要换到融合深度的尺度。
    #   g_ratio：严格静态像素上 D_t / MoGe_t 的中位
    #   g_still：让 τ 传过去的静态点在世界系里不动的那个倍数——点在 t 帧系里的表观位移 Rᵀ·X2 − X1 沿平移方向的分量 ÷ |t|，取中位
    #   车在动（|t| ≥ 0.05 m）用 g_still，停着时它没定义，用 g_ratio
    sel = static[t] & (M > 1) & (M < 20) & (Dm > 0)
    if sel.sum() > 1000:
        g_ratio = float(np.exp(np.median(np.log(Dm[sel]) - np.log(M[sel]))))
    a = np.flatnonzero(static[t].ravel() & movable & (D > 1) & (D < 30))
    g_still = np.nan
    if len(a) > 1000 and np.linalg.norm(T[:3, 3]) >= 0.05:
        Z2 = tau[a] * D[a]
        X1 = np.stack([(uf[a] - cx) / fx * D[a], (vf[a] - cy) / fy * D[a], D[a]], 1).astype(np.float64)
        X2 = np.stack([(xf[a] - cx) / fx * Z2, (yf[a] - cy) / fy * Z2, Z2], 1).astype(np.float64)
        b = T[:3, 3] @ T[:3, :3]
        g_still = float(np.median((X2 @ T[:3, :3] - X1) @ b / (b @ b)))
    g = g_still if np.isfinite(g_still) else g_ratio
    scale_log.append((g_ratio, g_still))
    T_ratio = T.copy()
    T_ratio[:3, 3] *= g_ratio
    C_ratio.append(C_ratio[-1] @ np.linalg.inv(T_ratio))
    T[:3, 3] *= g
    C_next = C[-1] @ np.linalg.inv(T)

    src = np.flatnonzero(movable)
    lin = iv[src] * W + iu[src]
    dprop = tau[src] * D[src]
    order = np.lexsort((dprop, lin))
    lin, dprop, src = lin[order], dprop[order], src[order]
    first = np.r_[True, lin[1:] != lin[:-1]]
    winner_depth = dprop[first][np.cumsum(first) - 1]
    ended[src[~first & (dprop > 1.1 * winner_depth)]] = True
    win_lin, win_src, win_depth = lin[first], src[first], dprop[first]
    lost = ~valid2[win_lin]
    ended[win_src[lost]] = True
    win_lin, win_src, win_depth = win_lin[~lost], win_src[~lost], win_depth[~lost]
    m2_at = np.where(bad_sub[win_src], M2.ravel()[win_lin], M2_sub[win_src])
    win_lr = (np.log(win_depth) - np.log(m2_at)).astype(np.float32)

    # 3. 补（先算局部平均，门限也要用）
    lr = np.zeros(H * W, dtype=np.float32)
    lr[win_lin] = win_lr
    known = np.zeros(H * W, dtype=bool)
    known[win_lin] = True
    known &= ~edge2.ravel()
    centre = float(np.median(lr[known]))
    field = layered_field(np.clip(lr, centre - 0.3, centre + 0.3).reshape(H, W), known.reshape(H, W), M2, centre).ravel()

    # 4. 门限
    bad = np.abs(win_lr - field[win_lin]) > GATE
    win_lin, win_src, win_lr = win_lin[~bad], win_src[~bad], win_lr[~bad]
    covered = np.zeros(H * W, dtype=bool)
    covered[win_lin] = True

    # 2. 拉
    closed = ndimage.binary_closing(covered.reshape(H, W), np.ones((3, 3), dtype=bool)).ravel()
    flag2 = np.where(covered | ~valid2, 0, np.where(closed, 1, 2)).astype(np.uint8)
    if FIELD == 'pixel':
        ratio = field.copy()
        ratio[flag2 == 2] = centre
        ratio[win_lin] = win_lr
    elif FIELD == 'global':
        ratio = np.full(H * W, centre, dtype=np.float32)
    else:
        # 第 3 档：只用过了门限的传来像素（不含 MoGe 深度边缘）平均出一张宽的场，所有像素都读它
        kept = np.zeros(H * W, dtype=np.float32)
        kept[win_lin] = np.clip(win_lr, centre - 0.3, centre + 0.3)
        known3 = (covered & ~edge2.ravel()).reshape(H, W)
        ratio = (layer_field(kept.reshape(H, W), known3, M2, centre) if FIELD == 'layer' else lowres_field(kept.reshape(H, W), known3, M2, float(FIELD), centre)).ravel()
        # 两个频段分开：平滑场照常往下传，传来像素自己相对平滑场的偏差只留 KEEP（后面还要再乘 1 − β）
        ratio[win_lin] += KEEP * (win_lr - ratio[win_lin])
    beta = np.clip(1.5 / np.maximum(M2.ravel(), 1e-3), 0.05, 0.3)
    log_scale = (1 - BETA_GLOBAL) * centre + (1 - beta) * (ratio - centre)
    D2 = np.where(valid2, M2.ravel() * np.exp(log_scale), 0).astype(np.float32)
    age2 = np.zeros(H * W, dtype=np.int32)
    age2[win_lin] = age[win_src] + 1
    dyn2 = np.zeros(H * W, dtype=np.int32)
    dyn2[win_lin] = dyn_t[win_src]
    # 细缝是同一块表面被放大后插出来的像素，跟踪时长和"被判成动的次数"继承 3×3 邻居里最大的；真的新出现的从 0 算
    gap = flag2 == 1
    age2[gap] = ndimage.maximum_filter(age2.reshape(H, W), 3).ravel()[gap]
    dyn2[gap] = ndimage.maximum_filter(dyn2.reshape(H, W), 3).ravel()[gap]

    # 地图候选：这一帧结束的轨迹
    qualify = ended & (age >= MIN_AGE) & (dyn_t <= 0.2 * (age + 1)) & mapable[t].ravel() & ~edge_of(Dm).ravel() & (D > 1) & (D < MAP_ZMAX)
    index = np.flatnonzero(qualify)
    map_pos.append(backproject(uf[index], vf[index], D[index], C[-1]).astype(np.float32))
    map_col.append(image[index])
    map_end.append(np.full(len(index), t, dtype=np.int16))
    map_depth.append(D[index])

    # 静态点在世界系里相邻帧的位移（落点用亚像素位置，不受取整影响）；车在动的帧每 3 帧算一次
    if t >= 60 and t % 3 == 0:
        keep = static[t].ravel()[win_src] & ~bad_sub[win_src]
        a = win_src[keep]
        new = np.linalg.norm(backproject(xf[a], yf[a], M2_sub[a] * np.exp(log_scale[win_lin[keep]]), C_next) - backproject(uf[a], vf[a], D[a], C[-1]), axis=1)
        old = np.linalg.norm(backproject(xf[a], yf[a], s_old[t + 1] * M2_sub[a], C_old[t + 1]) - backproject(uf[a], vf[a], s_old[t] * M.ravel()[a], C_old[t]), axis=1)
        for k in range(len(BINS) - 1):
            in_bin = (D[a] >= BINS[k]) & (D[a] < BINS[k + 1])
            jump_new[k].append(new[in_bin])
            jump_old[k].append(old[in_bin])

    stats.append((valid2.sum(), (flag2 == 1).sum(), (flag2 == 2).sum(), bad.sum(), ended.sum(), len(index), np.median(age2[covered])))
    g_all.append(g)
    D, age, dyn, flag, M = D2, age2, dyn2, flag2, M2
    C.append(C_next)
    save_frame(t + 1, D, age, flag)
    if (t + 1) % 50 == 0:
        print('[%d/%d] %.0f s' % (t + 1, n, time.time() - start), flush=True)

# 最后一帧还活着的轨迹也记进地图候选（出生时刻记成 n，只在结尾俯瞰里出现）
qualify = (D > 1) & (D < 30) & (age >= MIN_AGE) & (dyn <= 0.2 * (age + 1)) & ~edge_of(D.reshape(H, W)).ravel()
index = np.flatnonzero(qualify)
image = np.array(Image.open(images[n]))[..., :3].reshape(-1, 3)
map_pos.append(backproject(uf[index], vf[index], D[index], C[-1]).astype(np.float32))
map_col.append(image[index])
map_end.append(np.full(len(index), n, dtype=np.int16))
map_depth.append(D[index])

C = np.array(C)
stats = np.array(stats, dtype=np.float64)
np.savez(osp.join(out, 'fuse.npz'), C=C, g=np.array(g_all), pos=np.concatenate(map_pos), col=np.concatenate(map_col),
         end=np.concatenate(map_end), depth=np.concatenate(map_depth), stats=stats)
moving_frames = np.arange(n) >= 60
print('车在动的帧（中位）：细缝 %.1f%%，新出现 %.2f%%（最大 %.1f%%），门限没过 %.2f%%；每帧结束的轨迹 %.0f 条，其中记进地图候选 %.0f 条；传过来的像素年龄中位 %.0f 帧' % (
    100 * np.median(stats[moving_frames, 1] / stats[moving_frames, 0]), 100 * np.median(stats[moving_frames, 2] / stats[moving_frames, 0]),
    100 * np.max(stats[moving_frames, 2] / stats[moving_frames, 0]), 100 * np.median(stats[moving_frames, 3] / stats[moving_frames, 0]),
    np.median(stats[moving_frames, 4]), np.median(stats[moving_frames, 5]), np.median(stats[moving_frames, 6])))
print('地图候选共 %d 个点；融合尺度相对 MoGe 的 g：中位 %.3f，范围 %.3f–%.3f' % (sum(len(x) for x in map_pos), np.median(g_all), np.min(g_all), np.max(g_all)))
print('静态点在世界系里相邻帧的位移（米；中位 / 90% 分位）')
print('深度档      旧版（每帧 MoGe × 全帧尺度）      新版（τ 传递）')
for k in range(len(BINS) - 1):
    A, B = np.concatenate(jump_old[k]), np.concatenate(jump_new[k])
    print('%2d–%2d m     %.3f / %.3f                     %.3f / %.3f' % (BINS[k], BINS[k + 1], np.median(A), np.percentile(A, 90), np.median(B), np.percentile(B, 90)))


def umeyama(Xs, Ys):
    mx, my = Xs.mean(0), Ys.mean(0)
    Xc, Yc = Xs - mx, Ys - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(Xs))
    Dg = np.eye(3)
    Dg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Dg @ Vt
    k = (S * np.diag(Dg)).sum() / (Xc ** 2).sum() * len(Xs)
    return k, R, my - k * R @ mx


true = gt[:n + 1, :3, 3]
step_true = np.linalg.norm(np.diff(true, axis=0), axis=1)
moving = step_true > 0.2
scale_log = np.array(scale_log)
both = np.isfinite(scale_log[:, 1])
print('平移尺度：g_ratio 与 g_still 在车动的 %d 帧上的差（ln）中位 %.4f、标准差 %.4f' % (
    both.sum(), np.median(np.log(scale_log[both, 1] / scale_log[both, 0])), np.std(np.log(scale_log[both, 1] / scale_log[both, 0]))))
for name, poses in (('旧版', np.array(C_old)), ('新版（平移尺度用 g_ratio）', np.array(C_ratio)), ('新版（车动时用 g_still，实际采用）', C)):
    ours = poses[:, :3, 3]
    ratio = np.linalg.norm(np.diff(ours, axis=0), axis=1)[moving] / step_true[moving]
    k, R, tt = umeyama(ours, true)
    ate = np.sqrt((((k * (R @ ours.T)).T + tt - true) ** 2).sum(1).mean())
    print('%s轨迹：路程 %.1f m（真值 %.1f m），逐帧平移比中位 %.3f、ln 比的 MAD·1.48 = %.4f，Sim3 ATE %.2f m（尺度 %.3f）' % (
        name, np.linalg.norm(np.diff(ours, axis=0), axis=1).sum(), step_true.sum(), np.median(ratio),
        1.4826 * np.median(np.abs(np.log(ratio) - np.median(np.log(ratio)))), ate, k))
print('共 %.0f s' % (time.time() - start))
