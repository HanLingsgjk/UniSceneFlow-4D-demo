# 12-06 用双目（Fast-FoundationStereo，只当参照）比几档融合深度，口径和 raw4d/eval_new_raw.py 一样：
#   参照 Zs = fx·B / (视差 + 0.85 px)，只用左右一致（差 < 1 px）的像素；动的东西（外扩 4 px）不算
#   每帧每档各对齐一个整体尺度：在"第 2 档里 τ 传来、可进地图、3–25 m"的像素上取 ln(D/Zs) 的中位 c，误差 = ln D − ln Zs − c
#   像素分类（τ 传来 / 细缝 / 新出现）统一取第 2 档（L2_pixel）的 flag，各档在同一批像素上比；MoGe 一列 = 当帧 MoGe × 对到双目的全帧尺度
#   逐像素误差只在车动起来以后每 3 帧取一帧（同 eval_new_raw.py）；整体尺度 c 每帧都算，看它相邻帧之间跳多少
# 用法（seaflow3d 环境）：python eval_levels.py <drive> <档名> [<档名> ...]
import os.path as osp
import sys
import time
from glob import glob

import cv2
import numpy as np
from scipy import ndimage

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
SRC = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
DST = '/mnt/hdd/home/linghan/tmp_uni/raw4d_levels'
OFFSET = 0.85
BINS = [1, 5, 10, 20, 30, 40]
SETS = ['全部', 'τ 传来', '细缝', '新出现']

drive, tags = sys.argv[1], sys.argv[2:]
date = drive[:10]
base = osp.join(SRC, drive)
np.seterr(divide='ignore', invalid='ignore')
with open(osp.join(RAW, date, 'calib_cam_to_cam.txt')) as f:
    rows = {line.split(':')[0]: np.array(line.split()[1:], dtype=np.float64) for line in f if line.startswith('P_rect_0')}
P2, P3 = rows['P_rect_02'].reshape(3, 4), rows['P_rect_03'].reshape(3, 4)
fxB = P2[0, 3] - P3[0, 3]
images = sorted(glob(osp.join(RAW, date, drive, 'image_02', 'data', '*.png')))
masks = np.load(osp.join(base, 'masks.npz'))
dynamic, mapable = masks['dynamic'], masks['mapable']
scale = np.load(osp.join(base, 'scale.npz'))
s_old = scale['s'][list(scale['alphas']).index(0.05)]
n = len(dynamic)
H, W = dynamic.shape[1:]
u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
names = tags + ['MoGe']


def moge(index):
    z = np.load(osp.join(base, 'moge3_depth', osp.basename(images[index])[:-4] + '.npy')).astype(np.float32)
    z[~np.isfinite(z)] = 0
    return z


def fused(tag, index):
    return np.load(osp.join(DST, drive, tag, 'fused', '%06d.npz' % index))


errors = {(name, k): [] for name in names for k in range(len(BINS) - 1)}
kinds = {k: [] for k in range(len(BINS) - 1)}
c_all = {name: [] for name in names}
moving_errors = {name: [] for name in names}
frame_median = {name: [] for name in names}
start = time.time()
for f in range(1, n):
    flag = fused('L2_pixel', f)['flag']
    depth = {tag: fused(tag, f)['depth'].astype(np.float32) for tag in tags}
    depth['MoGe'] = moge(f)
    s = np.load(osp.join(base, 'ffs', '%06d.npz' % f))
    dl, dr = s['disp_l'].astype(np.float32), s['disp_r'].astype(np.float32)
    dr_at = cv2.remap(dr, u - dl, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1000)
    Zs = fxB / (dl + OFFSET)
    usable = (np.abs(dl - dr_at) < 1.0) & (dl > 1.0)
    for name in names:
        usable &= depth[name] > 0
    ok = usable & ~ndimage.binary_dilation(dynamic[f], iterations=4)
    # 动的物体单独看：尺度仍用静态参照像素对齐，所以这里的误差是"动的物体相对静态场景的深度"错多少
    moving = usable & dynamic[f] & (Zs >= 1) & (Zs < 40)
    ref = ok & (flag == 0) & mapable[f] & (Zs > 3) & (Zs < 25)
    sampled = f - 1 >= 60 and (f - 1) % 3 == 0
    for name in names:
        signed = np.log(depth[name]) - np.log(Zs)
        c = np.median(signed[ref])
        c_all[name].append(c)
        if sampled:
            for k in range(len(BINS) - 1):
                errors[(name, k)].append((signed - c)[ok & (Zs >= BINS[k]) & (Zs < BINS[k + 1])])
            moving_errors[name].append((signed - c)[moving])
            frame_median[name].append(np.median(np.abs((signed - c)[ok & (Zs >= 1) & (Zs < 40)])))
    if sampled:
        for k in range(len(BINS) - 1):
            kinds[k].append(flag[ok & (Zs >= BINS[k]) & (Zs < BINS[k + 1])])
    if f % 50 == 0:
        print('[%d/%d] %.0f s' % (f, n - 1, time.time() - start), flush=True)

errors = {key: np.concatenate(value) for key, value in errors.items()}
kinds = {k: np.concatenate(value) for k, value in kinds.items()}
print('对双目的相对误差 |Δln|，每帧每档各对齐一个整体尺度；每格：中位 / 90% 分位（%）。列：' + ' | '.join(names))
for index, title in enumerate(SETS):
    print('%s 像素' % title)
    for k in range(len(BINS) - 1):
        sel = np.ones(len(kinds[k]), dtype=bool) if index == 0 else kinds[k] == index - 1
        cells = ['%5.2f / %5.2f' % (100 * np.median(np.abs(errors[(name, k)][sel])), 100 * np.percentile(np.abs(errors[(name, k)][sel]), 90)) for name in names]
        print('  %2d–%2d m (%8d)   ' % (BINS[k], BINS[k + 1], sel.sum()) + '   |   '.join(cells))
    merged = {name: np.concatenate([errors[(name, k)][np.ones(len(kinds[k]), dtype=bool) if index == 0 else kinds[k] == index - 1] for k in range(len(BINS) - 1)]) for name in names}
    print('   1–40 m (%8d)   ' % len(merged[names[0]]) + '   |   '.join('%5.2f / %5.2f' % (100 * np.median(np.abs(merged[name])), 100 * np.percentile(np.abs(merged[name]), 90)) for name in names))
print('全部像素：带符号的中位偏差（%），正 = 比双目远')
for k in range(len(BINS) - 1):
    print('  %2d–%2d m   ' % (BINS[k], BINS[k + 1]) + '   |   '.join('%+5.2f' % (100 * np.median(errors[(name, k)])) for name in names))

moving_errors = {name: np.abs(np.concatenate(value)) for name, value in moving_errors.items()}
print('动的物体（1–40 m，%d 个像素）：中位 / 90%% 分位（%%）' % len(moving_errors[names[0]]))
print('   ' + '   |   '.join('%5.2f / %5.2f' % (100 * np.median(moving_errors[name]), 100 * np.percentile(moving_errors[name], 90)) for name in names))
# 像素合在一起算会被同一帧里成片相关的误差带着走，再按帧配对看一遍：每帧一个中位误差（全部像素，1–40 m）
frame_median = {name: np.array(value) for name, value in frame_median.items()}
print('按帧配对（%d 帧）：每帧中位误差的平均（%%），以及比 L1_global、L2_pixel 好的帧数' % len(frame_median[names[0]]))
for name in names:
    print('  %-14s %.2f      %3d      %3d' % (name, 100 * frame_median[name].mean(), (frame_median[name] < frame_median['L1_global']).sum(), (frame_median[name] < frame_median['L2_pixel']).sum()))

# 整体尺度相对双目稳不稳：c 的相邻帧之差（ln，×100），只看车动起来以后（f ≥ 61）；旧 demo 的尺度 = MoGe 的 c 加上它自己串的 ln s
c_all = {name: np.array(value) for name, value in c_all.items()}
c_all['旧 demo（MoGe × 位姿串的尺度）'] = c_all['MoGe'] + np.log(s_old[1:n])
print('整体尺度相对双目：相邻帧之差的 1.48·MAD / 标准差（%），以及 c 本身在车动的帧里的标准差（%）')
for name, c in c_all.items():
    step = np.diff(c[60:])
    print('  %-28s %.2f / %.2f      %.2f' % (name, 148.26 * np.median(np.abs(step - np.median(step))), 100 * step.std(), 100 * c[60:].std()))
print('共 %.0f s' % (time.time() - start))
