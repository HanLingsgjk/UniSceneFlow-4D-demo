# 12-06 三档对比：raw4d/render_tau.py 的拷贝，改成读 raw4d_levels/<drive>/<档名>/ 下的融合结果（fuse_levels.py 的输出），画面说明改成第 3 档的做法，别的没动
# 用法（seaflow3d 环境）：python render_levels.py <drive> <档名> [帧号,帧号...]
# ---- 以下是 render_tau.py 原来的说明 ----
# 12-06 4D 拼接第二版的第二步：用 fuse_raw.py 的结果（τ 传递的逐像素深度、轨迹、"最后一次看到的位置"地图候选）渲染追尾视角视频
# 和第一版 render_raw.py 的区别：
#   每帧点云的深度不再是"当帧 MoGe × 全帧尺度"，而是沿网络光流用 τ 传过来的融合深度（fused/%06d.npz）
#   静态地图不再把每帧每个像素都丢进去，而是每条被跟踪的表面只在它结束（出画、被挡）时放一次，位置是最后一次看到的位置；
#     0.1 m 体素里取最后深度最小（看得最近）的那条，出生时刻 = 体素里最早结束的那条的结束帧；
#     "看穿"检查照旧（≥ 3 帧看穿且多于对得上的次数就删，去掉没判出来的动的东西），只有 1 个点的体素不画
#   上排左图多一种颜色：青色 = 这一帧新出现的像素（没有源像素，用 MoGe × 局部比例给的初值）
# 输出：frames_tau/%05d.png，ffmpeg 合成 4d_<drive>_tau.mp4（另出 1280 宽压缩版）；地图缓存 map_tau.npz
# 用法（seaflow3d 环境）：python render_tau.py <drive> [帧号,帧号...]（给帧号只渲这几帧预览；帧号 ≥ n 是结尾飞出的镜头）
import os
import os.path as osp
import subprocess
import sys
import time
from glob import glob
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from matplotlib import cm
from PIL import Image
from scipy import ndimage

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
SRC = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
DST = '/mnt/hdd/home/linghan/tmp_uni/raw4d_levels'
STRIDE = 2
VOXEL = 0.1
LIVE_ZMAX = 40.0
VIEW_W, VIEW_H, VIEW_F = 1920, 780, 1250.0
NEAR = 7.0   # 离虚拟相机 7 m 内的点不画（镜头穿过树冠、楼面时会满屏大色块）
CUT_RADIUS, CUT_HEIGHT = 20.0, 3.0   # 追尾镜头：离镜头水平 20 m 内、比当前相机高 3 m 以上的点（行道树树冠、楼上层）挖掉，不挡视线
TOP_W, TOP_H = 960, 290
TRAIL = 4
END_FLIGHT, END_HOLD = 40, 25
CHASE_BACK, CHASE_UP, CHASE_AHEAD = 14.0, 7.0, 12.0
TAU_RANGE = 0.15
ORANGE = np.array([255, 140, 0], dtype=np.float32)

drive, TAG = sys.argv[1], sys.argv[2]
preview = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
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
dynamic = np.load(osp.join(base, 'masks.npz'))['dynamic']
C = np.load(osp.join(out, 'fuse.npz'))['C']
gt = np.load(osp.join(base, 'traj.npz'))['gt']
H, W = dynamic.shape[1:]

vv, uu = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
ray = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones(uu.shape)], -1)


def fused(index):
    data = np.load(osp.join(out, 'fused', '%06d.npz' % index))
    return data['depth'].astype(np.float32), data['flag']


def edge_of(z):
    zmax = ndimage.maximum_filter(z, 3)
    zmin = ndimage.minimum_filter(z, 3)
    return (zmin <= 0) | (zmax > 1.08 * zmin)


def to_world(t, z, sel):
    pc = ray[sel] * z[::STRIDE, ::STRIDE][sel][:, None]
    return (pc @ C[t][:3, :3].T + C[t][:3, 3]).astype(np.float32)


def umeyama(Xs, Ys):
    mx, my = Xs.mean(0), Ys.mean(0)
    Xc, Yc = Xs - mx, Ys - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(Xs))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    k = (S * np.diag(D)).sum() / (Xc ** 2).sum() * len(Xs)
    return k, R, my - k * R @ mx


def build_map():
    start = time.time()
    fuse = np.load(osp.join(out, 'fuse.npz'))
    xyz, rgb, end, depth = fuse['pos'], fuse['col'], fuse['end'], fuse['depth']
    cell = np.floor(xyz / VOXEL).astype(np.int64) + 2 ** 20
    key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
    order = np.lexsort((depth, key))
    key_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, key_sorted[1:] != key_sorted[:-1]])
    best = order[starts]
    m = len(starts)
    count = np.diff(np.r_[starts, len(order)])
    pos = xyz[best].astype(np.float64)
    col = rgb[best]
    born = np.minimum.reduceat(end[order], starts)
    print('地图：%d 个候选点 → %d 个体素（%.0f s）' % (len(xyz), m, time.time() - start), flush=True)

    seen_through = np.zeros(m, dtype=np.int32)
    agree = np.zeros(m, dtype=np.int32)
    for t in range(n + 1):
        z, _ = fused(t)
        edge = edge_of(z)
        inv = np.linalg.inv(C[t])
        pc = pos @ inv[:3, :3].T + inv[:3, 3]
        zc = pc[:, 2]
        u = np.rint(fx * pc[:, 0] / zc + cx)
        v = np.rint(fy * pc[:, 1] / zc + cy)
        idx = np.nonzero((zc > 1) & (zc < 35) & (u >= 0) & (u < W) & (v >= 0) & (v < H))[0]
        ui, vi = u[idx].astype(np.int64), v[idx].astype(np.int64)
        zm = z[vi, ui]
        ok = (zm > 0) & ~edge[vi, ui]
        idx, zm = idx[ok], zm[ok]
        seen_through[idx[zm > 1.2 * zc[idx] + 0.3]] += 1
        agree[idx[np.abs(zm - zc[idx]) < 0.15 * zc[idx] + 0.1]] += 1
    carved = (seen_through >= 3) & (seen_through > agree)
    print('看穿检查删掉 %d 个体素（%.1f%%），剩 %d；只有 1 个点的体素 %d 个（%.0f s）' % (
        carved.sum(), 100 * carved.mean(), (~carved).sum(), ((count == 1) & ~carved).sum(), time.time() - start), flush=True)
    keep = ~carved & (count >= 2)
    order = np.argsort(born[keep], kind='stable')
    np.savez(osp.join(out, 'map.npz'), pos=pos[keep][order].astype(np.float32), col=col[keep][order].astype(np.uint8), born=born[keep][order])


def look_at(eye, target, up):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(-up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), eye


def splat(layers, Rv, eye, cut=None):
    # layers：(世界坐标 N×3, 颜色 N×3 浮点 0–255, 每点在物体上占的米数, 深度偏置 m)；近的点画大块，z 缓冲取最近
    # cut：(车的位置, 挖空半径)，见 CUT_RADIUS
    us, vs, zs, cs = [], [], [], []
    for xyz, col, footprint, bias in layers:
        if len(xyz) == 0:
            continue
        if cut is not None and cut[1] > 0:
            rel = xyz.astype(np.float64) - eye
            along_up = rel @ up
            horizontal2 = (rel ** 2).sum(1) - along_up ** 2
            height = (xyz.astype(np.float64) - cut[0]) @ up
            keep = ~((horizontal2 < cut[1] ** 2) & (height > CUT_HEIGHT))
            xyz, col = xyz[keep], col[keep]
            footprint = footprint[keep] if np.ndim(footprint) else footprint
        pc = (xyz.astype(np.float64) - eye) @ Rv.T
        z = pc[:, 2]
        ok = z > NEAR
        pc, z, col = pc[ok], z[ok], col[ok]
        fp = footprint[ok] if np.ndim(footprint) else footprint
        u = VIEW_F * pc[:, 0] / z + VIEW_W / 2
        v = VIEW_F * pc[:, 1] / z + VIEW_H / 2
        ok = (u > -12) & (u < VIEW_W + 12) & (v > -12) & (v < VIEW_H + 12)
        u, v, z, col = u[ok], v[ok], z[ok], col[ok]
        fp = fp[ok] if np.ndim(fp) else fp
        size = np.clip(np.ceil(1.3 * VIEW_F * fp / z), 1, 24).astype(np.int64)
        fog = (0.35 + 0.65 * np.exp(-z / 70.0))[:, None]
        col = col * fog
        for k in np.unique(size):
            sel = size == k
            off = np.arange(k) - k // 2
            du, dv = [a.ravel() for a in np.meshgrid(off, off)]
            us.append((np.floor(u[sel])[:, None] + du).ravel())
            vs.append((np.floor(v[sel])[:, None] + dv).ravel())
            zs.append(np.repeat(z[sel] + bias, len(du)))
            cs.append(np.repeat(col[sel], len(du), axis=0))
    image = np.zeros((VIEW_H * VIEW_W, 3), dtype=np.float32)
    image[:] = np.array([18, 20, 26], dtype=np.float32)
    if us:
        u, v, z, col = np.concatenate(us), np.concatenate(vs), np.concatenate(zs), np.concatenate(cs)
        ok = (u >= 0) & (u < VIEW_W) & (v >= 0) & (v < VIEW_H)
        index = torch.from_numpy((v[ok] * VIEW_W + u[ok]).astype(np.int64))
        depth = torch.from_numpy(z[ok].astype(np.float32))
        zbuf = torch.full((VIEW_H * VIEW_W,), float('inf'))
        zbuf.scatter_reduce_(0, index, depth, reduce='amin', include_self=True)
        win = (depth == zbuf[index]).numpy()
        image[index.numpy()[win]] = col[ok][win]
    return np.clip(image.reshape(VIEW_H, VIEW_W, 3), 0, 255).astype(np.uint8)


def draw_path(image, points, Rv, eye, color, thickness):
    pc = (points - eye) @ Rv.T
    for a, b in zip(pc[:-1], pc[1:]):
        if a[2] < 0.5 or b[2] < 0.5:
            continue
        pa = (int(VIEW_F * a[0] / a[2] + VIEW_W / 2), int(VIEW_F * a[1] / a[2] + VIEW_H / 2))
        pb = (int(VIEW_F * b[0] / b[2] + VIEW_W / 2), int(VIEW_F * b[1] / b[2] + VIEW_H / 2))
        if max(abs(pa[0]), abs(pa[1]), abs(pb[0]), abs(pb[1])) > 20000:
            continue
        cv2.line(image, pa, pb, color, thickness, cv2.LINE_AA)


def draw_frustum(image, pose, Rv, eye, color):
    d = 1.5
    corners = np.array([[(0 - cx) / fx * d, (0 - cy) / fy * d, d], [(W - cx) / fx * d, (0 - cy) / fy * d, d],
                        [(W - cx) / fx * d, (H - cy) / fy * d, d], [(0 - cx) / fx * d, (H - cy) / fy * d, d]])
    world = corners @ pose[:3, :3].T + pose[:3, 3]
    center = pose[:3, 3]
    for corner in world:
        draw_path(image, np.stack([center, corner]), Rv, eye, color, 2)
    draw_path(image, np.concatenate([world, world[:1]]), Rv, eye, color, 2)


def text(image, string, org, scale=0.7, color=(235, 235, 235)):
    cv2.putText(image, string, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, string, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def frame_layers(t):
    # 第 t 帧：当前帧全部有效像素（融合深度）+ 前几帧动的点拖影
    z, flag = fused(t)
    edge = edge_of(z)
    image = np.array(Image.open(images[t]))[..., :3]
    zs = z[::STRIDE, ::STRIDE]
    sel = ~edge[::STRIDE, ::STRIDE] & (zs > 1) & (zs < LIVE_ZMAX)
    col = image[::STRIDE, ::STRIDE][sel].astype(np.float32)
    moving = dynamic[t][::STRIDE, ::STRIDE][sel]
    col[moving] = 0.5 * col[moving] + 0.5 * ORANGE
    footprint = np.maximum(STRIDE * zs[sel] / fx, 0.5 * VOXEL)
    layers = [(to_world(t, z, sel), col, footprint, -0.3)]
    for back in range(1, TRAIL + 1):
        if t - back < 0:
            break
        zb, _ = fused(t - back)
        edge_b = edge_of(zb)
        zbs = zb[::STRIDE, ::STRIDE]
        selb = dynamic[t - back][::STRIDE, ::STRIDE] & ~edge_b[::STRIDE, ::STRIDE] & (zbs > 1) & (zbs < LIVE_ZMAX)
        image_b = np.array(Image.open(images[t - back]))[::STRIDE, ::STRIDE, :3][selb].astype(np.float32)
        fade = 0.75 - 0.15 * back
        layers.append((to_world(t - back, zb, selb), fade * (0.4 * image_b + 0.6 * ORANGE), np.maximum(STRIDE * zbs[selb] / fx, 0.5 * VOXEL), -0.2))
    return layers, image, flag


def top_row(t, image, flag):
    left = image.astype(np.float32).copy()
    fresh = ndimage.binary_dilation(flag == 2) & ~dynamic[t] & (t > 0)  # 第 0 帧全是新像素，不标
    left[fresh] = 0.35 * left[fresh] + 0.65 * np.array([0, 230, 255])
    left[dynamic[t]] = 0.45 * left[dynamic[t]] + 0.55 * np.array([255, 40, 0])
    left = cv2.resize(left.astype(np.uint8), (TOP_W, TOP_H), interpolation=cv2.INTER_AREA)
    tau = np.load(pairs[t])['tau'].astype(np.float32)
    log_tau = np.clip(np.log(tau) / TAU_RANGE, -1, 1)
    right = (cm.RdBu_r(0.5 + 0.5 * np.nan_to_num(log_tau))[..., :3] * 255).astype(np.uint8)
    right[~np.isfinite(log_tau)] = 40
    right = cv2.resize(right, (TOP_W, TOP_H), interpolation=cv2.INTER_AREA)
    text(left, 'input frame %d (moving: red, newly visible: cyan)' % t, (12, 28))
    text(right, 'network tau = Z2/Z1  (blue: approaching, red: receding, |ln tau| <= %.2f)' % TAU_RANGE, (12, 28))
    return np.concatenate([left, right], axis=1)


# 相机路径：位置、朝向平滑后放到车后上方
up = -C[:, :3, 1].mean(0)
up /= np.linalg.norm(up)
pos_s = ndimage.gaussian_filter1d(C[:, :3, 3], 4, axis=0, mode='nearest')
fwd_s = ndimage.gaussian_filter1d(C[:, :3, 2], 6, axis=0, mode='nearest')
fwd_s -= (fwd_s @ up)[:, None] * up
fwd_s /= np.linalg.norm(fwd_s, axis=1, keepdims=True)
chase_eye = pos_s - CHASE_BACK * fwd_s + CHASE_UP * up
chase_target = pos_s + CHASE_AHEAD * fwd_s
center = C[:, :3, 3].mean(0)
extent = np.linalg.norm(C[:, :3, 3] - center, axis=1).max()
mean_fwd = fwd_s.mean(0)
mean_fwd /= np.linalg.norm(mean_fwd)
side = np.cross(mean_fwd, up)
# 结尾俯瞰：从右侧上方 55° 看整条路，行车方向在画面里从左到右
over_distance = 1.15 * extent / np.tan(np.arctan(VIEW_W / 2 / VIEW_F))
over_eye = center + over_distance * (np.cos(np.radians(55)) * side + np.sin(np.radians(55)) * up)
over_target = center

ours = C[:, :3, 3]
k, R_gt, t_gt = umeyama(gt[:len(C), :3, 3], ours)
gt_aligned = (k * (R_gt @ gt[:len(C), :3, 3].T)).T + t_gt
k_ours, R_ours, t_ours = umeyama(ours, gt[:len(C), :3, 3])
ate = np.sqrt((((k_ours * (R_ours @ ours.T)).T + t_ours - gt[:len(C), :3, 3]) ** 2).sum(1).mean())
length_ours = np.linalg.norm(np.diff(ours, axis=0), axis=1).sum()
length_gt = np.linalg.norm(np.diff(gt[:len(C), :3, 3], axis=0), axis=1).sum()
summary = 'trajectory vs oxts: path %.1f m (MoGe metric) vs %.1f m;  after Sim3 alignment ATE %.2f m' % (length_ours, length_gt, ate)


def render(index):
    if index < n:
        t = index
        Rv, eye = look_at(chase_eye[t], chase_target[t], up)
        layers, image, flag = frame_layers(t)
        count = np.searchsorted(MAP['born'], t, side='left')
        layers.append((MAP['pos'][:count], 0.85 * MAP['col'][:count].astype(np.float32), VOXEL, 0.0))
        view = splat(layers, Rv, eye, cut=(pos_s[t], CUT_RADIUS))
        draw_path(view, gt_aligned[:t + 1], Rv, eye, (60, 220, 90), 2)
        draw_path(view, ours[:t + 1], Rv, eye, (255, 50, 50), 2)
        draw_frustum(view, C[t], Rv, eye, (255, 255, 255))
        top = top_row(t, image, flag)
    else:
        t = n - 1
        a = min((index - n) / END_FLIGHT, 1.0)
        a = a * a * (3 - 2 * a)
        Rv, eye = look_at((1 - a) * chase_eye[t] + a * over_eye, (1 - a) * chase_target[t] + a * over_target, up)
        layers = [(MAP['pos'], 0.85 * MAP['col'].astype(np.float32), VOXEL, 0.0)]
        view = splat(layers, Rv, eye, cut=(pos_s[t], CUT_RADIUS * (1 - a)))
        draw_path(view, gt_aligned, Rv, eye, (60, 220, 90), 2)
        draw_path(view, ours, Rv, eye, (255, 50, 50), 2)
        draw_frustum(view, C[t], Rv, eye, (255, 255, 255))
        top = top_row(t, np.array(Image.open(images[t]))[..., :3], fused(t)[1])
        text(view, summary, (16, 156), 0.65, (255, 230, 120))
    text(view, 'UniSceneFlow (ablation-final weights), monocular, no GT used. Depth = MoGe-3 of the current frame x a low-resolution correction field;', (16, 34), 0.7)
    text(view, 'the field is carried frame to frame by the network tau along its flow and pulled back to MoGe-3 by 5% (far) to 30% (near) per frame', (16, 64), 0.7)
    text(view, 'static map = last seen position of each tracked surface    live frame    moving objects (orange, with trail)', (16, 96), 0.65)
    text(view, 'red: network trajectory    green: oxts GPS/IMU (Sim3-aligned, for reference)', (16, 126), 0.65)
    text(view, '%s   frame %d / %d' % (drive, t, n - 1), (16, VIEW_H - 20), 0.65)
    frame = np.concatenate([top, view], axis=0)
    cv2.imwrite(osp.join(out, 'frames', '%05d.png' % index), np.ascontiguousarray(frame[..., ::-1]))
    return index


def init_worker():
    torch.set_num_threads(2)


if __name__ == '__main__':
    if not osp.exists(osp.join(out, 'map.npz')):
        build_map()
    MAP = dict(np.load(osp.join(out, 'map.npz')))
    print('地图体素 %d；Sim3 对齐 oxts → 网络轨迹尺度 %.3f' % (len(MAP['pos']), k), flush=True)
    os.makedirs(osp.join(out, 'frames'), exist_ok=True)
    indices = preview if preview is not None else list(range(n + END_FLIGHT + END_HOLD))
    start = time.time()
    if preview is not None:
        torch.set_num_threads(8)
        for index in indices:
            render(index)
            print('渲完第 %d 帧（累计 %.1f s）' % (index, time.time() - start), flush=True)
    else:
        with Pool(16, initializer=init_worker) as pool:
            for done, index in enumerate(pool.imap_unordered(render, indices), start=1):
                if done % 50 == 0:
                    print('[%d/%d] %.1f s' % (done, len(indices), time.time() - start), flush=True)
        video = osp.join(out, '4d_%s_%s.mp4' % (drive, TAG))
        pattern = osp.join(out, 'frames', '%05d.png')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '10', '-i', pattern,
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'slow', video], check=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '10', '-i', pattern, '-vf', 'scale=1280:-2',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '25', '-preset', 'slow', video[:-4] + '_1280.mp4'], check=True)
        print('视频：%s（%.1f s）' % (video, time.time() - start), flush=True)
