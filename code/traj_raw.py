# 12-06 把网络逐对解出的背景位姿串成相机轨迹，和 KITTI raw 的 oxts（GPS/IMU）真值比
# 串法：世界系 = 第 0 帧相机系；网络给 X_{t+1} = T_t · X_t，所以相机到世界 C_{t+1} = C_t · inv(T_t)
# 尺度：T_t 的平移是第 t 帧 MoGe 米（infer_raw.py 已换算），这里每对直接用，不做帧间尺度传递（只看网络 + MoGe 原样的尺度）
# 真值：devkit 的 oxts 转位姿（墨卡托），再经 imu→velo→cam0→矫正→cam2 外参变到第 2 号相机系
# 用法：python traj_raw.py <drive>；输出 traj.npz、traj_topdown.png，打印误差
import os.path as osp
import sys
from glob import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
OUT = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
drive = sys.argv[1]
date = drive[:10]


def read_calib(path):
    data = {}
    with open(path) as f:
        for line in f:
            key, value = line.split(':', 1)
            try:
                data[key] = np.array(value.split(), dtype=np.float64)
            except ValueError:
                pass
    return data


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = t.reshape(3)
    return T


cam = read_calib(osp.join(RAW, date, 'calib_cam_to_cam.txt'))
velo_imu = read_calib(osp.join(RAW, date, 'calib_imu_to_velo.txt'))
cam_velo = read_calib(osp.join(RAW, date, 'calib_velo_to_cam.txt'))
T_velo_imu = rigid(velo_imu['R'], velo_imu['T'])
T_cam0_velo = rigid(cam_velo['R'], cam_velo['T'])
R_rect = np.eye(4)
R_rect[:3, :3] = cam['R_rect_00'].reshape(3, 3)
P2 = cam['P_rect_02'].reshape(3, 4)
T_cam2_rect0 = np.eye(4)
T_cam2_rect0[0, 3] = P2[0, 3] / P2[0, 0]
T_cam_imu = T_cam2_rect0 @ R_rect @ T_cam0_velo @ T_velo_imu

oxts = np.array([np.loadtxt(p)[:6] for p in sorted(glob(osp.join(RAW, date, drive, 'oxts', 'data', '*.txt')))])
er = 6378137.0
scale = np.cos(oxts[0, 0] * np.pi / 180.0)
gt = []
for lat, lon, alt, roll, pitch, yaw in oxts:
    t = np.array([scale * lon * np.pi * er / 180.0, scale * er * np.log(np.tan((90.0 + lat) * np.pi / 360.0)), alt])
    cx, sx, cy, sy, cz, sz = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    gt.append(rigid(Rz @ Ry @ Rx, t))
gt = [T_cam_imu @ np.linalg.inv(gt[0]) @ g @ np.linalg.inv(T_cam_imu) for g in gt]   # 第 t 帧相机系 → 第 0 帧相机系

pairs = sorted(glob(osp.join(OUT, drive, 'pairs', '*.npz')))
C = [np.eye(4)]
for p in pairs:
    C.append(C[-1] @ np.linalg.inv(np.load(p)['T']))
n = len(C)
ours = np.array([c[:3, 3] for c in C])
true = np.array([g[:3, 3] for g in gt[:n]])

step_ours = np.linalg.norm(np.diff(ours, axis=0), axis=1)
step_true = np.linalg.norm(np.diff(true, axis=0), axis=1)
moving = step_true > 0.2
ratio = step_ours[moving] / step_true[moving]
rot_err = []
for k in range(n - 1):
    rel_ours = np.linalg.inv(C[k]) @ C[k + 1]
    rel_true = np.linalg.inv(gt[k]) @ gt[k + 1]
    d = np.linalg.inv(rel_true) @ rel_ours
    rot_err.append(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))


def umeyama(X, Y, with_scale):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (Xc ** 2).sum() * len(X) if with_scale else 1.0
    return s, R, my - s * R @ mx


for with_scale in (False, True):
    s, R, t = umeyama(ours, true, with_scale)
    aligned = (s * (R @ ours.T)).T + t
    ate = np.sqrt(((aligned - true) ** 2).sum(1).mean())
    print('%s：ATE %.2f m，最大 %.2f m，尺度 %.3f' % ('Sim3 对齐' if with_scale else 'SE3 对齐（不改尺度）', ate, np.linalg.norm(aligned - true, axis=1).max(), s))
print('真值路程 %.1f m，网络 %.1f m（比 %.3f）；终点误差（不对齐）%.2f m' % (step_true.sum(), step_ours.sum(), step_ours.sum() / step_true.sum(), np.linalg.norm(ours[-1] - true[-1])))
print('逐帧平移比（车在动的 %d 帧）：中位 %.3f，四分位 %.3f–%.3f；逐帧相对转角误差中位 %.3f°，最大 %.2f°' % (
    moving.sum(), np.median(ratio), np.percentile(ratio, 25), np.percentile(ratio, 75), np.median(rot_err), np.max(rot_err)))
np.savez(osp.join(OUT, drive, 'traj.npz'), C=np.array(C), gt=np.array(gt[:n]))

s, R, t = umeyama(ours, true, False)
aligned = (R @ ours.T).T + t
plt.figure(figsize=(6, 6))
plt.plot(true[:, 0], true[:, 2], 'k-', lw=2, label='oxts GPS/IMU')
plt.plot(aligned[:, 0], aligned[:, 2], 'r-', lw=1.5, label='network pose (SE3 aligned, no scale)')
plt.axis('equal')
plt.legend()
plt.xlabel('x (m)')
plt.ylabel('z (m)')
plt.title(drive)
plt.savefig(osp.join(OUT, drive, 'traj_topdown.png'), dpi=110, bbox_inches='tight')
