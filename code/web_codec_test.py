# 12-06 网页数据怎么压：对数深度量化成 13 / 14 / 16 位，三种预测（左邻差分 / 平面 a+b−c / MED），残差之字形映射后拆高低字节、zlib 9
import os.path as osp
import sys
import zlib
from glob import glob

import numpy as np

base = '/mnt/hdd/home/linghan/tmp_uni/raw4d/' + sys.argv[1]
S = 2
ZMIN, ZMAX = 1.0, 80.0


def residual(code, kind):
    c = code.astype(np.int64)
    a = np.zeros_like(c); a[:, 1:] = c[:, :-1]          # 左
    b = np.zeros_like(c); b[1:] = c[:-1]                # 上
    d = np.zeros_like(c); d[1:, 1:] = c[:-1, :-1]       # 左上
    if kind == 'left':
        pred = a.copy(); pred[1:, 0] = b[1:, 0]
    elif kind == 'plane':
        pred = a + b - d
    else:
        pred = np.where(d >= np.maximum(a, b), np.minimum(a, b), np.where(d <= np.minimum(a, b), np.maximum(a, b), a + b - d))
    pred[0, :] = a[0, :]
    pred[1:, 0] = b[1:, 0]
    r = (c - pred + 32768) % 65536 - 32768
    zz = np.where(r >= 0, 2 * r, -2 * r - 1).astype(np.uint16)
    return zz


sizes = {}
for t in (70, 100, 130, 160, 190, 220):
    z = np.load(osp.join(base, 'fused', '%06d.npz' % t))['depth'].astype(np.float32)[::S, ::S]
    ok = (z > ZMIN) & (z < ZMAX)
    for bits in (12, 13, 14, 16):
        L = 2 ** bits
        code = np.where(ok, 1 + np.round(np.log(z.clip(ZMIN, ZMAX) / ZMIN) / np.log(ZMAX / ZMIN) * (L - 2)), 0).astype(np.uint16)
        for kind in ('left', 'plane', 'med'):
            zz = residual(code, kind)
            planes = np.concatenate([(zz & 255).astype(np.uint8).ravel(), (zz >> 8).astype(np.uint8).ravel()])
            sizes.setdefault((bits, kind), []).append(len(zlib.compress(planes.tobytes(), 9)))
for (bits, kind), v in sorted(sizes.items()):
    print('%d 位  %-5s  每帧 %.1f KB' % (bits, kind, np.mean(v) / 1024))
print('13 位的量化步长 %.4f%%，14 位 %.4f%%' % (100 * np.log(ZMAX / ZMIN) / 8190, 100 * np.log(ZMAX / ZMIN) / 16382))
