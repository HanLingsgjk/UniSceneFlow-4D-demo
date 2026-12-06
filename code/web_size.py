# 12-06 估一下做成网页要多大：每帧存"彩色 JPEG + 16 位对数深度 PNG"（浏览器里按位姿反投影成点），半分辨率和全分辨率各量几帧
import os.path as osp
import sys
from glob import glob

import cv2
import numpy as np

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
base = '/mnt/hdd/home/linghan/tmp_uni/raw4d/' + sys.argv[1]
images = sorted(glob(osp.join(RAW, sys.argv[1][:10], sys.argv[1], 'image_02', 'data', '*.png')))
rows = {1: [], 2: [], 3: []}
for t in (70, 100, 130, 160, 190, 220):
    depth = np.load(osp.join(base, 'fused', '%06d.npz' % t))['depth'].astype(np.float32)
    image = cv2.imread(images[t])
    for s in rows:
        d = depth[::s, ::s]
        ok = (d > 1) & (d < 40)
        code = np.where(ok, np.clip(np.round((np.log(d.clip(1, 40)) - 0) / np.log(40) * 65534) + 1, 1, 65535), 0).astype(np.uint16)
        png = len(cv2.imencode('.png', code, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
        jpg = len(cv2.imencode('.jpg', image[::s, ::s] if s > 1 else image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
        rows[s].append((ok.sum(), png, jpg))
n = len(glob(osp.join(base, 'fused', '*.npz')))
for s, r in rows.items():
    r = np.array(r, dtype=np.float64).mean(0)
    print('每 %d 个像素取 1 个：每帧 %.0f 个点，深度 PNG %.0f KB + 彩色 JPEG %.0f KB；%d 帧共 %.1f MB（直接存点要 %.1f MB）' % (
        s, r[0], r[1] / 1024, r[2] / 1024, n, n * (r[1] + r[2]) / 2 ** 20, n * r[0] * 9 / 2 ** 20))
m = np.load(osp.join(base, 'map_tau.npz'))
print('静态地图 %d 个点，量化后约 %.1f MB' % (len(m['pos']), len(m['pos']) * 11 / 2 ** 20))
