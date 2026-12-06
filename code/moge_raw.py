# 12-06 给一段 KITTI raw（image_02）算 MoGe-3 深度，设置和训练数据完全一样：直接用 monorigid/precompute_moge3.py 里的读图、视场角、存盘函数，
# model.infer 参数同那边（resolution_level 9、refine_steps 3、fp16、apply_mask），水平视场角由这一天标定的 P_rect_02 的 fx 换算
# 输出 float16 npy，inf 为无效；放在 tmp_uni/raw4d/<drive>/moge3_depth/，不往数据集目录里写
# 用法（moge3 环境）：python moge_raw.py <drive，如 2011_09_26_drive_0106_sync>
import os.path as osp
import sys
import time
from glob import glob

import numpy as np
import torch

sys.path.insert(0, '/mnt/hdd/home/linghan/SEAFLOW3D/monorigid')
from precompute_moge3 import fov_x_from_fx, load_image, save_depth_atomic   # noqa: E402

RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
OUT = '/mnt/hdd/home/linghan/tmp_uni/raw4d'


def read_p_rect_02(calib_path):
    with open(calib_path) as f:
        for line in f:
            if line.startswith('P_rect_02:'):
                return np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)
    raise RuntimeError('P_rect_02 not found in %s' % calib_path)


drive = sys.argv[1]
date = drive[:10]
P = read_p_rect_02(osp.join(RAW, date, 'calib_cam_to_cam.txt'))
images = sorted(glob(osp.join(RAW, date, drive, 'image_02', 'data', '*.png')))
print('%s：%d 帧，fx %.4f' % (drive, len(images), P[0, 0]), flush=True)

from moge.model.v3 import MoGeModel   # noqa: E402

device = torch.device('cuda')
model = MoGeModel.from_pretrained('Ruicheng/moge-3-vitl').to(device).eval()
start = time.time()
for index, image_path in enumerate(images):
    out_path = osp.join(OUT, drive, 'moge3_depth', osp.basename(image_path)[:-4] + '.npy')
    image = load_image(image_path, device)
    output = model.infer(image, fov_x=fov_x_from_fx(P[0, 0], image.shape[-1]), resolution_level=9, refine_steps=3, use_fp16=True, apply_mask=True)
    depth = output['depth'].float().cpu().numpy()
    if depth.shape != tuple(image.shape[-2:]):
        raise RuntimeError('depth shape %s != image shape %s' % (depth.shape, tuple(image.shape[-2:])))
    save_depth_atomic(depth, out_path)
    if (index + 1) % 50 == 0 or index + 1 == len(images):
        print('[%d/%d] %.2f s/帧，无效 %.1f%%，有效深度中位 %.1f m' % (index + 1, len(images), (time.time() - start) / (index + 1),
              100.0 * np.mean(~np.isfinite(depth)), np.median(depth[np.isfinite(depth)])), flush=True)
