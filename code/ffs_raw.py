# 12-06 给 KITTI raw 的一段出 Fast-FoundationStereo 双目视差，只当评价用的参照（拼接本身不用双目）
# 每帧出左目视差 disp_l 和右目视差 disp_r（把左右图水平翻转、对调后再跑一次，翻回来），右目视差用来做左右一致性检查
# 输出：raw4d/<drive>/ffs/%06d.npz（disp_l、disp_r，float16）
# 用法（ffs 环境）：CUDA_VISIBLE_DEVICES=3 /mnt/hdd/home/linghan/venvs/ffs/bin/python -B ffs_raw.py <drive>
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

FFS = '/mnt/hdd/home/linghan/Fast-FoundationStereo'
RAW = '/mnt/hdd/hanling/sceneflow_data/KITTI_raw'
OUT = '/mnt/hdd/home/linghan/tmp_uni/raw4d'
sys.path.insert(0, FFS)
from core.utils.utils import InputPadder  # noqa: E402
from Utils import AMP_DTYPE  # noqa: E402

drive = sys.argv[1]
date = drive[:10]
torch.cuda.set_per_process_memory_fraction(0.2)  # 卡上还有别的训练，自己最多用约 9 GB
torch.autograd.set_grad_enabled(False)
model = torch.load('%s/weights/weights/23-36-37/model_best_bp2_serialize.pth' % FFS, map_location='cpu', weights_only=False)
model.args.valid_iters = 8
model.args.max_disp = 192
model.cuda().eval()
out_dir = os.path.join(OUT, drive, 'ffs')
os.makedirs(out_dir, exist_ok=True)


def run(image0, image1):
    tensor0 = torch.as_tensor(image0.copy()).cuda().float()[None].permute(0, 3, 1, 2)
    tensor1 = torch.as_tensor(image1.copy()).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(tensor0.shape, divis_by=32, force_square=False)
    tensor0, tensor1 = padder.pad(tensor0, tensor1)
    with torch.amp.autocast('cuda', enabled=True, dtype=AMP_DTYPE):
        disp = model.forward(tensor0, tensor1, iters=8, test_mode=True, optimize_build_volume='pytorch1')
    return padder.unpad(disp.float()).cpu().numpy().reshape(image0.shape[:2])


lefts = sorted(glob.glob(os.path.join(RAW, date, drive, 'image_02', 'data', '*.png')))
start = time.time()
for index, left in enumerate(lefts):
    image0 = cv2.imread(left)[:, :, ::-1]
    image1 = cv2.imread(left.replace('image_02', 'image_03'))[:, :, ::-1]
    disp_l = run(image0, image1)
    disp_r = run(image1[:, ::-1], image0[:, ::-1])[:, ::-1]
    np.savez(os.path.join(out_dir, '%06d.npz' % index), disp_l=disp_l.astype(np.float16), disp_r=disp_r.astype(np.float16))
    if (index + 1) % 50 == 0:
        print('[%d/%d] %.0f s' % (index + 1, len(lefts), time.time() - start), flush=True)
print('共 %d 帧，%.0f s，显存峰值 %.1f GB' % (len(lefts), time.time() - start, torch.cuda.max_memory_allocated() / 2 ** 30))
