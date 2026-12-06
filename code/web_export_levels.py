# 12-06 三档对比：raw4d/web_export.py 的拷贝，改成经 render_levels.py 读 raw4d_levels/<drive>/<档名>/ 下的融合结果和地图，
# 写到 raw4d_levels/<drive>/<档名>/web/data/；数据格式没动，网页查看器（raw4d_demo/viewer/index.html）原样能读
# 用法（seaflow3d 环境）：python web_export_levels.py <drive> <档名>
# ---- 以下是 web_export.py 原来的说明 ----
# 12-06 把 τ 拼接的结果导出成网页查看器（raw4d_demo/viewer/index.html）要读的数据
# 每帧（每 2 个像素取 1 个，621×188）：
#   彩色 JPEG；
#   深度：对数量化成 13 位码（1–80 m，步长 0.05%；0 = 无效），MED 预测（JPEG-LS 那个：看左、上、左上）的残差做之字形映射、拆高低字节；
#   τ：ln τ 截到 ±0.15 量化成 8 位，左邻差分；
#   标记字节：1 = 动的，2 = 新出现，4 = 光流拉伸的细缝，8 = 深度边缘
#   深度 / τ / 标记四个平面拼起来 gzip（浏览器用 DecompressionStream 解）
# 静态地图：坐标按包围盒量化成 16 位，按"出生帧"排好序，另给每帧该画前多少个点
# 所有二进制都包成 base64 写进 .js（R4D.add(名字, "...")），这样双击 index.html（file://）也能读，不需要起服务
# 相机、轨迹、俯瞰机位等和视频一致，直接取 render_tau.py 里算好的
# 用法（seaflow3d 环境）：python web_export.py <drive>   → raw4d/<drive>/web/data/
import base64
import gzip
import importlib
import json
import os
import os.path as osp
import sys

import cv2
import numpy as np

drive, TAG = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], drive, TAG]
m = importlib.import_module('render_levels')
S = 2
ZMIN, ZMAX, LEVELS = 1.0, 80.0, 8192
PER_CHUNK = 12
n = m.n
out_dir = osp.join(m.out, 'web', 'data')
os.makedirs(out_dir, exist_ok=True)


def med_residual(code):
    c = code.astype(np.int64)
    a = np.zeros_like(c); a[:, 1:] = c[:, :-1]
    b = np.zeros_like(c); b[1:] = c[:-1]
    d = np.zeros_like(c); d[1:, 1:] = c[:-1, :-1]
    pred = np.where(d >= np.maximum(a, b), np.minimum(a, b), np.where(d <= np.minimum(a, b), np.maximum(a, b), a + b - d))
    pred[0, :] = a[0, :]
    pred[1:, 0] = b[1:, 0]
    r = (c - pred + 32768) % 65536 - 32768
    return np.where(r >= 0, 2 * r, -2 * r - 1).astype(np.uint16)


def med_decode(zz):
    # 和网页里的解码写法一样，导出时拿一帧核对用
    h, w = zz.shape
    out = np.zeros((h, w), dtype=np.int64)
    for i in range(h):
        for j in range(w):
            if i == 0:
                pred = 0 if j == 0 else out[i, j - 1]
            elif j == 0:
                pred = out[i - 1, j]
            else:
                a, b, d = out[i, j - 1], out[i - 1, j], out[i - 1, j - 1]
                pred = min(a, b) if d >= max(a, b) else (max(a, b) if d <= min(a, b) else a + b - d)
            z = int(zz[i, j])
            r = -((z + 1) >> 1) if z & 1 else z >> 1
            out[i, j] = (pred + r) & 0xFFFF
    return out


def left_delta(code):
    c = code.astype(np.int64)
    prev = np.zeros_like(c)
    prev[:, 1:] = c[:, :-1]
    prev[1:, 0] = c[:-1, 0]
    return ((c - prev) % 256).astype(np.uint8)


def write_js(name, key, blob):
    with open(osp.join(out_dir, name), 'w') as f:
        f.write('R4D.add(%s,"%s");\n' % (json.dumps(key), base64.b64encode(blob).decode()))


frames, chunk, chunk_index, total = [], b'', 0, 0
for t in range(n):
    z, flag = m.fused(t)
    edge = m.edge_of(z)
    zs = z[::S, ::S]
    ok = (zs > ZMIN) & (zs < ZMAX)
    code = np.where(ok, 1 + np.round(np.log(zs.clip(ZMIN, ZMAX) / ZMIN) / np.log(ZMAX / ZMIN) * (LEVELS - 2)), 0).astype(np.uint16)
    zz = med_residual(code)
    if t == 100:
        assert np.array_equal(med_decode(zz), code.astype(np.int64)), '深度码解不回来'
    tau = np.load(m.pairs[t])['tau'].astype(np.float32)[::S, ::S]
    x = np.clip(np.log(tau) / m.TAU_RANGE, -1, 1)
    tau_code = np.where(np.isfinite(x), np.round(128 + 127 * x), 128).astype(np.uint8)
    fresh = (flag == 2) & (t > 0)   # 第 0 帧全是新像素，不标
    flags = (m.dynamic[t] * 1 + fresh * 2 + (flag == 1) * 4 + edge * 8).astype(np.uint8)[::S, ::S]
    planes = np.concatenate([(zz & 255).astype(np.uint8).ravel(), (zz >> 8).astype(np.uint8).ravel(), left_delta(tau_code).ravel(), flags.ravel()])
    blob = gzip.compress(planes.tobytes(), 9, mtime=0)
    image = cv2.imread(m.images[t])[::S, ::S]
    jpeg = cv2.imencode('.jpg', np.ascontiguousarray(image), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    valid = z > 0
    frames.append([chunk_index, len(chunk), len(jpeg), len(chunk) + len(jpeg), len(blob), round(100 * float((fresh & valid).sum()) / max(int(valid.sum()), 1), 2)])
    chunk += jpeg + blob
    if (t + 1) % PER_CHUNK == 0 or t == n - 1:
        write_js('f%03d.js' % chunk_index, chunk_index, chunk)
        total += len(chunk)
        chunk, chunk_index = b'', chunk_index + 1
h, w = zs.shape

MAP = np.load(osp.join(m.out, 'map.npz'))
pos, col, born = MAP['pos'].astype(np.float64), MAP['col'], MAP['born']
assert np.all(np.diff(born) >= 0)
lo = pos.min(0) - 0.01
size = pos.max(0) - lo + 0.01
q = np.round((pos - lo) / size * 65535).astype('<u2')
map_blob = gzip.compress(np.concatenate([q[:, 0], q[:, 1], q[:, 2]]).tobytes() + np.concatenate([col[:, 0], col[:, 1], col[:, 2]]).tobytes(), 9, mtime=0)
write_js('map.js', 'map', map_blob)


def flat(a, digits=4):
    return [round(float(v), digits) for v in np.asarray(a).ravel()]


meta = {
    'drive': drive, 'n': n, 'W': int(w), 'H': int(h), 'stride': S, 'intr': flat([m.fx, m.fy, m.cx, m.cy], 4),
    'zmin': ZMIN, 'zmax': ZMAX, 'levels': LEVELS, 'tauRange': m.TAU_RANGE,
    'poses': flat(m.C[:n], 5), 'ours': flat(m.ours[:n]), 'oxts': flat(m.gt_aligned[:n]), 'posS': flat(m.pos_s[:n]), 'fwdS': flat(m.fwd_s[:n], 5), 'up': flat(m.up, 5),
    'mapN': int(len(pos)), 'mapMin': flat(lo), 'mapSize': flat(size), 'voxel': m.VOXEL,
    'mapCounts': [int(v) for v in np.searchsorted(born, np.arange(n), side='left')],
    'frames': frames, 'chunks': chunk_index,
    'overEye': flat(m.over_eye), 'overTarget': flat(m.over_target),
    'chase': [m.CHASE_BACK, m.CHASE_UP, m.CHASE_AHEAD], 'cut': [m.CUT_RADIUS, m.CUT_HEIGHT], 'trail': m.TRAIL, 'liveZmax': m.LIVE_ZMAX,
    'pathOurs': round(float(m.length_ours), 1), 'pathGt': round(float(m.length_gt), 1), 'ate': round(float(m.ate), 2), 'fps': 10,
}
with open(osp.join(out_dir, 'meta.js'), 'w') as f:
    f.write('window.R4D_META=' + json.dumps(meta, separators=(',', ':')) + ';\n')
print('%d 帧，%d×%d；帧数据 %.1f MB（%d 个分片），地图 %d 点 %.1f MB；写到 %s' % (n, w, h, total / 2 ** 20, chunk_index, len(pos), len(map_blob) / 2 ** 20, out_dir))
print('文件合计 %.1f MB' % (sum(osp.getsize(osp.join(out_dir, f)) for f in os.listdir(out_dir)) / 2 ** 20))
