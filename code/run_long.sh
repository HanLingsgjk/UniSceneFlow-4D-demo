#!/bin/bash
# 12-06 长序列整条流程：MoGe → 网络逐对 → 轨迹 → 动静分割 → 第 3 档融合（带宽 64 px）→ 渲染（出地图和视频）→ 网页数据
# 用法：bash run_long.sh <drive> <GPU 号>；日志在 raw4d_levels/logs/long_<drive>_*.log，某一步失败就停
drive=$1
export CUDA_VISIBLE_DEVICES=$2
E=/mnt/hdd/home/linghan/miniconda3/envs
A=/mnt/hdd/home/linghan/tmp_uni/raw4d
B=/mnt/hdd/home/linghan/tmp_uni/raw4d_levels
L=$B/logs/long_$drive
rm -f ${L}_done ${L}_failed
step() {
    name=$1; shift
    start=$(date +%s)
    "$@" > ${L}_$name.log 2>&1 || { echo "$name 失败" > ${L}_failed; exit 1; }
    echo "$name $(( $(date +%s) - start )) s" >> ${L}_time.log
}
cd $A
step moge $E/moge3/bin/python moge_raw.py $drive
step infer $E/seaflow3d/bin/python3 infer_raw.py $drive
step traj $E/seaflow3d/bin/python3 traj_raw.py $drive
step mask $E/seaflow3d/bin/python3 scale_mask_raw.py $drive
cd $B
step fuse $E/seaflow3d/bin/python3 fuse_levels.py $drive 64
step render $E/seaflow3d/bin/python3 render_levels.py $drive L3_s64
step web $E/seaflow3d/bin/python3 web_export_levels.py $drive L3_s64
touch ${L}_done
