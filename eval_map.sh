#!/usr/bin/env bash
# eval_map.sh <轨迹(地图目录 或 轨迹文件)> [GT路径(TUM)] [--show] [--rot90|--no-rot90|--evo]
# GT 可省略；省略时仅生成估计轨迹图。
#
# 薄壳: 用当前 python 跑同目录的 eval_map.py,参数原样透传。
# 真正的逻辑全在 eval_map.py 里(那份也能被 UI import,直接拿 Figure 嵌进界面)。
#
# 例: ./eval_map.sh /path/to/map_or_traj.tum /path/to/GT_pose.txt --show
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
[[ -f "$HERE/eval_map.py" ]] || { echo "找不到 eval_map.py: $HERE"; exit 1; }
export EVAL_MAP_PROG="$0"
exec "${PYTHON:-python3}" "$HERE/eval_map.py" "$@"
