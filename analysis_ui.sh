#!/usr/bin/env bash
# analysis_ui.sh —— 启动 SLAM 分析工具箱
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
exec "${PYTHON:-python3}" "$HERE/analysis_ui.py" "$@"
