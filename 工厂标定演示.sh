#!/usr/bin/env bash
set -eu
here="$(dirname "$(readlink -f "$0")")"
export CALIB_FACTORY_HOME="$here/标定软件测试/工厂新版演示"
exec /usr/bin/python3 "$here/analysis_ui.py" --factory-station "$@"
