#!/usr/bin/env bash
# Keep output and checkpoint paths relative to the caller's working directory.
set -eu
script_dir="$(dirname "$(readlink -f "$0")")"
env_dir="${COARM7_ISAAC_ENV:-${CONDA_PREFIX:-${VIRTUAL_ENV:-}}}"
if [ -z "$env_dir" ] || [ ! -x "$env_dir/bin/python" ]; then
  echo "请激活 Isaac Lab 环境，或将 COARM7_ISAAC_ENV 指向该环境的根目录" >&2
  exit 1
fi
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH ISAAC_PATH CARB_APP_PATH EXP_PATH
export PATH="$env_dir/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "$env_dir/bin/python" "$script_dir/train_ball.py" --headless "$@"
