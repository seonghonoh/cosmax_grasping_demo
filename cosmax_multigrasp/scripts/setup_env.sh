#!/usr/bin/env bash
# Setup script for cosmax_multigrasp.
# Target: IsaacSim 5.1.0 + IsaacLab 2.3.2 (pip install), Python 3.11, CUDA 12.8.
#
# Usage:
#   bash scripts/setup_env.sh            # run all steps
#   bash scripts/setup_env.sh <step>     # run one step: env | isaacsim | isaaclab | delto
#
# Re-runnable: each step is idempotent.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="isaaclab"
PY_VERSION="3.11"
ISAACSIM_VERSION="5.1.0"
ISAACLAB_TAG="v2.3.2"
THIRD_PARTY="${PROJECT_ROOT}/third_party"

# Resolve conda
if ! command -v conda >/dev/null; then
    echo "conda not found in PATH" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

step_env() {
    echo "==> [1/4] Create conda env '${ENV_NAME}' (python=${PY_VERSION})"
    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        echo "    env '${ENV_NAME}' already exists — skipping create"
    else
        conda create -n "${ENV_NAME}" "python=${PY_VERSION}" -y
    fi
    conda activate "${ENV_NAME}"
    python -m pip install --upgrade pip
    python --version
}

step_isaacsim() {
    echo "==> [2/4] Install IsaacSim ${ISAACSIM_VERSION} (bundled torch)"
    conda activate "${ENV_NAME}"
    pip install "isaacsim[all,extscache]==${ISAACSIM_VERSION}" \
        --extra-index-url https://pypi.nvidia.com
    # Accept Omniverse EULA non-interactively so first-run imports don't hang.
    export OMNI_KIT_ACCEPT_EULA=YES
    export PRIVACY_CONSENT=N
    python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda)"
    # Importing isaacsim downloads ~5GB of extension cache on first run.
    OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N \
        python -c "import isaacsim; print('isaacsim import OK')"
}

step_isaaclab() {
    echo "==> [3/4] Clone & install IsaacLab ${ISAACLAB_TAG}"
    conda activate "${ENV_NAME}"
    mkdir -p "${THIRD_PARTY}"
    if [ ! -d "${THIRD_PARTY}/IsaacLab/.git" ]; then
        git clone --branch "${ISAACLAB_TAG}" --depth 1 \
            https://github.com/isaac-sim/IsaacLab.git "${THIRD_PARTY}/IsaacLab"
    else
        echo "    IsaacLab already cloned — skipping"
    fi
    # flatdict==4.0.1 (isaaclab pinned dep) is sdist-only; its setup.py uses
    # pkg_resources which setuptools>=81 removed. Keep setuptools<81 and build
    # without isolation so the env's older setuptools is used.
    pip install 'setuptools<81' wheel toml
    cd "${THIRD_PARTY}/IsaacLab"
    OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N ./isaaclab.sh --install
    # isaaclab.sh's find-exec install loop sometimes skips the base 'isaaclab'
    # package (only the sub-extensions get registered). Install it explicitly.
    pip install --no-build-isolation -e "${THIRD_PARTY}/IsaacLab/source/isaaclab"
    # Verify under a headless SimulationApp (USD/pxr requires it).
    OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N python - <<'PY'
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import isaaclab, isaaclab_assets, isaaclab_tasks, isaaclab_rl
import sys; sys.stderr.write(f"isaaclab OK: {isaaclab.__file__}\n")
app.close()
PY
}

step_delto() {
    echo "==> [4/4] Clone delto_m_ros2"
    mkdir -p "${THIRD_PARTY}"
    if [ ! -d "${THIRD_PARTY}/delto_m_ros2/.git" ]; then
        git clone --depth 1 \
            https://github.com/tesollodelto/delto_m_ros2.git "${THIRD_PARTY}/delto_m_ros2"
    else
        echo "    delto_m_ros2 already cloned — skipping"
    fi
}

cmd="${1:-all}"
case "${cmd}" in
    env)      step_env ;;
    isaacsim) step_isaacsim ;;
    isaaclab) step_isaaclab ;;
    delto)    step_delto ;;
    all)      step_env; step_isaacsim; step_isaaclab; step_delto ;;
    *)        echo "unknown step: ${cmd}"; exit 1 ;;
esac

echo "done."
