#!/usr/bin/env bash
# Run in the NVIDIA 5.1 container. No streaming server or inbound ports.
set -euo pipefail
: "${ISAACX_OUTPUT:?Set a new output directory}"
[[ ${ACCEPT_EULA:-} == Y ]] || { echo "NVIDIA license acceptance required" >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$ISAACX_OUTPUT"
export ISAACX_OUTPUT="$(cd "$ISAACX_OUTPUT" && pwd)"
cd "${ISAAC_SIM_ROOT:-/isaac-sim}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$ISAACX_OUTPUT/gpu.csv"
./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window 2>&1 |
  tee "$ISAACX_OUTPUT/compatibility.log"
grep -Fq 'System checking result: PASSED' "$ISAACX_OUTPUT/compatibility.log" || {
  echo 'Kit compatibility check did not pass' >&2
  exit 3
}
if ! ./python.sh -c 'from PIL import Image'; then
  ./python.sh -m pip install --no-deps --only-binary=:all: --target /tmp/isaacx-pil pillow==11.3.0
  export PYTHONPATH="/tmp/isaacx-pil:$PYTHONPATH"
fi
./python.sh "$root/scripts/sim/panda_depth_pick.py" 2>&1 | tee "$ISAACX_OUTPUT/simulation.log"
shopt -s nullglob
captures=("$ISAACX_OUTPUT"/*/metrics.json)
[[ ${#captures[@]} == 1 ]] || { echo 'Expected exactly one completed trial' >&2; exit 4; }
./python.sh -m isaacx.perception.acceptance "$(dirname "${captures[0]}")" |
  tee "$ISAACX_OUTPUT/replay.log"
