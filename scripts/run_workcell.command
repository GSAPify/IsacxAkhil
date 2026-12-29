#!/bin/zsh
# Use the preinstalled virtual environment, model and cached crates. No network.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export PATH="$HOME/.cargo/bin:$PATH"
out="runs/local-$(date +%Y%m%d-%H%M%S)-$$"
cargo build --offline --manifest-path rust/Cargo.toml --release --locked --bin depth-components
.venv/bin/python scripts/workcell.py --out "$out"
.venv/bin/python scripts/workcell_report.py "$out" "$out/replay.html"
echo "Saved $out/replay.html"
if [[ "${WORKCELL_NO_OPEN:-0}" != "1" ]]; then
  open "$out/replay.html"
fi
