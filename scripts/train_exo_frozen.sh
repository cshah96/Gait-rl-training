#!/usr/bin/env bash
# Exo-only training with the FROZEN H2190 walking policy (configs/deprl/sconeexo_h2190_hipexo_frozen.yaml,
# docs/EXO_ENVIRONMENT.md). The walking policy drives the muscles and is not trained; a new exo network
# learns the 2 hip torques from exo sensors (hip encoders + 3 IMUs) to reduce muscle activation.
#
#   ./scripts/train_exo_frozen.sh                 # detached, 1e8 steps; log: logs/exo_frozen_train.log
#   ./scripts/train_exo_frozen.sh --minutes 5     # extra args go to deprl_train.py (smoke test)
#   pkill -f "deprl_train.py configs/deprl/sconeexo_h2190_hipexo_frozen"   # stop (resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null
CONFIG=${CONFIG:-configs/deprl/sconeexo_h2190_hipexo_frozen.yaml}
EXP=${EXP:-sconeexo_h2190_hipexo_frozen}
LOG=${LOG:-logs/exo_frozen_train.log}
STEPS=${STEPS:-1e8}
mkdir -p logs
if pgrep -f "deprl_train.py $CONFIG" >/dev/null; then
    echo "already running: $CONFIG (see $LOG)"; exit 1
fi
[ -f data/exo/H2190_hipexo/H2190_hipexo.scone ] || \
    python scripts/exo_build_model.py 2>&1 | grep -v "^[0-9][0-9]:[0-9][0-9]:\|^Found sconepy"
ls results/deprl/sconewalk_h2190_v1/*/checkpoints/step_*.pt >/dev/null 2>&1 || \
    { echo "no walking policy in results/deprl/sconewalk_h2190_v1 - train it first"; exit 1; }
EXTRA=()
[ "${BUFFER:-0}" = "1" ] || EXTRA+=(--no-buffer)
# one BLAS thread per env worker (the frozen walking policy runs in numpy inside every env)
OPENBLAS_NUM_THREADS=1 setsid nohup .venv/bin/python scripts/deprl_train.py "$CONFIG" --name "$EXP" \
    --steps "$STEPS" --save-steps 1e7 "${EXTRA[@]}" "$@" >> "$LOG" 2>&1 < /dev/null &
echo "started PID $!  - log: $LOG  ($STEPS steps)"
