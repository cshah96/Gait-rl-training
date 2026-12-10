#!/usr/bin/env bash
# Hip-exo training: H2190 walking policy + exo, learn exo torques (and muscle adaptation) that reduce
# muscle activation while walking (configs/deprl/sconeexo_h2190_hipexo.yaml, docs/EXO_ENVIRONMENT.md).
#
# First call: builds the exo model if needed (data/exo/H2190_hipexo), resizes the trained walking
# policy to the exo env (scripts/exo_init_from_walking.py) into results/deprl/sconeexo_h2190_hipexo/<run>,
# and starts there: depRL resumes at step 1e8 and trains to 2e8 (+100M steps). Later calls resume.
#
#   ./scripts/train_exo.sh                     # detached; log: logs/exo_train.log
#   ./scripts/train_exo.sh --minutes 5         # extra args go to deprl_train.py
#   pkill -f "deprl_train.py configs/deprl/sconeexo_h2190_hipexo"   # stop (resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null
CONFIG=${CONFIG:-configs/deprl/sconeexo_h2190_hipexo.yaml}
EXP=${EXP:-sconeexo_h2190_hipexo}
LOG=${LOG:-logs/exo_train.log}
mkdir -p logs
if pgrep -f "deprl_train.py $CONFIG" >/dev/null; then
    echo "already running: $CONFIG (see $LOG)"; exit 1
fi
[ -f data/exo/H2190_hipexo/H2190_hipexo.scone ] || \
    python scripts/exo_build_model.py 2>&1 | grep -v "^[0-9][0-9]:[0-9][0-9]:\|^Found sconepy"
if [ -z "$(ls -d results/deprl/$EXP/*/ 2>/dev/null)" ]; then
    python scripts/exo_init_from_walking.py --experiment "$EXP"
fi
# checkpoint every 2e7 (5 x ~29 MB), no 6 GB replay buffer unless BUFFER=1
EXTRA=()
[ "${BUFFER:-0}" = "1" ] || EXTRA+=(--no-buffer)
setsid nohup .venv/bin/python scripts/deprl_train.py "$CONFIG" --name "$EXP" --steps 2e8 --save-steps 2e7 "${EXTRA[@]}" "$@" \
    >> "$LOG" 2>&1 < /dev/null &
echo "started PID $!  - log: $LOG  (+1e8 steps from the walking policy)"
