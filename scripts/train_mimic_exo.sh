#!/usr/bin/env bash
# Two-stage exo pipeline on H2190 scaled to AB07 + hip exo (docs/EXO_ENVIRONMENT.md section 7):
#   stage 1  configs/deprl/sconemimicexo_h2190_ab07_stage1.yaml   1e8 steps
#            exo worn, unpowered; the 90-muscle policy learns kinematic + kinetic imitation of AB07
#   stage 2  configs/deprl/sconemimicexo_h2190_ab07_stage2.yaml   5e7 steps
#            stage-1 policy frozen; only the exo controller (2 torques, <= 8 N.m) is trained,
#            reward = imitation + muscle effort
# Stage 2 starts automatically, but only if stage 1 reached its last step (a crashed / stopped stage 1
# does not start stage 2). Re-running the script resumes whichever stage is unfinished.
#
#   ./scripts/train_mimic_exo.sh                  # detached; logs/mimic_exo_{pipeline,stage1,stage2}.log
#   STAGE=2 ./scripts/train_mimic_exo.sh          # only stage 2 (stage 1 must be done)
#   STAGE=2 FORCE_STAGE2=1 ./scripts/train_mimic_exo.sh   # stage 2 from an unfinished stage 1
#                                                 # (walking_checkpoint in the stage-2 config picks it)
#   tail -f logs/mimic_exo_stage1.log
#   pkill -f train_mimic_exo.sh; pkill -f "deprl_train.py configs/deprl/sconemimicexo"   # stop (resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
S1_CFG=configs/deprl/sconemimicexo_h2190_ab07_stage1.yaml
S2_CFG=configs/deprl/sconemimicexo_h2190_ab07_stage2.yaml
S1_STEPS=${S1_STEPS:-1e8}
S2_STEPS=${S2_STEPS:-5e7}
mkdir -p logs

if [ "${1:-}" != "--foreground" ]; then
    if ps aux | grep -v grep | grep -q "[t]rain_mimic_exo.sh --foreground"; then
        echo "pipeline already running (logs/mimic_exo_pipeline.log)"; exit 1
    fi
    setsid nohup "$0" --foreground >> logs/mimic_exo_pipeline.log 2>&1 < /dev/null &
    echo "started pipeline PID $!  - logs/mimic_exo_pipeline.log, logs/mimic_exo_stage1.log, logs/mimic_exo_stage2.log"
    exit 0
fi

source env.sh >/dev/null
EXTRA=()
[ "${BUFFER:-0}" = "1" ] || EXTRA+=(--no-buffer)
log() { echo "[$(date '+%F %T')] $*"; }

# newest step_<N>.pt of a results folder -> N (0 if none)
last_step() {
    ls "$ROOT"/results/deprl/"$1"/*/checkpoints/step_*.pt 2>/dev/null \
        | sed 's/.*step_\([0-9]*\)\.pt/\1/' | sort -n | tail -1 || true
}
reached() { python -c "import sys; sys.exit(0 if int('${1:-0}' or 0) >= float('$2') else 1)"; }

[ -f data/exo/H2190_AB07_hipexo/H2190_AB07_hipexo.scone ] || {
    log "building data/exo/H2190_AB07_hipexo"
    python scripts/exo_build_model.py --config scone_exo/exo_config_ab07.yaml
}

if [ "${STAGE:-1}" = "1" ]; then
    log "stage 1: $S1_CFG ($S1_STEPS steps)"
    .venv/bin/python scripts/deprl_train.py "$S1_CFG" --steps "$S1_STEPS" --save-steps 2e7 "${EXTRA[@]}" \
        >> logs/mimic_exo_stage1.log 2>&1 < /dev/null || log "stage 1 exited with status $?"
fi
S1_LAST=$(last_step sconemimicexo_h2190_ab07_stage1)
if [ "${FORCE_STAGE2:-0}" != "1" ] && ! reached "$S1_LAST" "$S1_STEPS"; then
    log "stage 1 not finished (last checkpoint step ${S1_LAST:-none} < $S1_STEPS): NOT starting stage 2"
    exit 1
fi
log "stage 1 done (step $S1_LAST). stage 2: $S2_CFG ($S2_STEPS steps)"
# one BLAS thread per env worker (the frozen stage-1 policy runs in numpy inside every env)
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/deprl_train.py "$S2_CFG" --steps "$S2_STEPS" --save-steps 1e7 \
    "${EXTRA[@]}" >> logs/mimic_exo_stage2.log 2>&1 < /dev/null || log "stage 2 exited with status $?"
log "stage 2 last checkpoint: step $(last_step sconemimicexo_h2190_ab07_stage2)"
