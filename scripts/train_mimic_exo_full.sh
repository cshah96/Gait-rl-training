#!/usr/bin/env bash
# Full 250M exo pipeline on H2190 scaled to AB07 + hip exo (2026-12-18):
#   stage 1  configs/deprl/sconemimicexo_h2190_ab07_stage1long.yaml      80M -> 150M steps
#            continues the first stage 1 (sconemimicexo_h2190_ab07_stage1) from its step_80000115, copied
#            into the stage1long experiment first so the original folder stays as it is.
#            Exo worn, unpowered; 90-muscle policy, kinetic imitation of AB07 (MPO + DEP)
#   stage 2  configs/deprl/sconemimicexo_h2190_ab07_stage2long.yaml      150M -> 250M steps, exo ON
#            configs/deprl/sconemimicexo_h2190_ab07_stage2longctrl.yaml  150M -> 250M steps, motors OFF
#            both warm-started from stage 1's last checkpoint (scripts/exo_seed_joint.py), run side by side
# Checkpoints every 20M steps (and at the last step). Stage 2 starts only if stage 1 reached 150M
# (a crashed or stopped stage 1 does not start it). Re-running the script resumes whichever stage is unfinished.
#
#   ./scripts/train_mimic_exo_full.sh       # detached; logs/mimic_full_{pipeline,stage1,stage2long,stage2longctrl}.log
#   tail -f logs/mimic_full_pipeline.log
#   stop (resumable): kill the pipeline PID in logs/mimic_full_pids.txt, then the deprl_train.py PIDs listed there
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
S1=sconemimicexo_h2190_ab07_stage1long
S2=(sconemimicexo_h2190_ab07_stage2long sconemimicexo_h2190_ab07_stage2longctrl)
S1_STEPS=1.5e8
S2_STEPS=2.5e8
SAVE=2e7
S1_SRC=results/deprl/sconemimicexo_h2190_ab07_stage1/261130.181528.H2190_AB07_hipexo
mkdir -p logs

if [ "${1:-}" != "--foreground" ]; then
    if pgrep -f "train_mimic_exo_full.sh --foreground" >/dev/null; then
        echo "pipeline already running (logs/mimic_full_pipeline.log)"; exit 1
    fi
    setsid nohup "$0" --foreground >> logs/mimic_full_pipeline.log 2>&1 < /dev/null &
    echo "pipeline $!" | tee logs/mimic_full_pids.txt
    echo "logs: logs/mimic_full_pipeline.log, logs/mimic_full_stage1.log, logs/mimic_full_stage2long{,ctrl}.log"
    exit 0
fi

source env.sh >/dev/null
export OPENBLAS_NUM_THREADS=1
log() { echo "[$(date '+%F %T')] $*"; }
last_ckpt() {   # newest step_<N>.pt of an experiment (empty if none)
    ls "$ROOT"/results/deprl/"$1"/*/checkpoints/step_*.pt 2>/dev/null \
        | sed 's/.*step_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2- || true
}
step_of() { [ -n "$1" ] && basename "$1" .pt | sed 's/step_//' || echo 0; }
reached() { python -c "import sys; sys.exit(0 if int('${1:-0}' or 0) >= float('$2') else 1)"; }

# ---- stage 1 -------------------------------------------------------------------------------
if [ ! -d results/deprl/$S1 ]; then     # copy the first stage 1 at 80M (weights, optimisers, normaliser, logger)
    dst=results/deprl/$S1/$(basename $S1_SRC)
    mkdir -p $dst/checkpoints
    cp $S1_SRC/checkpoints/{step_80000115.pt,actor.pt,critic.pt,dual.pt,logger.pt,obs_norm.pt,time.pt} $dst/checkpoints/
    cp $S1_SRC/config.yaml $S1_SRC/script.py $dst/
    .venv/bin/python -c "import pandas as pd; d=pd.read_csv('$S1_SRC/log.csv'); d[d['train/steps']<=80000115].to_csv('$dst/log.csv', index=False)"
    log "stage 1: copied $S1_SRC (80M) to $dst"
fi
if ! reached "$(step_of "$(last_ckpt $S1)")" $S1_STEPS; then
    log "stage 1: $S1 -> $S1_STEPS steps"
    .venv/bin/python scripts/deprl_train.py configs/deprl/$S1.yaml --steps $S1_STEPS --save-steps $SAVE --no-buffer \
        >> logs/mimic_full_stage1.log 2>&1 < /dev/null &
    echo "stage1 $!" >> logs/mimic_full_pids.txt
    wait $! || log "stage 1 exited with status $?"
fi
CK=$(last_ckpt $S1)
if ! reached "$(step_of "$CK")" $S1_STEPS; then
    log "stage 1 not finished (last checkpoint ${CK:-none}): NOT starting stage 2"; exit 1
fi
log "stage 1 done: $CK"

# ---- stage 2 (exo on + motors off, in parallel) --------------------------------------------
pids=()
for name in "${S2[@]}"; do
    if reached "$(step_of "$(last_ckpt $name)")" $S2_STEPS; then log "$name already finished"; continue; fi
    [ -d results/deprl/$name ] || .venv/bin/python scripts/exo_seed_joint.py --checkpoint "$CK" --experiment $name \
        >> logs/mimic_full_$(echo $name | sed 's/sconemimicexo_h2190_ab07_//').log 2>&1
    log "stage 2: $name -> $S2_STEPS steps"
    .venv/bin/python scripts/deprl_train.py configs/deprl/$name.yaml --steps $S2_STEPS --save-steps $SAVE --no-buffer \
        >> logs/mimic_full_$(echo $name | sed 's/sconemimicexo_h2190_ab07_//').log 2>&1 < /dev/null &
    pids+=($!); echo "$name $!" >> logs/mimic_full_pids.txt
done
for p in "${pids[@]}"; do wait "$p" || log "stage-2 process $p exited with status $?"; done
log "pipeline finished"
