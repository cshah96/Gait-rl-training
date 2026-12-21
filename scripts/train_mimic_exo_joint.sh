#!/usr/bin/env bash
# Stage 2, joint fine-tuning (docs/EXO_ENVIRONMENT.md section 7): two runs side by side, both warm-started
# from stage-1 step_80000115 (scripts/exo_seed_joint.py) and trained 80M -> 130M (50M steps):
#   sconemimicexo_h2190_ab07_stage2joint  exo ON : one policy, 90 muscles + 2 exo motors (<= 8 N.m)
#   sconemimicexo_h2190_ab07_stage2ctrl   exo OFF: same reward (w_effort 1.0), motors off
# Effort reduction due to the exo = effort(joint) - effort(ctrl).
#
#   ./scripts/train_mimic_exo_joint.sh            # detached; logs/mimic_exo_joint.log, logs/mimic_exo_ctrl.log
#   RUNS=joint ./scripts/train_mimic_exo_joint.sh # only one of them (joint | ctrl)
#   RUNS="hipdr hipdrctrl" ./scripts/train_mimic_exo_joint.sh   # + hip-moment reward + domain randomisation (docs 7.2)
#   stop: kill the PIDs printed at start (or listed in logs/mimic_exo_joint_pids.txt); resumable
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null
mkdir -p logs
RUNS=${RUNS:-"joint ctrl"}
: > logs/mimic_exo_joint_pids.txt
for r in $RUNS; do
    name=sconemimicexo_h2190_ab07_stage2$r
    [ -d results/deprl/$name ] || .venv/bin/python scripts/exo_seed_joint.py --experiment $name
    OPENBLAS_NUM_THREADS=1 setsid nohup .venv/bin/python scripts/deprl_train.py configs/deprl/$name.yaml \
        --steps 1.3e8 --save-steps 1e7 --no-buffer >> logs/mimic_exo_$r.log 2>&1 < /dev/null &
    echo "$r $!" | tee -a logs/mimic_exo_joint_pids.txt
done
