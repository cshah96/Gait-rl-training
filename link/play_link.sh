#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# H2190 human + IHMC Link hip exo, walking with the trained H2190 walking policy -> SCONE Studio.
#
#   ./link/play_link.sh                       # real Link (13.1 kg), exo unpowered, 10 s, seed 2
#   ./link/play_link.sh --seed 1              # other start (seeds give different initial states)
#   FRAME_MASS=2 ./link/play_link.sh          # lighter frame (viewing only, see link/README.md)
#   ./link/play_link.sh --controller assist   # simple exo torque controller (scripts/exo_demo.py)
#
# Builds the model on first use (link/build_link_model.py), then runs scripts/exo_demo.py on it.
# Output: results/exo/<date>_link_<controller>/<controller>/ (.sto + model + meshes), report.txt,
# exo_demo.png. In SCONE Studio: Optimization Results > scone-rl > exo > <that folder> > <controller>
# > double-click the .sto > Play. Extra arguments go to scripts/exo_demo.py.
# -----------------------------------------------------------------------------
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python

NAME=H2190_link
LABEL=link
if [ -n "${FRAME_MASS:-}" ]; then
    NAME="H2190_link_frame${FRAME_MASS}kg"
    LABEL="link_frame${FRAME_MASS}kg"
fi
MODEL="link/model/$NAME/$NAME.scone"

if [ ! -f "$MODEL" ]; then
    echo "building $MODEL ..."
    if [ -n "${FRAME_MASS:-}" ]; then
        $PY link/build_link_model.py --frame-mass "$FRAME_MASS"
    else
        $PY link/build_link_model.py
    fi
fi

has_seed=0
for a in "$@"; do [ "$a" = "--seed" ] && has_seed=1; done
seed_arg=()
[ $has_seed = 0 ] && seed_arg=(--seed 2)

$PY scripts/exo_demo.py --model "$MODEL" --label "$LABEL" --controller zero --seconds 10 "${seed_arg[@]}" "$@" \
    2>&1 | grep -vE '^[0-9]{2}:[0-9]{2}:[0-9]{2} '
echo
echo "SCONE Studio: Optimization Results > scone-rl > exo > (newest *_${LABEL}_* folder) > double-click the .sto > Play"
echo "Model only (standing pose): File > Open $ROOT/$MODEL"
