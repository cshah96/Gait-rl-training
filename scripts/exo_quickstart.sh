#!/usr/bin/env bash
# Hip-exo environment in one go: build the human + exo model from the URDF, check it, and run the
# walking demo (unpowered vs velocity-assist) with output for SCONE Studio.
#   ./scripts/exo_quickstart.sh                 # build + demo
#   ./scripts/exo_quickstart.sh --seconds 5     # extra args go to exo_demo.py
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null
python scripts/exo_build_model.py 2>&1 | grep -v "^[0-9][0-9]:[0-9][0-9]:\|^Found sconepy"
python scripts/exo_demo.py --compare "$@" 2>&1 | grep -v "^[0-9][0-9]:[0-9][0-9]:\|^Found sconepy\|Switch-DEP\|^$"
echo
echo "SCONE Studio: open the newest folder under Optimization Results > scone-rl > exo, double-click a .sto"
echo "              or File > Open data/exo/H2190_hipexo/H2190_hipexo.scone to see the model itself"
