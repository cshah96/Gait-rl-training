# March IX hip-knee-ankle exo on H2190

Project MARCH's March IX ("Izzy", 20.3 kg) attached to the 90-muscle H2190 model, standing. Current goal: check that
the exo fits the person and is attached well.

    .venv/bin/python march_exo/stand.py                  # 5 s of standing: report, picture, SCONE Studio files
    .venv/bin/python march_exo/force_test.py             # push each exo joint: forces on the person, pictures + Studio
    .venv/bin/python march_exo/build_march_model.py      # rebuild after editing march_config.yaml

`stand.py` locks the person's joints straight and lets the exo hang on its straps with the motors off. A small
horizontal force on the torso keeps the body from tipping; `report.txt` gives its size, the strap
forces and stretch, and how far each exo joint is from the human joint.

View in SCONE Studio:
- Standing simulation: Optimization Results > scone-rl > exo > newest `*_march_standing` > double-click `standing.sto`.
- Model only: File > Open `march_exo/model/H2190_march/H2190_march.scone`.

Or look at `views.png` in the same results folder (red dots = attachment points).

Needs the clone `../march` (gitlab.com/project-march/march, GPL-3; not copied into this repo). Its meshes are
Git LFS files; put the real ones in `march_exo/meshes/` (not in git):

    cd ../march && git lfs pull --include "ros2/src/shared/march_description/meshes/march9/*.stl"
    for f in ros2/src/shared/march_description/meshes/march9/*.stl; do
        git lfs smudge < $f > ../scone-rl/march_exo/meshes/$(basename $f); done

Attachments (spring-dampers, `march_config.yaml`): belt-pelvis and foot-foot (translation + rotation), two thigh and two
shank straps per leg (translation). Their positions and stiffnesses are estimates: the URDF has none.

Simplifications: the leg bars and foot are shortened to fit H2190 (URDF masses kept); the exo has no ground
contact, so its weight reaches the floor through the person's feet.

Note: exo links without a strap (hip and ankle links) keep the pose the model was loaded in. Start from
`InitStateStanding.zml`; any other pose needs them placed by hand first.
