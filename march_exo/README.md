# March IX hip-knee-ankle exo on H2190

Project MARCH's March IX ("Izzy", 20.3 kg) attached to the 90-muscle H2190 human model for SCONE/Hyfydy.

    .venv/bin/python march_exo/build_march_model.py      # -> march_exo/model/H2190_march/

View: SCONE Studio > File > Open `march_exo/model/H2190_march/H2190_march.scone`. Settings: `march_config.yaml`.

## Setup

Needs the clone `../march` (gitlab.com/project-march/march, GPL-3; not copied into this repo). Its meshes are
Git LFS files; put the real ones in `march_exo/meshes/` (not in git):

    cd ../march && git lfs pull --include "ros2/src/shared/march_description/meshes/march9/*.stl"
    for f in ros2/src/shared/march_description/meshes/march9/*.stl; do
        git lfs smudge < $f > ../scone-rl/march_exo/meshes/$(basename $f); done

## Attachments (spring-dampers)

| Exo part | Human body | Type | Stiffness |
|---|---|---|---|
| backpack (belt) | pelvis | translation + rotation | 50,000 N/m, 1,500 N.m/rad |
| thigh bar, upper and lower strap | femur | translation | 10,000 N/m each |
| shank bar, upper and lower strap | tibia | translation | 10,000 N/m each |
| foot plate | calcn | translation + rotation | 10,000 N/m, 1,000 N.m/rad |

Positions and stiffnesses are estimates: the URDF has none.

## Exo joints (per side)

Motors: hip abduction/adduction, hip flexion/extension, knee, ankle dorsi/plantarflexion. Passive: ankle roll.

## Simplifications

- Leg bars and foot are shortened to fit H2190; URDF masses kept.
- The exo has no ground contact: its weight reaches the floor through the person's feet.
- Exo links without a strap (hip and ankle links) keep the pose the model was loaded in. Start from
  `InitStateStanding.zml`; any other pose needs them placed by hand first.
