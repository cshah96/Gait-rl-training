# IHMC Link hip exo on the H2190 human model (SCONE / Hyfydy)

Side project next to the exo training (`docs/EXO_ENVIRONMENT.md`). The IHMC **Link** hip exoskeleton
(URDF `LinkV1-H_FakeBatteries_Jared`) is put on the H2190 model and walked with the trained H2190
walking policy, for viewing in SCONE Studio.

## Quick start

```bash
./link/play_link.sh                  # builds the model on first use, walks 10 s, writes Studio files
```

Then, in **SCONE Studio**:
- **Walking:** *Optimization Results > scone-rl > exo >* newest `<date>_link_zero` *> zero >* double-click
  the `.sto` *> Play*.
- **Model only (standing):** *File > Open* `link/model/H2190_link/H2190_link.scone`.

Options (extra arguments go to `scripts/exo_demo.py`):

```bash
./link/play_link.sh --seed 1                     # other initial state
./link/play_link.sh --controller assist --gain 3  # simple torque controller instead of unpowered
FRAME_MASS=2 ./link/play_link.sh                  # lighter frame, viewing only (see below)
.venv/bin/python link/build_link_model.py        # rebuild after editing link_config.yaml
```

Each run writes `results/exo/<date>_link_<controller>/`:
- `<controller>/`: the `.sto` plus copies of the model and meshes;
- `report.txt`;
- `exo_demo.png`: exo torque, hinge vs hip angle, cuff/belt forces and exo power.

## What is in this folder

| Path | |
|---|---|
| `urdf/LinkV1-H_FakeBatteries_Jared.urdf` | Original URDF, unchanged copy from `ihmc-augmentative-exoskeletons/link/.../link_description/urdf/`. |
| `meshes/common`, `meshes/sizeJared` | The 9 meshes it uses (Onshape `.obj` + `.mtl`, 77 MB; not in git). |
| `link_config.yaml` | How the exo is put on the human: placement, belt and cuffs (spring-dampers), motors, joint settings. |
| `build_link_model.py` | Builds `model/H2190_link/` (low-poly meshes, SCONE-ready URDF, human + exo `.hfd`/`.scone`). |
| `lowpoly.py` | Mesh reduction (numpy vertex clustering; e.g. 400k -> 29k triangles), keeps the colours. |
| `play_link.sh` | Build if needed + walk with the walking policy -> Studio files. |
| `model/` | Generated (not in git): `LinkV1-H_scone.urdf`, `H2190_link/` (model + meshes + `exo_meta.yaml`). |

## The model

**Exo (from the URDF):**
- 13.1 kg in total. The frame `c_hip_f` (backpack, with fake batteries) is 6.9 kg. Per side: `hip_x`
  1.0 kg, and `hip_y` + thigh bar + cuff 2.1 kg.
- Joints per side:
  - `hip_x`: ab/adduction, **passive**;
  - `hip_y`: flexion/extension, **motor**, ±12 N·m (same as the training exo, set in `link_config.yaml`);
  - the thigh bar and cuff are fixed parts of `hip_y` (fixed joints merged, inertia combined exactly).
- The flexion axes pass through the human hip centres (0 mm). The ab/adduction axes pass within 7 mm.
- `hip_y` axis flipped so that + = flexion (the URDF's +y axis gives + = extension). The limits were
  flipped with it: −15° extension to 120° flexion.
- The URDF's IMUs are on `c_hip_f`, `r_thigh_f` and `l_thigh_f`, the same places as the training
  env's pelvis/thigh IMUs. Its `<gazebo>` sensor blocks are not used.

**Human-exo contacts, as spring-dampers (Hyfydy compliant joints):**

| Contact | Bodies | Model | Stiffness | Damping |
|---|---|---|---|---|
| `link_belt` | frame ↔ pelvis | translation + rotation spring (weld) | 50,000 N/m, 1,500 N·m/rad | relative 1 / 5 |
| `link_cuff_r`, `link_cuff_l` | thigh segment ↔ femur | translation spring, rotation free (ball) | 10,000 N/m | relative 1 |

- The cuff spring sits at cuff height (29 cm below the hip) **on the femur axis**. A strap wraps the
  thigh, so its force acts through the femur. Putting the spring at the lateral cuff shell
  (~10 cm off the axis) twisted the femur by up to ~18 N·m.
- The contact forces are logged (`report.txt`, `exo_demo.png`; `Joint.reaction_force` in sconepy).

**Results with the exo unpowered (walking policy trained without any exo):**

| Model | Walks | Exo hinge vs hip (RMS) | Mean force: belt / cuffs |
|---|---|---|---|
| Real Link, 13.1 kg | 3.4 / 4.8 / 1.3 s (seeds 1/2/3), then falls | 1-2° | 115 N / 35 N |
| Frame 2 kg (`FRAME_MASS=2`), 8.2 kg total | 10 s (seeds 1, 2); seed 3 falls at 1.2 s | 1° | 67 N / 32 N |
| Frame 4 kg, 10.2 kg total | 10 s (seeds 1, 2); seed 3 falls at 1.2 s | | |

Seed 3 falls after about 1.2 s in every variant, so that fall comes from the initial state, not the
frame mass. The person falls with the real Link because of its weight. The walking policy has never
carried a load, and with a lighter frame it walks. To see the real Link walk, the walking policy has to
be fine-tuned with the Link on. `FRAME_MASS` is only for viewing the kinematics; it changes the mass
but not the inertia.

## Conversion notes (found while building this)

- **Body frames.** `principal_axes: false` keeps each Hyfydy body frame equal to the URDF link frame,
  and drops the products of inertia (2-20 % of the largest moment, all far below the 0.01 kg·m²
  inertia floor). With bodies rotated to their principal axes (the default for the training exo,
  whose inertias are diagonal), Hyfydy's `pin_joint`s did not hold their axis. The exo thighs drifted
  or swung up to 100° and the person fell after ~1.3 s.
- **Hinge angle reading.** The hinge angle in `scone_exo/env.py` now uses the zero-angle orientation
  stored in `exo_meta.yaml` (`rest_rel`). Older models without it behave as before.
- **Meshes.** They are copied next to the `.hfd`, and `scripts/exo_demo.py` copies them next to every
  `.sto`. If Studio shows the exo without its shapes, add the model folder under *Tools > Preferences >
  Folders > Additional geometry*.
- **Inertia floor.** Small parts get their principal inertia raised to 0.01 kg·m² (`min_inertia`),
  for simulation speed, as in the training exo.
