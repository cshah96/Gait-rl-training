# Hip exoskeleton environment and training (H2190 + hip exo, SCONE/Hyfydy)

Goal: learn hip-exoskeleton assistance in simulation, following *Learning Hip Exoskeleton Control
Policy via Predictive Neuromusculoskeletal Simulation* (H2190 in Hyfydy/SCONE, bilateral hip
flexion-extension actuators, +/-12 N.m, low-pass filtered torque, device mass added) and UniExo (exo
CAD model coupled to the human with a rigid belt and compliant thigh cuffs).

1. **Environment** (sections 1-4): the exo is a physical model attached to the person, it takes torque
   commands, and everything can be watched in SCONE Studio.
2. **Exo-only training, frozen walking policy** (section 5, current approach): the trained H2190
   walking policy drives the muscles unchanged; a separate exo network learns the hip torques from
   exo sensors only (hip encoders + 3 IMUs) to reduce muscle activation.
3. **Joint training** (section 6, first attempt, results deleted): muscles and exo learned together.

Side project: the IHMC **Link** hip exo (real URDF + CAD meshes) on the same human, for viewing in
SCONE Studio, is in `link/` (see `link/README.md`, `./link/play_link.sh`).

## Quick start

```bash
cd ~/workspaces/projects/nms-simulation/scone-rl
./scripts/exo_quickstart.sh          # build the model + 10 s walking demo (unpowered vs assisted)
./scripts/train_exo_frozen.sh        # exo-only training, frozen walking policy (detached, 1e8 steps, ~25 h)
```

or step by step:

```bash
source env.sh
python scripts/exo_build_model.py                       # URDF -> data/exo/H2190_hipexo/ (+ check)
python scripts/exo_demo.py --compare                    # walking policy + exo, writes results/exo/...
python scripts/exo_demo.py --controller sine --amp 8    # other torque profiles: zero, assist, sine, constant
```

**SCONE Studio**
- Model only: *File > Open* `data/exo/H2190_hipexo/H2190_hipexo.scone`. The person stands in the
  initial gait pose with the exo on (belt blue, backpack dark, motors and thigh bars grey, cuffs orange).
- Walking with the exo: *Optimization Results > scone-rl > exo > <date>_assist_vs_zero > assist* (or
  `zero`), double-click the `.sto`, press Play.
- Training checkpoints: *Optimization Results > scone-rl > deprl > sconeexo_h2190_hipexo*.

## Files

| File | What it is |
|---|---|
| `scone_exo/assets/hip_exo.urdf` | The exo: belt + backpack, two motor housings on a **passive ab/adduction** hinge, two thigh bars with cuffs on an **actuated flexion-extension** hinge (12 N.m). 3.7 kg. |
| `scone_exo/exo_config.yaml` | Where the exo sits on the person, how it is attached (belt, cuffs, stiffnesses), bearing and inertia settings. |
| `scone_exo/urdf_hfd.py` | URDF -> Hyfydy converter (Hyfydy has no URDF importer). |
| `scripts/exo_build_model.py` | Builds `data/exo/H2190_hipexo/` (human .hfd + exo, .scone, `exo_meta.yaml`) and checks it. |
| `scone_exo/env.py` | Gym env `sconewalk_h2190_hipexo-v0` (`SconeExoGym`, based on sconegym's GaitGym). |
| `scripts/exo_demo.py` | Runs the person (trained H2190 walking policy) with an exo torque controller; Studio files, plot, report. |
| `scripts/exo_quickstart.sh` | Build + demo in one command. |
| `configs/deprl/sconeexo_h2190_hipexo.yaml` | Training config (DEP-RL, walking settings + effort reward). |
| `scripts/exo_init_from_walking.py` | Resizes the trained walking policy to the exo env (warm start). |
| `scripts/train_exo.sh` | Joint training (section 6): builds/seeds if needed and starts it (detached). |
| `scone_exo/frozen_env.py` | Env `sconewalk_h2190_hipexo_frozen-v0`: frozen walking policy + exo sensor observations (section 5). |
| `scone_exo/agents.py` | `ExoMPO`: MPO whose exo network starts at ~0 torque with low exploration noise. |
| `configs/deprl/sconeexo_h2190_hipexo_frozen.yaml` | Exo-only training config. |
| `scripts/train_exo_frozen.sh` | Starts the exo-only training (detached). |

`data/` and `results/` are not in git: rebuild the model with `exo_build_model.py`.

### Why a hand-made URDF

No ready-made hip-exo model was found. MyoSuite / MyoSim only include an elbow exo (an ideal actuator
with two supports) and unused lower-limb exo meshes; published hip exos (e.g. the Su-lab portable
hip exo: ~3.2 kg, passive ab/adduction, actuated flexion-extension) do not publish a URDF. The URDF
here follows that design with simple boxes and cylinders, so it is easy to replace with a CAD export:
any URDF with `revolute`/`fixed` joints, `<inertial>` on every link and box/cylinder/sphere visuals
converts; set the effort of actuated joints to the motor's peak torque.

## 1. Loading the URDF into the human model

`exo_build_model.py`:
1. loads the human model (`sconegym data-v1/H2190.scone`, the model the walking policy was trained on)
   in sconepy and reads its zero pose;
2. converts the URDF (ROS axes x forward, y left, z up -> Hyfydy x forward, y up, z right; body frame =
   centre of mass) and places the root link at the midpoint of the two hip-joint centres, aligned with
   the pelvis. The flexion hinge axes pass exactly through the human hip centres (printed: 0.0 mm);
3. appends the exo bodies, hinges (`pin_joint`) and interfaces to a copy of the human `.hfd`, writes the
   `.scone` with `enable_external_forces = 1` (needed for the motors) and `exo_meta.yaml`;
4. loads the result and checks it: 14 bodies, 78.2 kg (74.5 kg person + 3.7 kg exo), all attachment
   gaps < 0.5 mm at the initial gait pose (the exo starts exactly on the person).

## 2. Contact between the exo and the person

The physical human-exo contact is modelled as **compliant joints (spring-damper bushings)** between an
exo link and a human body, as in UniExo / OpenSim bushing models:

| Interface | Human body | Model | Stiffness |
|---|---|---|---|
| `exo_belt` | pelvis | weld: translation + rotation springs | 50 kN/m, 1500 N.m/rad |
| `exo_cuff_r`, `exo_cuff_l` | femur | translation spring, rotation free (strap) | 10 kN/m |

The cuffs leave rotation free and the exo has a passive ab/adduction hinge, so the exo does not lock
hip ab/adduction or rotation. The force in each interface is the **human-exo interaction force**
(`Joint.reaction_force()` in sconepy, `env.interface_forces()`), which is in the observation and in
the demo report. Hyfydy *contact geometry* is not used for this: contacts only push (straps also
pull), and body-body collision detection is slow (Hyfydy manual, `enable_collision_between_objects`).
The exo has no collision geometry, so it never touches the ground or the other leg.

## 3. Torque commands to the motors

Each actuated URDF hinge is an **ideal motor**: an equal and opposite moment about the hinge axis on
the exo thigh (rotor) and the exo frame/belt (stator), set every control step with
`Body.set_external_moment`. In the env (`scone_exo/env.py`):

- command `u` in -1..1 per motor -> torque `u * 12 N.m`, + = hip **flexion**;
- first-order low-pass filter, time constant 50 ms (`exo_lpf_tau`), as in the hip-exo paper;
- `exo_mode`: `policy` (the last 2 action values drive the exo), `zero` (exo worn, unpowered: baseline /
  curriculum stage 1), `external` (set from Python with `env.set_exo_command(u)`, used by the demo).

Checked: +12 N.m flexes the hip, -12 N.m extends it. Notes from getting this to work:
- Hyfydy's own `joint_motor` is not used: `Joint.add_motor_torque` has no effect through sconepy here
  (only a `torque_offset` written in the file works). External moments need
  `enable_external_forces = 1` in the `.scone` (without it they are silently ignored).
- The stator reaction acts on the exo frame, not on the small motor housing: otherwise the passive
  ab/adduction bearing has to carry the motor torque, which needs a very stiff bearing on a 0.6 kg body
  and made the simulation 50-100x slower.

### Simulation speed

The first version simulated at 6 steps/s (walking model alone: ~680, one core). Light exo parts with
tiny inertia (0.0004 kg.m2) plus stiff bearings force Hyfydy's integrator into tiny steps. Fixes in
`exo_config.yaml`: `min_inertia: 0.01` (principal moments of the exo parts raised to 0.01 kg.m2; masses
unchanged) and a moderate bearing stiffness (1000 N.m/rad) on the passive ab/adduction hinge only.
Result: ~400 steps/s on one core, ~1,300 steps/s in training (195 envs).

## 4. Environment summary (`sconewalk_h2190_hipexo-v0`)

| | |
|---|---|
| Action (92) | 90 muscle excitations (clipped 0..0.5 like the walking env), then exo right/left -1..1 |
| Observation (520) | sconewalk_h2190-v1 observation (first 505, unchanged) + exo torque/max (2) + exo hinge angle (2) and velocity (2) + interface forces / body weight (9) |
| Reward | sconewalk_h2190-v1 walking reward (joint-limit and muscle-count terms on the human only) + `effort` = -effort_coeff * mean(activation^2) + `exo_smooth` = -exo_smooth_coeff * mean(du^2) |
| DEP | DEP exploration needs one sensor per action: muscle lengths/forces + the 2 exo hinge angles/torques |
| Info | `env.exo_info()`: torques, exo power, interface force magnitudes |

deprl's `SconeWrapper` re-implements `step()`; importing `scone_exo` patches it so the exo is applied
(`SconeExoGym.deprl_inner_step`) and DEP gets the extra sensors.

### Demo (`exo_demo.py --compare`, 10 s, walking policy trained without exo, 25 ms control step)

| | Unpowered | Velocity assist (3 N.m per rad/s, max 12) |
|---|---|---|
| Walks 10 s | yes, 1.22 m/s | yes, 1.15 m/s |
| Exo torque mean / peak | 0 | 5.3 / 12 N.m |
| Exo hinge vs human hip, RMS | 1.8 / 1.0 deg | 6.6 / 4.6 deg (cuff compliance under torque) |
| Interface force mean (belt, cuff r, cuff l) | 61, 35, 43 N | 106, 72, 69 N |
| Mean muscle activation | 0.096 | 0.110 (+15 %) |

A hand-written controller on a person who never adapted to it *increases* effort. That is the
starting point of the training below.

## 5. Exo-only training with the frozen walking policy (current)

```bash
./scripts/train_exo_frozen.sh                     # detached, 1e8 steps, log: logs/exo_frozen_train.log
./scripts/train_exo_frozen.sh --minutes 8         # smoke test (EXP=<name> for a separate folder)
pkill -f "deprl_train.py configs/deprl/sconeexo_h2190_hipexo_frozen"   # stop (resumable)
```

**Muscles:** the trained walking policy (`sconewalk_h2190_v1`, newest checkpoint) on the full human
observation, deterministic (network mean, as in Studio playback), never trained. Its actor is
re-implemented in numpy inside the env (`FrozenActor`, matches `agent.test_step` to 1e-6; note that
deprl's MPO actor takes raw observations, the normaliser only feeds the critic). With the exo worn
and unpowered it walks 3/3 x 25 s, mean activation^2 0.036.

**Exo policy:** a new network (2 x 256, MPO, no DEP), trained from scratch.

| | |
|---|---|
| Inputs (31) | exo hip encoders: angle r/l, velocity r/l (4); IMUs on the pelvis (exo frame), right thigh bar, left thigh bar, each in its own frame: gravity direction (3), gyroscope rad/s (3), accelerometer = specific force / g (3) (27) |
| Not inputs | cuff/belt forces, muscle states, human joint angles |
| Outputs (2) | torque command r/l, -1..1 x 12 N.m (+ = flexion), 50 ms low-pass |
| Reward | walking reward (falls end the episode) + effort -25 mean(act^2) + exo smoothness -1 mean(du^2) |
| Gentle start (`ExoMPO`) | mean command ~0 (last layer scaled by 0.01, bias 0) and exploration std 0.1 (~1.2 N.m) instead of a random +-0.3 offset and std ~0.7 (~8 N.m), which tripped the frozen walker in the first smoke test |
| Settings | 15 x 13 envs, 25 ms step, 25 s episodes, 1e8 steps, checkpoint every 1e7, ~1,100 steps/s |

Because the walking policy cannot adapt, any effort reduction is caused by the exo itself, and the
inputs are signals a real device can measure.

## 6. Joint training: exo torques and muscle adaptation (first attempt, results deleted)

**Outcome (2026-11-25/26, stopped at ~185M):** walking kept (most test episodes 25 s) but the effort
term got ~60 % worse within the first ~20M steps and then stayed flat; muscles and exo were learned
together, so the cause (gait drift vs exo) could not be separated. Replaced by section 5.

```bash
./scripts/train_exo.sh                       # detached, log: logs/exo_train.log
tail -f logs/exo_train.log
pkill -f "deprl_train.py configs/deprl/sconeexo_h2190_hipexo"   # stop (resumable: run train_exo.sh again)
```

**Start: the trained walking policy** (`sconewalk_h2190_v1`, 1e8 steps). `exo_init_from_walking.py`
resizes its network from 505 inputs / 90 outputs to 520 / 92 such that the new network starts exactly
as the walking policy: new input weights 0, new exo output rows 0 (exo command 0), new critic
columns 0, Adam moments and observation normaliser resized the same way (verified: identical muscle
commands, exo command exactly 0, walks). It is written to
`results/deprl/sconeexo_h2190_hipexo/<walking run>/` and deprl resumes from step 1e8.

**What is learned:** muscles and exo torques together (paper stage 2), so the person can adapt to the
assistance (a fixed walking policy cannot take advantage of it, see the demo).

**Reward** = walking reward (velocity 1.2 m/s plateau, ground-force, joint-limit, muscle-count and
smoothness terms, exactly as the walking run) + effort + exo smoothness:

| Term | Weight | For the walking policy (per step) |
|---|---|---|
| velocity | 10 | ~ +9.9 |
| effort: -w * mean(activation^2) | 25 | ~ -0.9 (mean activation 0.095) |
| number of muscles > 0.15 | -1.58 | ~ -0.30 |
| exo smoothness: -w * mean(du^2) | 1 | small |

A 10 % lower activation^2 is worth ~ +0.09 per step, comparable to the existing muscle-count term, so
effort matters but walking stays the priority. (The walking run used deprl's AdaptiveEnergyBuffer
instead, which assumes muscle activations are the last observations and changes its weight during
training; a fixed, explicit effort term is easier to interpret here.)

**Settings:** DEP-RL (MPO + DEP, same hyper-parameters as the walking run), 15 x 13 environments,
25 ms control step, 25 s episodes, +1e8 steps (to step 2e8), checkpoint every 2e7 (5 x 28 MB, no
replay buffer saved). Smoke test: ~1,300 steps/s -> ~21 h.

**Evaluate a checkpoint:** double-clicking a `step_*.pt` in SCONE Studio (*Optimization Results >
scone-rl > deprl > sconeexo_h2190_hipexo*) should play it through deprl.play (not tested yet for the
exo env); a dedicated evaluation script (exo on vs off for the same policy) is the next step. Important caveats for interpreting the result:
- Activation can also drop because the person changes their gait (both are learned together). The
  clean comparison is a matched run with the exo worn but unpowered (`exo_mode: zero`) trained for the
  same steps, as in the paper.
- The policy may learn large interface forces; they are observed and logged but not penalised yet.

## 7. Two-stage pipeline on the AB07 imitation model (started 2026-11-30)

Section 5's walker came from pure RL (the `sconewalk_h2190_v1` walking reward), so it does not walk like
a measured person. Its exo also learned to keep the walker from falling, not to lower muscle activation
(effort per step rose from 0.92 to about 1.04). This pipeline uses a walker trained to reproduce a real
person's gait, with the exo already worn while it learns:

| | Stage 1 (`sconemimicexo_h2190_ab07_stage1.yaml`) | Stage 2 (`sconemimicexo_h2190_ab07_stage2.yaml`) |
|---|---|---|
| Env | `sconemimic_h2190_ab07_hipexo-v0` | `sconemimic_h2190_ab07_hipexo_frozen-v0` |
| Model | H2190 scaled to AB07 (55.3 kg) + hip exo (3.7 kg), `data/exo/H2190_AB07_hipexo` | same |
| Exo | worn, **unpowered** (mass, belt and cuffs act on the person) | **policy**, 2 x up to **8 N.m**, 50 ms low-pass |
| Trained | 90-muscle policy, from scratch, MPO + DEP | exo policy only (ExoMPO, starts at ~0 torque); stage-1 policy frozen |
| Observation | imitation obs (human + reference, 611) | 31 exo sensors (encoders + 3 IMUs) |
| Reward | AB07 kinetic imitation reward (angles, velocities, pelvis, feet, joint moments, GRF, COP) | same imitation reward, `w_effort` 0.05 -> **1.0**, + exo smoothness |
| Steps | 1e8 (~22.5 h at 1,240 steps/s) | 5e7 (~12-13 h) |

Start: `./scripts/train_mimic_exo.sh` (detached). It runs stage 1, then stage 2, but only if stage 1
reached 1e8 steps. Logs: `logs/mimic_exo_{pipeline,stage1,stage2}.log`.

Details and checks:
- **Kinetics with the exo.** The reference joint moments are net moments from inverse dynamics. In
  stage 2 the hip-flexion moment compared with them is muscle + exo torque (`torque_include_exo`), so
  the exo can take over part of the hip moment without losing the kinetic reward.
- **Effort weight.** The imitation walker co-contracts: mean(a^2) is about 0.31, compared with about
  0.04 for the RL walker. With `w_effort` 1.0 the effort term is about -0.31 per step, against about
  1.1 per step for the tracking terms.
- **Mass of the scaled model.** `ModelModifier { mass }` in the subject .scone rescales every body,
  the exo included. `exo_build_model.py` now calibrates the exo masses and the target, so the result
  is person 55.30 kg + exo 3.70 kg.
- **Anchors on scaled bodies.** SCONE scales `pos_in_parent` of joints on bodies with a `BodyModifier`,
  so the interface anchors are written unscaled (`urdf_hfd.py`, `body_scale`).
- **Starting position.** The reference starts episodes up to several metres along x. Exo bodies
  initialised far from the origin start with 11-33 kN in the belt and cuffs (50-200 N at x = 0). The
  env therefore starts every episode at pelvis x = z = 0 and shifts the reference by the same offset
  (`rsi_zero_xz`, scone_mimic).
- **Checked before starting.** The earlier AB07 kinetic policy (trained without the exo) walks 8 of 8
  full 7.5 s episodes in the stage-1 env with the exo worn. Belt/cuff forces: median 40-70 N,
  99th percentile 140-360 N. Both stages passed 5-minute full-scale smoke tests.

### 7.1 Stage 2 redone as joint fine-tuning (2026-12-01)

The exo-only stage 2 (frozen 80M walker, run 261201.141458) was stopped at 20M steps: effort flat at
-0.346/step, exo commands chattering between the limits. Two causes:
* the exo policy did not observe its last command / applied torque, so the `exo_smooth` penalty was
  not learnable (fixed: frozen env obs 31 -> 35);
* a frozen walker cannot relax its muscles: `scripts/exo_profile_test.py` (80M walker, fixed profiles,
  same start states) changed activation^2 by -0.6..+0.2 % for every profile, even an opposing torque.

New stage 2 = joint fine-tuning, `./scripts/train_mimic_exo_joint.sh`, two runs side by side:
| run | env | what |
|---|---|---|
| `sconemimicexo_h2190_ab07_stage2joint` | `sconemimic_h2190_ab07_hipexo_joint-v0` | one policy: 90 muscles + 2 exo motors (8 N.m) |
| `sconemimicexo_h2190_ab07_stage2ctrl` | `sconemimic_h2190_ab07_hipexo_joint_off-v0` | same, motors off (control) |
Both are warm-started from stage-1 step_80000115 by `scripts/exo_seed_joint.py` (identical muscle
output, exo command 0, exo std 0.1; obs = 611 imitation + 8 exo values), plain MPO without DEP,
lr_actor 1.5e-5, w_effort 1.0, trained 80M -> 130M. Since w_effort went 0.05 -> 1.0 the muscles reduce
effort on their own; the exo's contribution is effort(joint) - effort(ctrl).

### 7.2 Hip-moment reward and domain randomisation (2026-12-16, not trained yet)

**Result of 7.1:** both runs reached 130M. Effort (mean activation^2, 120-130M test episodes) 0.204 exo on vs
0.205 exo off: no benefit. In a 12-episode check of the final policies the squared muscle hip moment was
*higher* with the exo (0.19 vs 0.13 (N.m/kg)^2), and the left motor command was above 90 % of the limit
in 91 % of the steps, unrelated to the measured hip moment (r = -0.02). One seed.

**Torque limit bug (fixed):** deprl's wrapper does not forward `apply_args()`, so `exo_max_torque: 8.0` was
ignored and the exo-powered runs before 2026-12-16 used the URDF's **12 N.m**. `reset()` now applies it. To evaluate
an old checkpoint as trained: `mimic_evaluate.py --exo-max-torque 12`.

**Learning-rate bug (fixed):** resuming loads the old optimiser, whose stored rate replaced the config's. The
7.1 runs therefore used stage 1's `lr_actor` 3.53e-5, not 1.5e-5. `deprl_train.py` now keeps the config's.

**Stage 2 as in Park et al. 2026 (Kang lab):**

| | Park et al. | `stage2hipdr` / `stage2hipdrctrl` |
|---|---|---|
| Controller | one policy for muscles + exo | same |
| Learning rate | restarts at half of stage 1, linear to 0 | same rule (`ScheduledMPO`) |
| Length | 5e7 steps | same |
| Control | matched run, exo torque zero | same |
| Torque limit / low-pass | 12 N.m at 74.5 kg / 0.1 s | 8.9 N.m at 55.3 kg / 0.1 s |
| Algorithm | SAC | MPO (as stage 1) |
| Muscle actions | synergies | 90 separate muscles |
| Reward | speed, effort, joint limits, knee load | AB07 imitation, effort, hip moment |
| Randomised | speed and slope | exo, muscle and ground parameters (below) |

**Hip-moment reward** (`w_bio_hip`): `bio_hip = -w * mean over both hips of (muscle hip-flexion moment / person
mass)^2`. The kinetic term still compares muscles + exo with AB07's net moment, so the exo has to supply the
part the muscles give up.

**Domain randomisation** (`dr_enable`, `scone_exo/randomize.py`), new values every episode:

| Parameter | Range |
|---|---|
| exo mass and inertia | x 0.8-1.2 |
| belt and cuff stiffness | x 0.5-1.5 |
| muscle strength | x 0.85-1.15 |
| ground friction | x 0.7-1.1 |
| delivered / commanded torque, per motor | 0.9-1.1 |
| command delay | 0-25 ms |
| torque low-pass time constant | x 0.6-1.6 |
| encoder bias / noise, velocity noise | +-0.03 rad / 0.01 rad, 0.1 rad/s |

The ranges are estimates. Walking speed and slope (what Park et al. 2026 randomise) are not included: the
AB07 reference is level walking at 1.2 m/s, so they need more reference data. Test episodes during training,
`mimic_evaluate.py` (unless `--randomize`) and Studio playback use the nominal model.

Train: `RUNS="hipdr hipdrctrl" ./scripts/train_mimic_exo_joint.sh` (exo on + motors-off control, 80M -> 130M).

## Next steps

1. Evaluation script for exo checkpoints (exo on vs off, activation per muscle, torque profiles vs gait phase).
2. Matched no-exo-power baseline (`exo_mode: zero`, same steps) for a fair effort comparison.
3. Replace the URDF with the real device (mass, inertia, joint positions, cuff locations, torque limit).
4. Optionally: exo on the AB07-scaled model / imitation policy; interface-force limits in the reward.
