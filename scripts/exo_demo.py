"""Run the human + hip-exo model and write results for SCONE Studio.

    python scripts/exo_demo.py                                  # walking policy + 'assist' exo, 10 s
    python scripts/exo_demo.py --controller zero                # exo worn, unpowered
    python scripts/exo_demo.py --controller sine --amp 8 --freq 0.9
    python scripts/exo_demo.py --compare                        # same episode: unpowered vs assist
    python scripts/exo_demo.py --no-policy --seconds 2          # no walking policy (muscles at 5 %)

Muscles: the trained H2190 walking policy (newest results/deprl/sconewalk_h2190_v1 checkpoint, or
--checkpoint). It was trained without the exo; it only sees the human part of the observation.
Exo torque (scone_exo/env.py, exo_mode='external'), + = flexion, limited to the URDF effort (12 N.m)
and low-pass filtered (50 ms):
    zero      0
    assist    tau = gain * exo hinge velocity     (simple velocity-proportional assistance)
    sine      tau = amp * sin(2 pi freq t)
    constant  tau = amp

Writes results/exo/<date>_<controller>/: *.sto + model files (open in SCONE Studio: Optimization
Results > scone-rl > exo > ...), exo_demo.png, report.txt.
"""
import argparse
import datetime
import glob
import os
import re
import shutil
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def newest_walking_checkpoint():
    ck = glob.glob(os.path.join(ROOT, "results", "deprl", "sconewalk_h2190_v1", "*", "checkpoints", "step_*.pt"))
    return max(ck, key=lambda p: int(re.search(r"step_(\d+)", p).group(1))) if ck else None


def load_policy(ckpt, n_obs, n_act):
    import gym
    import deprl  # noqa: F401
    run_dir = os.path.dirname(os.path.dirname(ckpt))
    config = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
    g = {}
    exec(config["tonic"]["header"], g)
    agent = eval(config["tonic"]["agent"], g)
    if "mpo_args" in config:
        agent.set_params(**config["mpo_args"])
    agent.initialize(observation_space=gym.spaces.Box(-10000, 10000, (n_obs,), np.float32),
                     action_space=gym.spaces.Box(0, 1, (n_act,), np.float32), seed=0)
    agent.load(ckpt[:-3], only_checkpoint=True)
    return agent


def controller(name, a, env, t):
    if name == "zero":
        return 0.0 * np.ones(env.n_exo)
    if name == "assist":
        _, vel = env.exo_angles()
        return a.gain * vel
    if name == "sine":
        return a.amp * np.sin(2 * np.pi * a.freq * t) * np.ones(env.n_exo)
    if name == "constant":
        return a.amp * np.ones(env.n_exo)
    raise ValueError(name)


def run_episode(env, wrapped, agent, a, ctrl, out_rel, seed):
    np.random.seed(seed)
    env.set_output_dir(out_rel)
    env.store_next = not a.no_sto
    obs = wrapped.reset()
    maxes = np.array([mo["max"] for mo in env.motors])
    rec = {k: [] for k in ("t", "tau", "ang", "vel", "hip", "fif", "act", "x", "power")}
    n_steps = int(round(a.seconds / env.step_size))
    done = False
    for _ in range(n_steps):
        tau_cmd = controller(ctrl, a, env, env.time)
        env.set_exo_command(np.clip(tau_cmd / maxes, -1, 1))
        if agent is not None:
            act = agent.test_step(obs[:env.n_human_obs], muscle_states=wrapped.muscle_states, steps=1e6)
            act = act[0] if act.ndim > 1 else act
        else:
            act = np.full(env.n_muscles, 0.05)
        obs, r, done, _ = wrapped.step(np.r_[act, np.zeros(env.n_exo)])
        ang, vel = env.exo_angles()
        info = env.exo_info()
        rec["t"].append(env.time)
        rec["tau"].append(info["exo_torque"])
        rec["power"].append(info["exo_power"])
        rec["ang"].append(ang)
        rec["vel"].append(vel)
        rec["hip"].append([env.model.find_dof("hip_flexion_r").pos(), env.model.find_dof("hip_flexion_l").pos()])
        rec["fif"].append(info["interface_force"])
        rec["act"].append(np.mean(env.model.muscle_activation_array()))
        rec["x"].append(env.model.com_pos().x)
        if done:
            break
    if not a.no_sto:
        wrapped.write_now()
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["fell"] = bool(done)
    return rec


def summary(name, rec, iface_names):
    T = rec["t"][-1] if len(rec["t"]) else 0
    spd = (rec["x"][-1] - rec["x"][0]) / max(1e-6, rec["t"][-1] - rec["t"][0]) if len(rec["t"]) > 2 else 0
    err = np.degrees(np.sqrt(np.mean((rec["ang"] - rec["hip"]) ** 2, axis=0)))
    lines = [f"[{name}] {T:.2f} s {'(fell)' if rec['fell'] else '(no fall)'}, COM speed {spd:.2f} m/s, "
             f"mean muscle activation {np.mean(rec['act']):.4f}",
             f"  exo torque  peak r/l {np.abs(rec['tau']).max(0).round(1)} N.m, mean |tau| {np.abs(rec['tau']).mean(0).round(2)} N.m",
             f"  exo power   mean r/l {rec['power'].mean(0).round(2)} W (positive = exo does work on the person)",
             f"  exo hinge vs human hip flexion RMS difference r/l {err.round(1)} deg (cuff compliance)",
             "  interface force mean / peak [N]: " + ", ".join(
                 f"{n} {rec['fif'][:, i].mean():.0f} / {rec['fif'][:, i].max():.0f}" for i, n in enumerate(iface_names))]
    return "\n".join(lines)


def plot(recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for k, (name, rec) in enumerate(recs.items()):
        ls = "-" if k == 0 else "--"
        axs[0, 0].plot(rec["t"], rec["tau"][:, 0], ls, color="C0", label=f"{name} right")
        axs[0, 0].plot(rec["t"], rec["tau"][:, 1], ls, color="C1", label=f"{name} left")
        axs[0, 1].plot(rec["t"], np.degrees(rec["hip"][:, 0]), ls, color="k", label=f"{name} human hip r")
        axs[0, 1].plot(rec["t"], np.degrees(rec["ang"][:, 0]), ls, color="C0", label=f"{name} exo hinge r")
        for i, c in enumerate(("C2", "C0", "C1")):
            axs[1, 0].plot(rec["t"], rec["fif"][:, i], ls, color=c, label=f"{name} {['belt', 'cuff r', 'cuff l'][i]}")
        axs[1, 1].plot(rec["t"], rec["power"].sum(1), ls, color="C3", label=f"{name} exo power (both)")
    for ax, ti in zip(axs.flat, ("exo torque [N.m] (+ flexion)", "hip flexion [deg]",
                                 "human-exo interface force [N]", "exo mechanical power [W]")):
        ax.set_title(ti)
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "exo_demo.png"), dpi=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="assist", choices=["zero", "assist", "sine", "constant"])
    ap.add_argument("--gain", type=float, default=3.0, help="assist: N.m per rad/s of hip velocity")
    ap.add_argument("--amp", type=float, default=6.0, help="sine/constant amplitude [N.m]")
    ap.add_argument("--freq", type=float, default=0.9, help="sine frequency [Hz]")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compare", action="store_true", help="also run the same episode with the exo unpowered")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--no-policy", action="store_true")
    ap.add_argument("--no-sto", action="store_true")
    ap.add_argument("--model", default=None, help="exo .scone (default data/exo/H2190_hipexo)")
    ap.add_argument("--label", default="", help="added to the result folder name (e.g. link)")
    a = ap.parse_args()

    import gym
    import scone_exo  # noqa: F401  (registers the env, patches deprl's SconeWrapper)
    from deprl.env_wrappers import apply_wrapper

    kw = dict(exo_mode="external")
    if a.model:
        kw["model_file"] = os.path.abspath(a.model)
    env = gym.make("sconewalk_h2190_hipexo-v0", **kw).unwrapped
    wrapped = apply_wrapper(env)
    agent = None
    ckpt = None if a.no_policy else (a.checkpoint or newest_walking_checkpoint())
    if not a.no_policy and ckpt is None:
        sys.exit("no walking checkpoint found: pass --checkpoint or --no-policy")
    # use the env settings the policy was trained with (control step 25 ms, reward/initial state)
    cfg_file = os.path.join(os.path.dirname(os.path.dirname(ckpt)), "config.yaml") if ckpt else \
        os.path.join(ROOT, "configs", "deprl", "sconeexo_h2190_hipexo.yaml")
    env_args = dict(yaml.safe_load(open(cfg_file)).get("env_args") or {})
    env_args["exo_mode"] = "external"
    wrapped.merge_args(env_args)
    if ckpt:
        agent = load_policy(ckpt, env.n_human_obs, env.n_muscles)
        print(f"walking policy: {os.path.relpath(ckpt, ROOT)} (control step {env.step_size * 1000:.0f} ms)")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{a.label + '_' if a.label else ''}{a.controller}" + ("_vs_zero" if a.compare else "")
    out = os.path.join(ROOT, "results", "exo", name)
    os.makedirs(out, exist_ok=True)
    mdir = os.path.dirname(env.model_file)
    ctrls = (["zero"] if a.compare and a.controller != "zero" else []) + [a.controller]
    recs, txt = {}, []
    for c in ctrls:
        rel = os.path.join("scone-rl", "exo", name, c)
        os.makedirs(os.path.join(out, c), exist_ok=True)
        # model files next to the .sto so SCONE Studio can replay it (config.scone = the model)
        for f in os.listdir(mdir):
            if f.endswith((".hfd", ".zml", ".obj", ".mtl", ".stl", ".vtp")):   # model + mesh files
                shutil.copy(os.path.join(mdir, f), os.path.join(out, c))
        shutil.copy(env.model_file, os.path.join(out, c, "config.scone"))
        recs[c] = run_episode(env, wrapped, agent, a, c, rel, a.seed)
        txt.append(summary(c, recs[c], env.exo_meta["interfaces"]))
        print(txt[-1])
    if len(recs) == 2:
        z, s = recs["zero"], recs[a.controller]
        n = min(len(z["act"]), len(s["act"]))
        d = 100 * (np.mean(s["act"][:n]) - np.mean(z["act"][:n])) / np.mean(z["act"][:n])
        txt.append(f"mean muscle activation, {a.controller} vs unpowered (first {n * env.step_size:.1f} s): {d:+.1f} % "
                   "(the walking policy was trained without the exo: this is not an optimised result)")
        print(txt[-1])
    head = [f"model {env.model_file}", f"exo mass {env.exo_meta['exo_mass']} kg, motors "
            + ", ".join(f"{m['joint']} +/-{m['max_torque']} N.m" for m in env.exo_meta["motors"]),
            f"controller {a.controller} (gain {a.gain}, amp {a.amp}, freq {a.freq}), seed {a.seed}"]
    open(os.path.join(out, "report.txt"), "w").write("\n".join(head + txt) + "\n")
    plot(recs, out)
    print(f"wrote {os.path.relpath(out, ROOT)}/ (report.txt, exo_demo.png" + ("" if a.no_sto else ", .sto for SCONE Studio") + ")")


if __name__ == "__main__":
    main()
