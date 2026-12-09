# -*- coding: utf-8 -*-
"""Train one agent on the CANONICAL full MuJoCo model (closed four-bar, CAD collisions on the Boom),
simulated on the GPU with MuJoCo Warp.  Same PPO/A2C code, observation, action and reward as train.py.

    .venv/Scripts/python.exe train_full.py --task horizontal --robot cvt --seed 0
    .venv/Scripts/python.exe train_full.py --task horizontal --robot cvt --seed 0 --init runs/horizontal_cvt_ppo_s0
Writes runs_full/<name>/{config.json, log.csv, model.pt, eval.json, traj.npz}.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from rljump.full_env import FullJumpEnv
from rljump.ppo import Agent, AlgoConfig, rollout


def evaluate(agent, task, robot, n_envs=512, seed=12345, device="cuda", noise_deg=1.5, record=True, **env_kw):
    """Deterministic policy (mean action).  One episode per environment (fresh start states)."""
    env = FullJumpEnv(task, robot, n_envs=n_envs, device=device, seed=seed, init_noise_deg=noise_deg, **env_kw)
    obs = env.reset()
    done_any = torch.zeros(n_envs, dtype=torch.bool, device=device)
    metric = torch.zeros(n_envs, device=device)
    fell = torch.zeros(n_envs, dtype=torch.bool, device=device)
    landed = torch.zeros(n_envs, dtype=torch.bool, device=device)
    ret = torch.zeros(n_envs, device=device)
    z_land = torch.zeros(n_envs, device=device)
    log = []
    for _ in range(env.max_steps):
        a, _, _, _ = agent.ac.act(obs, deterministic=True)
        obs, r, d, info = env.step(a, log=log if record else None)
        first = d & ~done_any
        metric = torch.where(first, info["metric"], metric)
        fell = torch.where(first, info["fell"], fell)
        landed = torch.where(first, info["landed"], landed)
        z_land = torch.where(first, info["z_hip_land"], z_land)
        ret = ret + r * (~done_any).float()
        done_any = done_any | d
        if bool(done_any.all()):
            break
    m = metric.cpu().numpy()
    m_ok = (metric * (~fell).float()).cpu().numpy()     # failed episodes counted as 0 (vertical keeps
    res = dict(metric_mean_nofail=float(m_ok.mean()),    # the height reached before failing in metric_mean)
               metric_mean=float(m.mean()), metric_std=float(m.std()), metric_median=float(np.median(m)),
               metric_max=float(m.max()), metric_min=float(m.min()),
               fall_rate=float(fell.float().mean()), land_rate=float(landed.float().mean()),
               return_mean=float(ret.mean()), n=n_envs, z_hip_land_mean=float(z_land.mean()),
               simulator="MuJoCo Warp, canonical full model " + env.key)
    traj = None
    if record and log:
        k = int(np.argsort(m)[len(m) // 2])
        traj = {key: torch.stack([s[key][k] for s in log]).float().cpu().numpy() for key in log[0]}
        traj["t"] = np.arange(len(log)) * env.ctrl_dt
        traj["env_index"] = k
        traj["metric"] = m[k]
        kb = int(np.argmax(m))
        traj["qpos_best"] = torch.stack([s["qpos"][kb] for s in log]).float().cpu().numpy()
        traj["metric_best"] = m[kb]
    return res, traj, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="horizontal", choices=["vertical", "horizontal"])
    ap.add_argument("--robot", default="cvt", choices=["fixed", "cvt"])
    ap.add_argument("--algo", default="ppo", choices=["ppo", "a2c"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--n_envs", type=int, default=8192)
    ap.add_argument("--n_steps", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--init", default=None, help="run dir with model.pt to start from (fine-tuning)")
    ap.add_argument("--start_deg", type=float, nargs=2, default=None, metavar=("HIP", "KNEE"),
                    help="start pose [deg] (default: experiment crouch -18 -131.6)")
    ap.add_argument("--arm_zero30", action="store_true",
                    help="CVT model only: action 0 = 30 mm (start length); default maps action 0 to 20 mm")
    ap.add_argument("--l_rate", type=float, default=None,
                    help="CVT model only: input-arm length-rate limit [m/s] (default: ideal, no limit)")
    ap.add_argument("--arm_fixed_mm", type=float, default=None,
                    help="CVT model only: lock the input arm at this length (policy length command ignored)")
    ap.add_argument("--arm_force", type=float, default=None,
                    help="CVT model only: force limit of the length drive [N] (default: no limit)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hidden", type=int, nargs="+", default=None, help="hidden layer sizes, e.g. 512 512 256")
    ap.add_argument("--len_log_std", type=float, default=None, help="starting log std of the length action only")
    ap.add_argument("--out", default="runs_full")
    a = ap.parse_args()
    if a.iters is None:
        a.iters = 150 if a.task == "vertical" else 250
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    name = f"{a.task}_{a.robot}_{a.algo}" + (f"_{a.tag}" if a.tag else "") + f"_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    kw = {k: v for k, v in dict(lr=a.lr, clip=a.clip, lam=a.lam, n_steps=a.n_steps, len_log_std=a.len_log_std,
                                 hidden=tuple(a.hidden) if a.hidden else None).items() if v is not None}
    cfg = AlgoConfig.for_algo(a.algo, **kw)
    env_kw = {} if a.arm_fixed_mm is None else dict(arm_fixed=a.arm_fixed_mm / 1000.0)
    if a.l_rate is not None:
        env_kw["l_rate"] = a.l_rate
    if a.arm_zero30:
        env_kw["arm_zero30"] = True
    if a.arm_force is not None:
        env_kw["arm_force"] = a.arm_force
    if a.start_deg is not None:
        env_kw["start_deg"] = tuple(a.start_deg)
    env = FullJumpEnv(a.task, a.robot, n_envs=a.n_envs, device=dev, seed=a.seed, **env_kw)
    agent = Agent(env.obs_dim, env.act_dim, cfg, dev)
    if a.init:
        ck = torch.load(Path(a.init) / "model.pt", map_location=dev)
        agent.ac.load_state_dict(ck["model"])
    (out / "config.json").write_text(json.dumps(dict(args=vars(a), algo=cfg.to_dict(), model=env.key,
                                                     model_sha256=env.meta["sha256"]), indent=1))
    f = open(out / "log.csv", "w", newline="")
    w = csv.writer(f)
    cols = ["iter", "env_steps", "wall_s", "mean_step_reward", "episodes", "ep_return", "metric",
            "fall_rate", "land_rate", "ep_len", "pi_loss", "v_loss", "entropy", "kl", "clipfrac",
            "lr", "std"]
    w.writerow(cols)
    obs = env.reset()
    t0 = time.time()
    steps = 0
    for it in range(a.iters):
        batch, obs_raw, obs, mrew = rollout(env, agent, obs, cfg.n_steps)
        if not a.init or it > 0:
            agent.ac.norm.update(obs_raw)
        st = agent.update(batch)
        steps += cfg.n_steps * env.n
        es = env.stats_pull()
        row = [it, steps, round(time.time() - t0, 2), mrew, es["episodes"], es["ep_return"], es["metric"],
               es["fall_rate"], es["land_rate"], es["ep_len"], st["pi_loss"], st["v_loss"], st["entropy"],
               st["kl"], st["clipfrac"], st["lr"], st["std"]]
        w.writerow(row)
        if it % 10 == 0 or it == a.iters - 1:
            f.flush()
            print(f"[{name}] it {it:4d} steps {steps/1e6:6.1f}M  t {time.time()-t0:6.0f}s  "
                  f"ret {es['ep_return']:7.3f}  metric {es['metric']:.4f}  fall {es['fall_rate']:.2f}  "
                  f"land {es['land_rate']:.2f}  kl {st['kl']:.4f} lr {st['lr']:.1e} std {st['std']:.3f}",
                  flush=True)
    f.close()
    torch.save(dict(model=agent.ac.state_dict(), obs_dim=env.obs_dim, act_dim=env.act_dim,
                    algo=cfg.to_dict(), task=a.task, robot=a.robot, simulator="full"), out / "model.pt")
    del env
    res, traj, m = evaluate(agent, a.task, a.robot, device=dev, **env_kw)
    res["train_wall_s"] = time.time() - t0
    res["env_steps"] = steps
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    if traj is not None:
        np.savez(out / "traj.npz", **traj)
    np.save(out / "eval_metrics.npy", m)
    print(f"[{name}] EVAL metric mean {res['metric_mean']:.4f} (median {res['metric_median']:.4f}, "
          f"max {res['metric_max']:.4f}) fall {res['fall_rate']:.2f} land {res['land_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
