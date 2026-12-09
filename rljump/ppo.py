# -*- coding: utf-8 -*-
"""Proximal Policy Optimization (clipped surrogate) and A2C, written from scratch in PyTorch.

Both algorithms share the same actor-critic network, rollout storage and GAE(lambda); they
differ only in the policy loss and in how many gradient passes are made over each batch:
    PPO : clipped importance-ratio surrogate, several epochs x minibatches, KL-adaptive lr
    A2C : vanilla advantage policy gradient (-log pi * A), one full-batch step, fixed lr
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn


@dataclass
class AlgoConfig:
    algo: str = "ppo"            # "ppo" | "a2c"
    n_steps: int = 32            # rollout length per environment per iteration
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    vf_coef: float = 1.0
    ent_coef: float = 0.0
    max_grad_norm: float = 1.0
    target_kl: float = 0.01      # for the adaptive learning rate (PPO)
    adaptive_lr: bool = True
    init_log_std: float = -0.5
    hidden: tuple = (256, 256, 128)
    len_log_std: float = None     # starting log std of the input-link length action only (variable leg)

    @staticmethod
    def for_algo(algo, **kw):
        if algo == "a2c":
            base = dict(algo="a2c", epochs=1, minibatches=1, lr=5e-4, adaptive_lr=False)
        else:
            base = dict(algo="ppo")
        base.update(kw)
        return AlgoConfig(**base)

    def to_dict(self):
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


class RunningNorm(nn.Module):
    """Running mean / variance of observations (Welford, batched)."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bn
        self.mean += delta * bn / tot
        self.var = (self.var * self.count + bv * bn + delta ** 2 * self.count * bn / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-5.0, 5.0)


def mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256, 128), init_log_std=-0.5, len_log_std=None):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(obs_dim, hidden, 1)
        ls = torch.full((act_dim,), float(init_log_std))
        if len_log_std is not None and act_dim == 3:
            ls[2] = float(len_log_std)
        self.log_std = nn.Parameter(ls)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs_n):
        mu = self.actor(obs_n)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs_n):
        return self.critic(obs_n).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = self.norm(obs)
        d = self.dist(o)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.value(o), o


class Agent:
    def __init__(self, obs_dim, act_dim, cfg: AlgoConfig, device):
        self.cfg, self.dev = cfg, device
        self.ac = ActorCritic(obs_dim, act_dim, tuple(cfg.hidden), cfg.init_log_std, cfg.len_log_std).to(device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr)
        self.lr = cfg.lr

    def gae(self, rew, val, done, last_val):
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = torch.zeros_like(last_val)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nonterm = 1.0 - done[t].float()
            delta = rew[t] + self.cfg.gamma * nv * nonterm - val[t]
            last = delta + self.cfg.gamma * self.cfg.lam * nonterm * last
            adv[t] = last
        return adv, adv + val

    def update(self, buf):
        c = self.cfg
        obs, act, logp_old = buf["obs_n"], buf["act"], buf["logp"]
        adv, ret = buf["adv"], buf["ret"]
        N = obs.shape[0]
        mb = N // c.minibatches
        stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, kl=0.0, clipfrac=0.0)
        n_upd = 0
        for _ in range(c.epochs):
            perm = torch.randperm(N, device=self.dev)
            for k in range(c.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                o, a, lo, A, R = obs[idx], act[idx], logp_old[idx], adv[idx], ret[idx]
                A = (A - A.mean()) / (A.std() + 1e-8)
                d = self.ac.dist(o)
                logp = d.log_prob(a).sum(-1)
                ent = d.entropy().sum(-1).mean()
                ratio = torch.exp(logp - lo)
                if c.algo == "ppo":
                    s1 = ratio * A
                    s2 = ratio.clamp(1 - c.clip, 1 + c.clip) * A
                    pi_loss = -torch.min(s1, s2).mean()
                else:                                   # A2C
                    pi_loss = -(logp * A).mean()
                v = self.ac.value(o)
                v_loss = (v - R).pow(2).mean()
                loss = pi_loss + c.vf_coef * v_loss - c.ent_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (lo - logp).mean()   # approx KL(old||new)
                    cf = ((ratio - 1).abs() > c.clip).float().mean()
                if c.adaptive_lr:
                    if kl > 2.0 * c.target_kl:
                        self.lr = max(1e-5, self.lr / 1.5)
                    elif kl < 0.5 * c.target_kl:
                        self.lr = min(1e-2, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["kl"] += float(kl)
                stats["clipfrac"] += float(cf)
                n_upd += 1
        for k in stats:
            stats[k] /= max(n_upd, 1)
        stats["lr"] = self.lr
        stats["std"] = float(self.ac.log_std.exp().mean())
        return stats


def rollout(env, agent, obs, n_steps):
    """Collect n_steps x n_envs transitions with the current stochastic policy."""
    T, N = n_steps, env.n
    dev = env.dev
    buf = {k: [] for k in ("obs_raw", "obs_n", "act", "logp", "val", "rew", "done")}
    for _ in range(T):
        a, logp, v, o_n = agent.ac.act(obs)
        nobs, r, d, _ = env.step(a)
        buf["obs_raw"].append(obs)
        buf["obs_n"].append(o_n)
        buf["act"].append(a)
        buf["logp"].append(logp)
        buf["val"].append(v)
        buf["rew"].append(r)
        buf["done"].append(d)
        obs = nobs
    out = {k: torch.stack(v) for k, v in buf.items()}
    with torch.no_grad():
        last_val = agent.ac.value(agent.ac.norm(obs))
    adv, ret = agent.gae(out["rew"], out["val"], out["done"], last_val)
    flat = lambda x: x.reshape(T * N, *x.shape[2:])
    batch = dict(obs_n=flat(out["obs_n"]), act=flat(out["act"]), logp=flat(out["logp"]),
                 adv=flat(adv), ret=flat(ret))
    return batch, out["obs_raw"].reshape(T * N, -1), obs, float(out["rew"].mean())
