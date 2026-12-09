# -*- coding: utf-8 -*-
"""Jump environment on the CANONICAL full MuJoCo model, simulated on the GPU with MuJoCo Warp.

Model files (params/full/*.xml) are exported from the research code by tools/export_full_models.py:
  * closed four-bar knee (crank -> coupler -> output arm, equality constraint), deployed fitted
    masses / inertias / joint damping / friction / rotor inertia,
  * vertical task: robot on the vertical rail;  horizontal task: robot on the measured-mass Boom
    (two passive rotations) with the robot CAD outer shapes colliding with the floor,
  * CVT robot: the research moving-pin model (slide joint on the coupler pin = input-arm length
    10..30 mm) driven by a stiff position servo ("arm length goes where commanded").

Not included (disclosed in the report): the twin's fitted command-layer corrections that act on the
PD command (command->torque conversion, low-speed support terms, knee spring driven by the command,
CVT transmission loss).  The policy commands motor torque directly; the motor speed-torque limit is
applied inside the GPU step at every physics step.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

wp.config.quiet = True
FULL = Path(__file__).resolve().parent.parent / "params" / "full"
START_Q1, START_Q2 = math.radians(-18.0), math.radians(-131.6)   # research start (user coords)
# research all-phase motor-angle safety box (user decision 2026-09-22, jump_motor_limits.py):
# hip q1 in [-120, 90] deg, crank (q2 + 180) in [2, 170] deg  ->  crank q2 in [-178, -10] deg.
# The canonical model has no joint stops, so leaving the box (e.g. the knee folding backwards
# through the straight pose) ends the episode as a failure.
ARM_ARMATURE, ARM_KP, ARM_KV = 1.0, 1.0e6, 2000.0   # ideal input-arm length drive (see FullJumpEnv.__init__)
Q1_BOX = (math.radians(-120.0), math.radians(90.0))
Q2_BOX = (math.radians(-178.0), math.radians(-10.0))
PARAMS = Path(__file__).resolve().parent.parent / "params"
L_MAX = 0.030   # input-arm hardware range 10-30 mm


class RatioTable:
    """Bilinear lookup of r(phi, l) and the minimum feasible arm length l_req(phi)."""

    def __init__(self, device, r_min_key="lreq_25"):
        z = np.load(PARAMS / "cvt_ratio_table.npz")
        self.phi0, self.dphi = float(z["phi"][0]), float(z["phi"][1] - z["phi"][0])
        self.l0, self.dl = float(z["l"][0]), float(z["l"][1] - z["l"][0])
        self.nphi, self.nl = len(z["phi"]), len(z["l"])
        r = np.nan_to_num(z["r"], nan=0.0)
        self.r = torch.tensor(r, dtype=torch.float32, device=device)
        lreq = z[r_min_key].copy()
        lreq[np.isnan(lreq)] = L_MAX
        self.lreq = torch.tensor(lreq, dtype=torch.float32, device=device)
        self.r_min = int(r_min_key[-2:]) / 100.0

    def _phi_idx(self, phi):
        u = ((phi - self.phi0) / self.dphi).clamp(0, self.nphi - 1.001)
        i = u.floor().long()
        return i, u - i

    def l_required(self, phi):
        i, w = self._phi_idx(phi)
        # conservative: max of the two neighbours (keeps us inside the feasible set)
        return torch.maximum(self.lreq[i], self.lreq[i + 1])

    def ratio(self, phi, l):
        i, w = self._phi_idx(phi)
        v = ((l - self.l0) / self.dl).clamp(0, self.nl - 1.001)
        j = v.floor().long()
        u = v - j
        r00, r01 = self.r[i, j], self.r[i, j + 1]
        r10, r11 = self.r[i + 1, j], self.r[i + 1, j + 1]
        r = (1 - w) * ((1 - u) * r00 + u * r01) + w * ((1 - u) * r10 + u * r11)
        return r.clamp(min=0.05)
FOOT_R = 0.021


@wp.func
def _envelope(tau: float, w: float) -> float:
    line = wp.clamp(31.0 * (1.0 - wp.abs(w) / 50.27), 0.0, 15.0)
    lim = float(15.0)
    if tau * w > 0.0:
        lim = line
    return wp.clamp(tau, -lim, lim)


@wp.kernel
def _motor_kernel(qvel: wp.array2d(dtype=float), act: wp.array2d(dtype=float),
                  ctrl: wp.array2d(dtype=float), dof_h: int, dof_c: int, u_h: int, u_c: int):
    w = wp.tid()
    wh = -qvel[w, dof_h]                     # user coordinates = minus MuJoCo joint coordinates
    wc = -qvel[w, dof_c]
    ctrl[w, u_h] = -_envelope(act[w, 0], wh)
    ctrl[w, u_c] = -_envelope(act[w, 1], wc)


class FullJumpEnv:
    def __init__(self, task="vertical", robot="fixed", n_envs=4096, device="cuda", seed=0,
                 ctrl_dt=0.01, init_noise_deg=1.5, chunk=5, n_starts=1024, l_rate=None, angle_box=True, arm_fixed=None, ideal_arm=True,
                 arm_zero30=False, start_deg=None, arm_force=None, **_):
        assert task in ("vertical", "horizontal") and robot in ("fixed", "cvt")
        self.task, self.robot, self.n, self.dev = task, robot, n_envs, device
        self.cvt = robot == "cvt"
        self.angle_box = bool(angle_box)   # False only for the transfer study (dynamics gap without the rule)
        # CVT model with the input arm locked at one length [m] (the policy's length command is ignored):
        # tests whether a shorter FIXED arm beats 30 mm, i.e. whether the CVT policy missed a better optimum
        self.arm_fixed = None if arm_fixed is None else float(arm_fixed)
        # arm_zero30: action 0 = 30 mm (the length the robot starts at), so an untrained policy does not jerk the
        # pin 30 -> 20 mm at t=0 (with the ideal drive that jerk kicks the knee: first-iteration failure 0.99 vs 0.51)
        self.arm_zero30 = bool(arm_zero30)
        # optional length-rate limit [m/s] on the arm command:
        # a real lead-screw drive cannot move the pin instantly, and a slow drive can put little work into the leg
        self.l_rate = None if l_rate is None else float(l_rate)
        self.key = ("rail" if task == "vertical" else "boom") + "_" + robot
        self.meta = json.loads((FULL / "meta.json").read_text(encoding="utf-8"))[self.key]
        self.m = mujoco.MjModel.from_xml_path(str(FULL / f"{self.key}.xml"))
        m = self.m
        if self.cvt and ideal_arm:     # ideal_arm=False only to re-audit runs made before the fix
            # 2026-12-09 fix. The research moving-pin model carries the REAL length drive: reflected
            # lead-screw inertia (armature 201 kg on the slide) and a soft servo (kp 2e4, kv 200).
            # Its natural period is about 0.6 s, so during a 0.1-0.15 s push the arm could hardly move.
            # This project assumes an IDEAL length drive (the arm follows the command whatever the load),
            # so the slide gets a small armature and a stiff, critically damped servo instead:
            # natural frequency about 930 rad/s (settles within a few ms), 0.5 mm error under a 500 N load.
            # The servo force acts along the input arm, i.e. through the crank axis: it adds no crank torque.
            jd = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "input_arm_slide")]
            ua = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_servo")
            m.dof_armature[jd] = ARM_ARMATURE
            m.actuator_gainprm[ua, 0] = ARM_KP
            m.actuator_biasprm[ua, 1] = -ARM_KP
            m.actuator_biasprm[ua, 2] = -ARM_KV
        # optional force limit [N] on the length drive (204 N = rated push force of the real lead-screw drive)
        self.arm_force = None if arm_force is None else float(arm_force)
        if self.cvt and self.arm_force is not None:
            ua = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_servo")
            m.actuator_forcelimited[ua] = 1
            m.actuator_forcerange[ua] = [-self.arm_force, self.arm_force]
        self.sim_dt = float(m.opt.timestep)
        self.ctrl_dt = ctrl_dt
        self.nsub = int(round(ctrl_dt / self.sim_dt))
        self.chunk = chunk
        assert self.nsub % chunk == 0
        self.T = 1.2 if task == "vertical" else 1.5
        self.max_steps = int(round(self.T / ctrl_dt))
        self.act_dim = 3 if self.cvt else 2
        self.obs_dim = 12
        self.knee_floor = 0.01 if task == "vertical" else 0.025
        self.p = type("P", (), dict(model=self.key, xml_sha256=self.meta["sha256"]))()
        qa, da = self.meta["qposadr"], self.meta["dofadr"]
        self.iq = {k: int(v) for k, v in qa.items()}
        self.iv = {k: int(v) for k, v in da.items()}
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.j_hip, self.j_knee = jid("hip"), jid("knee")
        self.g_foot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "foot")
        self.u_h = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "hip_motor")
        self.u_c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "knee_motor")
        self.u_arm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_servo") if self.cvt else -1
        self.table = RatioTable(device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(seed))
        # start pose (hip, knee) [deg, user coords]; default = the experiment's crouch. start_deg lets the
        # deeper start found by the research CMA-ES trajectory optimisation be used instead.
        self.q_start = ((START_Q1, START_Q2) if start_deg is None
                        else (math.radians(start_deg[0]), math.radians(start_deg[1])))
        self._make_starts(n_starts, math.radians(init_noise_deg), seed)
        # ---- GPU model / data
        d = mujoco.MjData(m)
        d.qpos[:] = self.starts_np[0]
        mujoco.mj_forward(m, d)
        self.wm = mjw.put_model(m)
        self.wd = mjw.put_data(m, d, nworld=n_envs, nconmax=24 if task == "horizontal" else 8,
                                 njmax=160 if task == "horizontal" else 48)
        self.act_wp = wp.zeros((n_envs, 2), dtype=float)
        T = wp.to_torch
        self.qpos, self.qvel, self.ctrl = T(self.wd.qpos), T(self.wd.qvel), T(self.wd.ctrl)
        self.xanchor, self.gxpos = T(self.wd.xanchor), T(self.wd.geom_xpos)
        self.act_t = T(self.act_wp)
        self.warm = T(self.wd.qacc_warmstart)
        # contact list (all worlds): used to fail an episode when a part other than the foot touches
        # the floor (the CAD outer shapes collide on the Boom model)
        self.c_geom, self.c_world = T(self.wd.contact.geom), T(self.wd.contact.worldid)
        self.c_dist, self.nacon = T(self.wd.contact.dist), T(self.wd.nacon)
        self.g_floor = int(np.flatnonzero(m.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE))[0])
        self.c_ar = torch.arange(self.c_geom.shape[0], device=device)
        mjw.step(self.wm, self.wd)            # compile kernels before capture
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(chunk):
                wp.launch(_motor_kernel, dim=n_envs, inputs=[self.wd.qvel, self.act_wp, self.wd.ctrl,
                                                             self.iv["hip"], self.iv["knee_motor"],
                                                             self.u_h, self.u_c])
                mjw.step(self.wm, self.wd)
        self.graph = cap.graph
        # ---- episode state
        z = lambda dt=torch.float32: torch.zeros(n_envs, device=device, dtype=dt)
        self.t = z(torch.long)
        self.took_off, self.landed, self.fell, self.apex = z(torch.bool), z(torch.bool), z(torch.bool), z(torch.bool)
        self.airtime, self.z_best, self.z0 = z(), z(), z()
        self.x_hip0, self.x_foot_to, self.x_foot_land = z(), z(), z()
        self.x_hip_land, self.z_hip_land, self.x_hip_to = z(), z(), z()
        self.safe, self.airborne = z(torch.bool), z(torch.bool)
        self.land_q, self.contact, self.ep_ret = z(), z(), z()
        self.vx, self.vz, self.r = z(), z(), torch.ones(n_envs, device=device)
        self.x_prev, self.z_prev = z(), z()
        self.l_eff = torch.full((n_envs,), 0.03, device=device)
        self.l_cmd = torch.full((n_envs,), 0.03, device=device)
        self.stats_reset()
        self.reset_where(torch.ones(n_envs, dtype=torch.bool, device=device))

    # ------------------------------------------------------------------ start states (CPU, exact)
    def _make_starts(self, K, noise, seed):
        m = self.m
        d = mujoco.MjData(m)
        rng = np.random.default_rng(seed + 777)
        dq = rng.uniform(-noise, noise, size=(K, 2))
        dq[0] = 0.0                                   # start 0 = nominal pose
        qs = []
        hor = self.task == "horizontal"
        for k in range(K):
            q1, q2 = self.q_start[0] + dq[k, 0], self.q_start[1] + dq[k, 1]
            d.qpos[:] = self.meta["qpos_start_leg"]
            d.qpos[self.iq["hip"]] = -q1 - math.pi / 2
            d.qpos[self.iq["knee_motor"]] = -q2         # 30 mm arm at start -> parallelogram
            d.qpos[self.iq["cpin"]] = q2
            d.qpos[self.iq["knee"]] = -q2
            if self.cvt:
                d.qpos[self.iq["input_arm_slide"]] = 0.0
            target = FOOT_R + 0.001
            if not hor:
                mujoco.mj_kinematics(m, d)
                d.qpos[self.iq["base_z"]] += target - d.geom_xpos[self.g_foot][2]
            else:
                ip = self.iq["boom_pitch"]
                for _ in range(8):                    # Newton on the Boom pitch angle
                    mujoco.mj_kinematics(m, d)
                    f0 = d.geom_xpos[self.g_foot][2] - target
                    d.qpos[ip] += 1e-5
                    mujoco.mj_kinematics(m, d)
                    f1 = d.geom_xpos[self.g_foot][2] - target
                    d.qpos[ip] -= 1e-5
                    d.qpos[ip] -= f0 / ((f1 - f0) / 1e-5)
            mujoco.mj_kinematics(m, d)
            qs.append(d.qpos.copy())
        self.starts_np = np.array(qs)
        self.starts = torch.tensor(self.starts_np, dtype=torch.float32, device=self.dev)
        # forward (travel) direction in the horizontal plane at the start: hip -> knee
        d.qpos[:] = self.starts_np[0]
        mujoco.mj_forward(m, d)
        f0 = (d.xanchor[self.j_knee] - d.xanchor[self.j_hip])[:2]
        self.f0 = torch.tensor(f0 / np.linalg.norm(f0), dtype=torch.float32, device=self.dev)
        self.yaw_sz = 0.0
        # Boom geometry for the forward (arc) distance: x = sgn * R0 * (yaw - yaw0)
        if hor:
            d.qpos[:] = self.starts_np[0]
            mujoco.mj_forward(m, d)
            jy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "boom_yaw")
            piv, ax = d.xanchor[jy].copy(), d.xaxis[jy].copy()
            hip, knee = d.xanchor[self.j_hip].copy(), d.xanchor[self.j_knee].copy()
            v = np.cross(ax, hip - piv)
            # 2026-12-09 fix (user): the robot jumps AWAY from the side the knee points to (the research
            # CMA-ES jumps the same way). Earlier runs used knee - hip here, i.e. they jumped toward the knee.
            fwd = hip - knee
            fwd[2] = 0.0
            self.sgn = float(np.sign(v @ fwd))
            rv = hip - piv
            self.R0 = float(np.hypot(rv[0], rv[1]))
            self.yaw0 = float(d.qpos[self.iq["boom_yaw"]])
            self.yaw_sz = float(np.sign(ax[2]))

    # ------------------------------------------------------------------ helpers (torch views)
    def _hip(self):
        return self.xanchor[:, self.j_hip]

    def _x(self):
        if self.task == "horizontal":
            return self.sgn * self.R0 * (self.qpos[:, self.iq["boom_yaw"]] - self.yaw0)
        return torch.zeros(self.n, device=self.dev)

    def _fwd(self):
        if self.task == "horizontal":
            a = self.yaw_sz * (self.qpos[:, self.iq["boom_yaw"]] - self.yaw0)
            c, s = torch.cos(a), torch.sin(a)
            return torch.stack([c * self.f0[0] - s * self.f0[1], s * self.f0[0] + c * self.f0[1]], 1)
        return self.f0[None, :].expand(self.n, 2)

    def _z(self):
        return self._hip()[:, 2]

    def _gap(self):
        return self.gxpos[:, self.g_foot, 2] - FOOT_R

    def _knee_z(self):
        return self.xanchor[:, self.j_knee, 2]

    def _floor_contacts(self, foot):
        """Per world: is there an active contact between the floor and the foot (foot=True) or any other
        geom (foot=False)?  MuJoCo keeps a contact (and its force) while dist < margin, so membership in the
        contact list -- not the foot's height -- tells whether the floor is pushing."""
        g = self.c_geom
        valid = self.c_ar < self.nacon[0]
        if foot:
            sel = ((g[:, 0] == self.g_floor) & (g[:, 1] == self.g_foot)) | \
                  ((g[:, 1] == self.g_floor) & (g[:, 0] == self.g_foot))
        else:
            sel = ((g[:, 0] == self.g_floor) & (g[:, 1] != self.g_foot)) | \
                  ((g[:, 1] == self.g_floor) & (g[:, 0] != self.g_foot))
        out = torch.zeros(self.n, dtype=torch.float32, device=self.dev)
        out.index_add_(0, self.c_world.long().clamp(0, self.n - 1), (valid & sel).float())
        return out > 0

    def _body_touch(self):
        return self._floor_contacts(foot=False)

    def qh(self):
        return -self.qpos[:, self.iq["hip"]] - math.pi / 2

    def qk(self):
        return -self.qpos[:, self.iq["knee"]]

    def length(self):
        if self.cvt:
            return 0.03 + self.qpos[:, self.iq["input_arm_slide"]]
        return torch.full((self.n,), 0.03, device=self.dev)

    # ------------------------------------------------------------------ episode stats
    def stats_reset(self):
        self.st = {k: torch.zeros((), device=self.dev) for k in ("n", "ret", "metric", "fell", "landed", "len")}

    def stats_pull(self):
        s = {k: float(v) for k, v in self.st.items()}
        n = max(s["n"], 1.0)
        out = dict(episodes=s["n"], ep_return=s["ret"] / n, metric=s["metric"] / n,
                   fall_rate=s["fell"] / n, land_rate=s["landed"] / n, ep_len=s["len"] / n)
        self.stats_reset()
        return out

    # ------------------------------------------------------------------ reset
    def reset_where(self, m):
        idx = torch.randint(0, self.starts.shape[0], (self.n,), device=self.dev, generator=self.gen)
        mm = m[:, None]
        self.qpos.copy_(torch.where(mm, self.starts[idx], self.qpos))
        self.qvel.copy_(torch.where(mm, torch.zeros_like(self.qvel), self.qvel))
        self.warm.copy_(torch.where(mm, torch.zeros_like(self.warm), self.warm))
        self.ctrl.copy_(torch.where(mm, torch.zeros_like(self.ctrl), self.ctrl))
        mjw.kinematics(self.wm, self.wd)
        w = lambda a, b: torch.where(m, a, b)
        zero = torch.zeros(self.n, device=self.dev)
        f = torch.zeros_like(self.took_off)
        z0, x0 = self._z(), self._x()
        self.t = torch.where(m, torch.zeros_like(self.t), self.t)
        self.took_off, self.landed, self.fell, self.apex = w(f, self.took_off), w(f, self.landed), w(f, self.fell), w(f, self.apex)
        self.airtime, self.airborne, self.safe, self.land_q = w(zero, self.airtime), w(f, self.airborne), w(f, self.safe), w(zero, self.land_q)
        self.z_best, self.z0, self.x_hip0 = w(z0, self.z_best), w(z0, self.z0), w(x0, self.x_hip0)
        self.x_hip_land, self.z_hip_land, self.x_hip_to = w(x0, self.x_hip_land), w(zero, self.z_hip_land), w(x0, self.x_hip_to)
        self.x_foot_to, self.x_foot_land = w(x0, self.x_foot_to), w(x0, self.x_foot_land)
        self.contact = w(torch.ones_like(zero), self.contact)
        self.ep_ret = w(zero, self.ep_ret)
        self.vx, self.vz = w(zero, self.vx), w(zero, self.vz)
        self.x_prev, self.z_prev = w(x0, self.x_prev), w(z0, self.z_prev)
        self.l_eff = w(torch.full_like(zero, 0.03), self.l_eff)
        self.l_cmd = w(torch.full_like(zero, 0.03), self.l_cmd)
        self.r = w(torch.ones_like(zero), self.r)

    def reset(self):
        self.reset_where(torch.ones(self.n, dtype=torch.bool, device=self.dev))
        return self.obs()

    def obs(self):
        return torch.stack([
            self._z() - 0.35, self.vx * 0.3, self.vz * 0.3, self.qh(), self.qk(),
            -self.qvel[:, self.iv["hip"]] * 0.05, -self.qvel[:, self.iv["knee"]] * 0.05,
            (self.length() - 0.02) / 0.01, self.r, self.contact, self.took_off.float(),
            self.t.float() / self.max_steps], 1)

    # ------------------------------------------------------------------ step
    def step(self, action, log=None):
        a = action.clamp(-1.0, 1.0)
        self.act_t.copy_(15.0 * a[:, :2])
        phi = self.qpos[:, self.iq["knee"]]            # knee flexion [rad]
        if self.cvt:
            if self.arm_zero30:
                l_tgt = (0.030 + 0.020 * a[:, 2]).clamp(0.010, 0.030)
            else:
                l_tgt = (0.020 + 0.010 * a[:, 2]).clamp(0.010, 0.030)
            if self.arm_fixed is not None:
                l_tgt = torch.full_like(l_tgt, self.arm_fixed)
            if self.l_rate is not None:
                smax = self.l_rate * self.ctrl_dt
                self.l_cmd = self.l_cmd + (l_tgt - self.l_cmd).clamp(-smax, smax)
                l_tgt = self.l_cmd
            # keep the four-bar closable (ratio r >= 0.25 at the current knee angle, +2 deg margin)
            lreq = torch.maximum(self.table.l_required(phi - 0.035), self.table.l_required(phi + 0.035))
            self.l_eff = torch.maximum(l_tgt, lreq)
            self.ctrl[:, self.u_arm] = self.l_eff - 0.03
        x_before = self._x().clone()
        zb_before = self.z_best.clone()
        torch.cuda.synchronize()
        cdt = self.chunk * self.sim_dt
        for _ in range(self.nsub // self.chunk):
            wp.capture_launch(self.graph)
            wp.synchronize()
            bad = ~torch.isfinite(self.qpos).all(1)
            if bool(bad.any()):
                self.qpos[bad] = self.starts[0]
                self.qvel[bad] = 0.0
            x, zh, gap, zk = self._x(), self._z(), self._gap(), self._knee_z()
            self.vx = (x - self.x_prev) / cdt
            self.vz = (zh - self.z_prev) / cdt
            self.x_prev, self.z_prev = x.clone(), zh.clone()
            alive = ~(self.landed | self.fell | self.apex)
            # foot contact from the contact list (2026-12-09 fix: the old height test 'gap < 1 mm' called the
            # foot airborne while it was still pushing inside the contact margin on the tilting Boom, which
            # moved the takeoff point ~0.2 m back and inflated the horizontal distance)
            incontact = self._floor_contacts(foot=True)
            self.contact = incontact.float()
            new_land = alive & self.airborne & (self.airtime > 0.02) & incontact
            lift = alive & ~self.airborne & ~incontact & (gap > 0.002)
            self.took_off = self.took_off | lift
            self.x_hip_to = torch.where(lift, x, self.x_hip_to)
            flying = (self.airborne | lift) & ~incontact
            self.airtime = torch.where(flying, self.airtime + cdt, torch.zeros_like(self.airtime))
            self.airborne = flying
            self.x_hip_land = torch.where(new_land, x, self.x_hip_land)
            self.z_hip_land = torch.where(new_land, zh, self.z_hip_land)
            xf = self.gxpos[:, self.g_foot]
            hipp = self._hip()
            fdx = ((xf - hipp)[:, :2] * self._fwd()).sum(1).abs()   # foot-hip distance along travel
            ok = (zh >= 0.20) & (zk >= 0.12) & (fdx <= 0.30)
            self.safe = torch.where(new_land, ok, self.safe)
            q = (((zk - 0.025) / 0.095).clamp(0, 1) * ((zh - 0.06) / 0.14).clamp(0, 1)
                 * ((0.45 - fdx) / 0.15).clamp(0, 1))
            self.land_q = torch.where(new_land, torch.where(ok, torch.ones_like(q), q), self.land_q)
            self.landed = self.landed | new_land
            self.z_best = torch.where(alive, torch.maximum(self.z_best, zh), self.z_best)
            if self.task == "vertical":
                self.apex = self.apex | (alive & self.took_off & (self.qvel[:, self.iv["base_z"]] < 0))
            q1, q2 = self.qh(), -self.qpos[:, self.iq["knee_motor"]]
            out_box = (q1 < Q1_BOX[0]) | (q1 > Q1_BOX[1]) | (q2 < Q2_BOX[0]) | (q2 > Q2_BOX[1])
            if not self.angle_box:
                out_box = torch.zeros_like(out_box)
            self.fell = self.fell | (alive & ((zk < self.knee_floor) | (zh < 0.06) | bad | out_box
                                              | self._body_touch()))
        phi = self.qpos[:, self.iq["knee"]]
        self.r = self.table.ratio(phi, self.length())
        self.t = self.t + 1
        timeout = self.t >= self.max_steps
        x = self._x()
        if self.task == "vertical":
            rew = 10.0 * (self.z_best - zb_before) - 1.0 * self.fell.float()
            done = self.apex | self.fell | timeout
            metric = self.z_best
        else:
            rew = 10.0 * (x - x_before)
            done = self.landed | self.fell | timeout
            progress = x - self.x_hip0
            good = self.landed & self.safe & ~self.fell
            dist = self.x_hip_land - self.x_hip_to
            metric = torch.where(good, dist, torch.zeros_like(progress))
            shaped = torch.where(self.landed & ~self.fell, dist * (0.5 + 0.5 * self.land_q),
                                 torch.zeros_like(progress))
            rew = rew + torch.where(done, 10.0 * (shaped - progress), torch.zeros_like(rew))
            rew = rew - 1.0 * self.fell.float()
        self.ep_ret = self.ep_ret + rew
        if log is not None:
            log.append(self.snapshot(a))
        df = done.float()
        landed_ok = (self.landed & self.safe) | self.apex
        self.st["n"] += df.sum()
        self.st["ret"] += (self.ep_ret * df).sum()
        self.st["metric"] += (metric * df).sum()
        self.st["fell"] += (self.fell.float() * df).sum()
        self.st["landed"] += (landed_ok.float() * df).sum()
        self.st["len"] += (self.t.float() * df).sum()
        info = dict(metric=metric, done=done, fell=self.fell.clone(), landed=landed_ok.clone(),
                    foot_dist=self.x_hip_land - self.x_hip_to, z_hip_land=self.z_hip_land.clone())
        self.reset_where(done)
        return self.obs(), rew, done, info

    def snapshot(self, a):
        wh = -self.qvel[:, self.iv["hip"]]
        wc = -self.qvel[:, self.iv["knee_motor"]]
        th, tc = -self.ctrl[:, self.u_h], -self.ctrl[:, self.u_c]
        return dict(x=self._x().clone(), z=self._z().clone(), qh=self.qh().clone(), qk=self.qk().clone(),
                    wh=wh.clone(), wk=(-self.qvel[:, self.iv["knee"]]).clone(), wc=wc.clone(),
                    vx=self.vx.clone(), vz=self.vz.clone(), l=self.length().clone(), r=self.r.clone(),
                    tau_h=th.clone(), tau_c=tc.clone(), tau_knee=(tc / self.r.clamp(min=0.05)).clone(),
                    xf=self.gxpos[:, self.g_foot, 0].clone(), zf=self.gxpos[:, self.g_foot, 2].clone(),
                    a=a.clone(), took_off=self.took_off.clone(), landed=self.landed.clone(),
                    apex=self.apex.clone(), fell=self.fell.clone(), z_best=self.z_best.clone(),
                    safe=self.safe.clone(), x_hip_land=self.x_hip_land.clone(),
                    qpos=self.qpos.clone(), knee_z=self._knee_z().clone())
