"""Closed-loop pre-flight check for an exported policy (numpy only, no Isaac).

    python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz
    python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz --start ground
    python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz --fmax 5.2 --gain 1.0 --acc-noise 1.0

Flies the policy through deploy/dd24_policy_core.Policy against a small rigid-body
model of the DD24 (motor thrust curve + lag, the PX4 rate loop of
environments/px4_ctbr.py), with sensors at the policy rate. Two accelerometer models:

  real : specific force in the body frame + vibration noise (what MAVROS gives)
  isaac: Isaac Lab's lazy IMU as trained before the Dec 2026 fix
         ((v_now - v_at_last_read)/dt_phys + g, i.e. 4x dynamics + 3 g x tilt)

Gate for flying: the "real" row survives (>= 19/20) with the real drone's numbers
(--fmax 5.2, --gain 1.0, --acc-noise 1.0), from the air and from the ground.
Sensor timing (rates, latency, drops) is ideal here: Isaac covers that.
"""
import argparse
import math
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("deploy_dir", help="folder holding dd24_policy_core.py")
ap.add_argument("policy", help="exported policy .npz")
ap.add_argument("--fmax", type=float, default=5.2, help="max thrust per motor, N (fitted to flight logs: 5.2)")
ap.add_argument("--gain", type=float, default=1.0, help="thrust_gain as on the node")
ap.add_argument("--acc-noise", type=float, default=1.0, help="accelerometer noise std x/y, m/s^2 (z = 0.6x)")
ap.add_argument("--k", type=float, default=0.4, help="thrust curve: thrust = (1-k)u + k u^2")
ap.add_argument("--start", choices=["air", "ground"], default="air")
ap.add_argument("--runs", type=int, default=20)
ap.add_argument("--seconds", type=float, default=15.0)
ap.add_argument("--modes", default="isaac,real")
args = ap.parse_args()

sys.path.insert(0, args.deploy_dir)
from dd24_policy_core import Policy  # noqa: E402

P = Policy(args.policy)
C, SPAN = P.meta.get("ctbr_thrust_center", 0.27), P.meta.get("ctbr_thrust_span", 0.20)
m, g = 0.828, 9.81
I = np.diag([3.593e-3, 3.9e-3, 6.106e-3])
L = 0.1133 / math.sqrt(2)
kc, tau, yawc, dt, dec = args.k, 0.03, 0.0125, 1 / 200, 4
Pg, Ig, Dg = np.array([.15, .15, .2]), np.array([.2, .2, .1]), np.array([.003, .003, 0])
AR = np.array([[-1, -1, 1, 1], [-1, 1, 1, -1], [-1, 1, -1, 1]], float)
MIX = np.array([.7071, .7071, 1.])
REST_Z = 0.054          # body centre resting on the collision box


def lpf(c):
    rc = 1 / (2 * math.pi * c)
    return dt / (dt + rc)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def R(q):
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def thrust_frac(u):
    return (1 - kc) * u + kc * u * u


def fly(mode, seed, tgt=0.8):
    rng = np.random.default_rng(seed)
    ground = args.start == "ground"
    if ground:
        p, v, w = np.array([0, 0, REST_Z]), np.zeros(3), np.zeros(3)
        u = np.full(4, 0.04)
    else:
        p = np.array([0, 0, tgt + rng.uniform(-.2, .2)])
        v, w = rng.uniform(-.3, .3, 3), rng.uniform(-.5, .5, 3)
        u = np.full(4, min(1.0, C * args.gain))
    q = np.array([1., 0, 0, 0])
    integ, gf, pgf, dgf = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    cmd, hist, v_last, step = np.zeros(4), [], v.copy(), 0
    noise = np.array([args.acc_noise, args.acc_noise, 0.6 * args.acc_noise])
    thr, rsp, left_ground = C, np.zeros(3), not ground
    for k in range(int(args.seconds / dt)):
        Rm = R(q)
        on_ground = p[2] <= REST_Z + 1e-6
        if k % dec == 0:
            gr = Rm.T @ np.array([0, 0, -1.])
            fz = thrust_frac(u).sum() * args.fmax / m
            if on_ground or step < 3:
                acc = -gr * g                                   # at rest / settle: gravity only
            elif mode == "real":
                acc = np.array([0, 0, fz])                      # thrust along body z only
            else:
                acc = Rm.T @ ((v - v_last) / dt + np.array([0, 0, g]))
            v_last = v.copy()
            acc = np.clip(acc + rng.normal(0, 1, 3) * noise, -30, 30)
            h = max(p[2] - 0.008, 0.04) / max(-gr[2], 0.1)
            vb = Rm.T @ v
            flow_ok = 1.0 if h > 0.08 else 0.0
            fr = np.concatenate([acc, w, gr, [min(h, 4) / 4, 1, 1, 1, 1], cmd,
                                 [vb[0] * flow_ok, vb[1] * flow_ok, flow_ok], [tgt]])
            hist = [fr] * P.meta["obs_history"] if not hist else hist[1:] + [fr]
            cmd = 2 * P(np.concatenate(hist)) - 1
            step += 1
            thr = min(1.0, (C + SPAN * cmd[0]) * args.gain)
            rsp = cmd[1:] * np.array(P.meta.get("ctbr_max_rates", [2.5, 2.5, 1.5]))
        # PX4 rate loop (integrators held at zero while landed)
        gf = gf + lpf(40) * (w - gf)
        dg = (gf - pgf) / dt
        pgf = gf.copy()
        dgf = dgf + lpf(20) * (dg - dgf)
        e = rsp - gf
        integ = np.zeros(3) if on_ground else \
            np.clip(integ + np.clip(1 - (e / math.radians(400)) ** 2, 0, 1) * Ig * e * dt, -.3, .3)
        tq = Pg * e + integ - Dg * dgf
        uc = thr + (tq * MIX) @ AR
        uc -= max(uc.max() - 1, 0)
        uc += max(0.04 - uc.min(), 0)
        uc = np.clip(uc, .04, 1)
        u = u + (uc - u) * (dt / (tau + dt))
        f = thrust_frac(u) * args.fmax
        tau_b = np.array([L * ((f[2] + f[3]) - (f[0] + f[1])), L * ((f[1] + f[2]) - (f[0] + f[3])),
                          yawc * ((f[1] + f[3]) - (f[0] + f[2]))])
        a = Rm @ np.array([0, 0, f.sum() / m]) - np.array([0, 0, g])
        if on_ground and a[2] <= 0:                    # resting on the floor: no motion
            v, w = np.zeros(3), np.zeros(3)
            continue
        v = v + a * dt
        p = p + v * dt
        w = w + np.linalg.solve(I, tau_b - np.cross(w, I @ w)) * dt
        q = qmul(q, np.concatenate([[1], 0.5 * w * dt]))
        q /= np.linalg.norm(q)
        if p[2] < REST_Z:
            p[2], v = REST_Z, np.zeros(3)
            if left_ground:
                return k * dt, "floor", p
        if p[2] > 0.3:
            left_ground = True
        tilt = math.degrees(math.acos(np.clip(R(q)[2, 2], -1, 1)))
        if tilt > 70:
            return k * dt, "flip", p
        if abs(p[0]) > 1.5 or abs(p[1]) > 1.5 or p[2] > 2.5:
            return k * dt, "net", p
    return args.seconds, ("ok" if left_ground else "never took off"), p


print(f"policy iter {P.meta.get('train_iter')}: thrust centre {C:.2f} +-{SPAN:.2f} x gain {args.gain} | "
      f"motors {args.fmax} N, k {kc} | accel noise {args.acc_noise} m/s^2 | start: {args.start}")
for mode in args.modes.split(","):
    res = [fly(mode, s) for s in range(args.runs)]
    surv = sum(r[1] == "ok" for r in res)
    why = {}
    for r in res:
        why[r[1]] = why.get(r[1], 0) + 1
    zs = [r[2][2] for r in res if r[1] == "ok"]
    print(f"{mode:6s} accel: survived {args.seconds:.0f} s in {surv}/{args.runs} | outcomes {why} | "
          f"final height {np.mean(zs):.2f} m" if zs else
          f"{mode:6s} accel: survived {args.seconds:.0f} s in {surv}/{args.runs} | outcomes {why}")
