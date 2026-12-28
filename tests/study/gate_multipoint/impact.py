"""G5: one more grain hits a settled bed vertically, at 5 m/s or at 20 times the threshold speed.

    python impact.py SHAPE MODE fast|slow SEED BED.npz OUTDIR TAG

Both codes start from the same bed. The impactor starts just clear of the bed at the impact speed.
depth: how far its centre goes down from there, at most. The momentum balance uses the probe
module: sum over steps of dP - N g dt - (impulses of the wall contacts), relative to m v.
"""
import json
import sys

import grains as G
import numpy as np
from gate_probe import probe
from scipy.spatial.transform import Rotation

T_END = 6.0


def clear_height(shape, pos, quat, xy, q, step=0.01):
    """The lowest centre height at which a grain coming down at xy touches no grain of the bed."""
    near = np.linalg.norm(pos[:, :2] - xy, axis=1) < 2 * G.bounding(shape)
    P, Q = pos[near], Rotation.from_quat(quat[near])
    pts, qi = G.shell(shape, 0.125), Rotation.from_quat(q)
    W = np.array([r.apply(pts) for r in Q]) + P[:, None]
    z = P[:, 2].max() + 2 * G.bounding(shape) + step
    while True:
        c = np.array([xy[0], xy[1], z - step])
        mine = qi.apply(pts) + c
        d = min(G.sdf(shape, qi.inv().apply((W - c).reshape(-1, 3))).min(),
                min(G.sdf(shape, r.inv().apply(mine - p)).min() for r, p in zip(Q, P)))
        if shape == "sphere":
            d = np.linalg.norm(P - c, axis=1).min() - 1.0
        if d < 0:
            return z
        z -= step


def main():
    shape, mode, speed, seed, bed, out, tag = sys.argv[1:8]
    b, r = np.load(bed), np.random.default_rng(100 + int(seed))
    v = G.V5 if speed == "fast" else 20 * G.THR
    xy = 0.5 * b["box"][:2] + r.uniform(-1.5, 1.5, 2)
    q = Rotation.random(random_state=np.random.RandomState(100 + int(seed))).as_quat()
    z0 = clear_height(shape, b["pos"], b["quat"], xy, q)
    n = len(b["pos"]) + 1
    s = G.make_sim(shape, b["box"], np.r_[b["pos"], [[*xy, z0]]], np.r_[b["quat"], [q]],
                   np.r_[b["vel"], [[0, 0, -v]]], np.r_[b["omega"], [[0, 0, 0]]], mode=mode)
    p, _, vel, _ = G.state(s)
    P = vel.sum(0)
    defect, rows, t_stop = np.zeros(3), [], None
    tot = dict(slow=0, slow_lost=0, flagged=0, body_manifolds=0, body_points=0)
    for k in range(int(round(T_END / G.DT))):
        s.step(1)
        c = probe(s, float(np.float32(8.0) * np.float32(G.DT)))
        for key in tot:
            tot[key] += c[key]
        p, _, vel, _ = G.state(s)
        Pn = vel.sum(0)
        defect = defect + Pn - P - np.array([0, 0, -n * G.DT]) - np.array(c["wall_impulse"])
        P = Pn
        rows.append(((k + 1) * G.DT, p[-1, 2], vel[-1, 2], np.abs(defect).max()))
        if t_stop is None and abs(vel[-1, 2]) < 0.05 * v:
            t_stop, d_stop = rows[-1][0], rows[-1][3]
    rows = np.array(rows)
    r = dict(shape=shape, mode=mode, speed=speed, seed=int(seed), tag=tag, v=v,
             depth=float(z0 - rows[:, 1].min()), depth_end=float(z0 - rows[-1, 1]),
             rebound=float(rows[:, 2].max()), t_stop=t_stop,
             defect_stop=float(d_stop / v) if t_stop else None,
             defect_window=float(rows[:, 3].max() / v), n_grains=n,
             points_per_pair=tot["body_points"] / max(tot["body_manifolds"], 1),
             slow_lost=tot["slow_lost"] / max(tot["slow"], 1),
             flagged=tot["flagged"] / max(tot["body_manifolds"], 1))
    name = f"{out}/impact_{shape}_{mode}_{speed}_{seed}_{tag}"
    np.save(name + ".npy", rows)
    json.dump(r, open(name + ".json", "w"))
    print(json.dumps(r))


main()
