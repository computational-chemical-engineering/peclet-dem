"""G2: three sphere beds under gravity, one thread; prints one SHA-256 of the state per scene.

    OMP_NUM_THREADS=1 python spheres.py onesided|multilevel [--periodic] [--probe]

pour: 400 grains onto a floor between walls. column: 8 x 8 x 40 grains, started with 3 % overlap of
the layers so that it crushes. impact: a grain at 5 m/s into the poured bed. --probe also counts the
one-point contacts whose |Nsum| is not exactly 1.0f and those whose gate decision it changes, and
the same for wall manifolds of several points: all walls of a body form one velocity manifold, so a
sphere in an edge or a corner of the box has two or three. --periodic replaces the side walls by
periodic boundaries; then every manifold of a sphere has one point.
"""
import hashlib
import sys

import grains as G
import numpy as np

mode, use_probe, periodic = sys.argv[1], "--probe" in sys.argv, "--periodic" in sys.argv
opts = dict(mode=mode, sleeping=True, periodic=periodic)
thr = float(np.float32(8.0) * np.float32(G.DT))


def run(name, s, steps):
    c = dict(one_point=0, one_point_inexact=0, one_point_flips=0, flagged=0, wall_multi=0,
             wall_multi_flips=0, body=0, points=0)
    if use_probe:
        from gate_probe import probe
    h = hashlib.sha256()
    for k in range(steps):
        s.step(1)
        if use_probe:
            r = probe(s, thr)
            for key in ("one_point", "one_point_inexact", "one_point_flips", "flagged", "wall_multi",
                        "wall_multi_flips"):
                c[key] += r[key]
            c["body"] += r["body_manifolds"]
            c["points"] += r["body_points"]
        if (k + 1) % 500 == 0 or k + 1 == steps:  # the path, not only the end state
            for a in (s.get_positions(), s.get_velocities(), s.get_quaternions(),
                      s.get_angular_velocities()):
                h.update(np.ascontiguousarray(a).tobytes())
    print(mode, name + ("_periodic" if periodic else ""), h.hexdigest(), " ".join(f"{k}={v}" for k, v in c.items()) if use_probe else "",
          flush=True)
    return s


pos, quat = G.loose_lattice("sphere", 400, 7.0, 1)
box = (7.0, 7.0, float(pos[:, 2].max()) + 40.0)
s = run("pour", G.make_sim("sphere", box, pos, quat, **opts), 12000)
p, q, v, o = G.state(s)
r = np.random.default_rng(7)
top = np.array([[3.4, 3.6, p[:, 2].max() + 1.5]])
s = G.make_sim("sphere", box, np.r_[p, top], np.r_[q, [[0, 0, 0, 1]]],
               np.r_[v, [[0, 0, -G.V5]]], np.r_[o, np.zeros((1, 3))], **opts)
run("impact", s, 3000)
g = np.array([(i, j, k) for k in range(40) for j in range(8) for i in range(8)], float)
pos = (g + 0.5) * np.array([1.0, 1.0, 0.97]) + r.uniform(-0.01, 0.01, g.shape)
quat = np.tile([0.0, 0, 0, 1], (len(g), 1))
run("column", G.make_sim("sphere", (8.0, 8.0, 60.0), pos, quat, **opts), 3000)
