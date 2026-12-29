"""A lattice of n x n x layers grains falls into a bed in a box: height, packing, overlap, rest.

z95: the height below which 95 % of the centers lie; phi: packing fraction in the middle of the bed;
deepest: largest overlap at the end, worst: at 40 moments of the run; speed: mean at the end."""

import numpy as np
from scene import Scene, arguments, lattice, report
from scipy.spatial import cKDTree

args = arguments(
    layers=60,
    n=12,
    time=10.0,
    dt=0.01,
    e=0.5,
    mu=0.3,
    seed=1,
    hertz=0.0,
    model="newton",
)
width, top = 1.05 * args.n + 1.0, 1.05 * args.layers + 3.0


def void(p):
    x, y, z = p.T
    return np.minimum.reduce([z, x, width - x, y, width - y])


scene = Scene(
    lattice(args.n, args.n, args.layers, args.seed),
    void,
    ((0.0, 0.0, -1.0), (width, width, top)),
    (48, 48, int(1.2 * top)),
    args.dt,
    args.e,
    args.mu,
    args.hertz,
    args.model,
    wall_e=0.2,
)
worst = 0.0
for _ in range(40):
    scene.advance(args.time / 40)
    worst = max(worst, scene.deepest())
pos = scene.positions()
z95 = np.quantile(pos[:, 2], 0.95)
probe = np.random.default_rng(1).uniform(
    (2, 2, 0.35 * z95), (width - 2, width - 2, 0.65 * z95), (200000, 3)
)
report(
    "COLUMN",
    args,
    z95=z95,
    phi=np.isfinite(cKDTree(pos).query(probe, distance_upper_bound=0.5)[0]).mean(),
    deepest=scene.deepest(),
    worst=worst,
    speed=np.linalg.norm(scene.velocities(), axis=1).mean(),
)
