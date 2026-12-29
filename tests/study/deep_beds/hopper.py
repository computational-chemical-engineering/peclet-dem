"""Discharge through a square opening in the floor: grains per time between 20 and 60 % out."""

import numpy as np
from scene import Scene, arguments, lattice, report

args = arguments(
    layers=20, n=10, hole=6.0, time=16.0, dt=0.01, e=0.5, mu=0.3, seed=1, hertz=0.0
)
width = 1.05 * args.n + 1.0
BOTTOM = -31.0


def void(p):
    """A box with a floor of thickness 1, the opening in it, and room for the grains below."""
    x, y, z = p.T
    beside = np.maximum(np.abs(x - width / 2), np.abs(y - width / 2)) - args.hole / 2
    above = np.abs(z + 0.5) - 0.5
    corner = np.hypot(np.minimum(beside, 0), np.maximum(above, 0))
    floor = np.where(beside > 0, np.maximum(above, -beside), corner)
    return np.minimum.reduce([floor, x, width - x, y, width - y, z - BOTTOM])


scene = Scene(
    lattice(args.n, args.n, args.layers, args.seed),
    void,
    ((0.0, 0.0, BOTTOM - 1), (width, width, 1.05 * args.layers + 4)),
    (56, 56, 280),
    args.dt,
    args.e,
    args.mu,
    args.hertz,
)
INTERVAL = 0.1
out, deepest = [], 0.0
for k in range(round(args.time / INTERVAL)):
    scene.advance(INTERVAL)
    out.append((scene.positions()[:, 2] < -1.5).mean())
    if k % 10 == 9:
        deepest = max(deepest, scene.deepest())
count = args.n**2 * args.layers
first, last = np.searchsorted(out, [0.2, 0.6])
time = INTERVAL * np.arange(first, last)
rate = np.polyfit(time, count * np.array(out[first:last]), 1)[0]
report("HOPPER", args, rate=rate, deepest=deepest)
