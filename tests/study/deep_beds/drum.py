"""A drum turning about y, one third full: angle of the center of mass from the vertical and mean
speed of the grains relative to the drum.

ribs > 0: a wavy drum wall. A sampled wall stands still and only its surface velocity turns, which
is a drum for a smooth wall alone. turns=gravity: the drum rests and gravity turns the other way, by
one small step every 0.01, the same for both engines. It is the frame of the drum without the
centrifugal and Coriolis forces (about 4 % of gravity here; step_hertz knows no external force)."""

import numpy as np
from scene import G, Scene, arguments, lattice, report

args = arguments(
    radius=10.0,
    length=5.2,
    ribs=0,
    depth=0.5,
    turns="wall",
    turn=0.2,
    time=30.0,
    dt=0.01,
    e=0.5,
    mu=0.5,
    seed=1,
    hertz=0.0,
)
R, L = args.radius, args.length


def void(p):
    x, y, z = p.T
    rib = (
        args.depth / 2 * (1 + np.cos(args.ribs * np.arctan2(z, x)))
        if args.ribs
        else 0.0
    )
    return np.minimum.reduce([R - rib - np.hypot(x, z), y, L - y])


pos = lattice(19, 5, 12, args.seed) - (0.55 + 9 * 1.05, 0.0, 0.55 + 9 * 1.05)
pos = pos[np.hypot(pos[:, 0], pos[:, 2]) < R - 0.6]
box = ((-R - 1, -1.0, -R - 1), (R + 1, L + 1, R + 1))
scene = Scene(pos, void, box, (128, 48, 128), args.dt, args.e, args.mu, args.hertz)
sim, turning = scene.sim, args.turns == "gravity"
if not turning:
    sim.set_wall_velocity(scene.wall, ang_vel=(0.0, args.turn, 0.0))

INTERVAL = 0.01 if turning else 0.05
samples, deepest = [], 0.0
steps = round(args.time / INTERVAL)
for k in range(1, steps + 1):
    if turning:
        angle = args.turn * INTERVAL * (k - 0.5)
        sim.set_gravity((G * np.sin(angle), 0.0, -G * np.cos(angle)))
    scene.advance(INTERVAL)
    if k <= steps // 2 or k % round(0.2 / INTERVAL):
        continue
    pos, vel = scene.positions(), scene.velocities()
    x, _, z = pos.mean(0)
    now = args.turn * INTERVAL * k
    if turning:
        x, z = x * np.cos(now) + z * np.sin(now), z * np.cos(now) - x * np.sin(now)
    else:
        vel -= np.cross((0.0, args.turn, 0.0), pos)
    speed = np.linalg.norm(vel, axis=1).mean()
    samples.append((np.degrees(np.arctan2(abs(x), -z)), speed))
    deepest = max(deepest, scene.deepest())
angle, speed = np.mean(samples, axis=0)
report("DRUM", args, grains=len(pos), angle=angle, speed=speed, deepest=deepest)
