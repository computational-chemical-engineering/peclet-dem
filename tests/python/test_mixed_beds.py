"""Beds of unequal grains come to rest with sleeping on, whatever mass the solve gives a sleeper.

The one-sided stabilization pass held an awake grain and pushed the sleeping one above it. A sleeper
counts as 1 / immovable_frac times heavier in the solve, so the impulse was as many times too large.
The sleeper did not move, but the impulse stayed with the pair, and the warm start of the next step
gave it to the awake grain too: the lighter that one, the faster it left. Two sizes at a mass ratio of
37 reached 260 m/s where free fall gives 9; equal grains with immovable_frac 1e-6 blew up as well.
"""
import numpy as np
import pytest
from peclet import dem

G = 10.0
PITCH = 1.08


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _lattice(n, layers, small, rng):
    """Cells of one sphere of radius 0.5 or, in half of them if `small` > 0, of a block of spheres of
    radius `small`. Returns positions and radii."""
    k, j, i = np.meshgrid(np.arange(layers), np.arange(n), np.arange(n), indexing="ij")
    cells = PITCH * (np.stack([i, j, k], -1).reshape(-1, 3) + 0.5)
    if small == 0.0:
        return cells, np.full(len(cells), 0.5)
    m = int(1.0 / (2.04 * small))
    q = (np.arange(m) - (m - 1) / 2) * 2.03 * small
    block = np.stack(np.meshgrid(q, q, q), -1).reshape(-1, 3)
    split = rng.random(len(cells)) < 0.5
    pos = np.vstack([cells[~split], (cells[split][:, None] + block).reshape(-1, 3)])
    radius = np.r_[np.full((~split).sum(), 0.5), np.full(split.sum() * m**3, small)]
    return pos, radius


def _bed(n, layers, dt, frac=0.01, small=0.0, heavy=1.0, room=0.1, shift=0.002, seed=3):
    """A bed that collapses in a box of five planes. `heavy`: every fifth sphere is so much heavier;
    `room`: the width the box has beyond the lattice; `shift`: the random shift of a sphere."""
    rng = np.random.default_rng(seed)
    pos, radius = _lattice(n, layers, small, rng)
    pos += rng.uniform(-shift, shift, pos.shape)
    count, width = len(pos), PITCH * n + room
    inv_mass = (0.5 / radius) ** 3
    inv_mass[rng.random(count) < 0.2] /= heavy
    s = dem.Simulation(count)
    s.initialize_shape("sphere", radius=1.0)
    s.set_domain((0.0, 0.0, -1.0), (width, width, 60.0))
    s.set_periodic(False, False, False)
    for point, normal in (((0, 0, 0), (0, 0, 1)), ((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)),
                          ((width, 0, 0), (-1, 0, 0)), ((0, width, 0), (0, -1, 0))):
        s.add_plane(tuple(map(float, point)), tuple(map(float, normal)))
    s.set_gravity((0.0, 0.0, -G))
    s.set_material_params(0.3, 0.0, 0.3)
    s.set_solver_iterations(12, 8)
    s.set_sleeping(True, immovable_frac=frac)
    s.set_dt(dt)
    s.set_positions(_f32(pos))
    s.set_velocities(np.zeros((count, 3), np.float32))
    s.set_scales(_f32(radius))
    s.set_inv_mass(_f32(inv_mass))
    s.set_inv_inertia(_f32(np.repeat((inv_mass / (0.4 * radius**2))[:, None], 3, axis=1)))
    return s, pos[:, 2].max(), width


@pytest.mark.parametrize("steps, scene", [
    (1200, dict(n=3, layers=4, dt=0.005, small=0.15, seed=2)),
    (800, dict(n=6, layers=6, dt=0.01, heavy=30.0, seed=1)),
    (600, dict(n=6, layers=10, dt=0.01, frac=1.0e-6, room=1.0, shift=0.02, seed=1)),
], ids=["two sizes", "heavy grains", "almost immovable"])
def test_bed_comes_to_rest(steps, scene):
    s, top, width = _bed(**scene)
    fall, fastest = (2.0 * G * top) ** 0.5, 0.0
    for _ in range(steps // 10):
        s.step(10)
        speed = np.linalg.norm(np.asarray(s.get_velocities()), axis=1)
        pos = np.asarray(s.get_positions())
        fastest = max(fastest, speed.max())
        assert np.all((pos > 0.0) & (pos < (width, width, top + 1.0))), "a grain left the bed"
    print(f"{len(pos)} grains: fastest {fastest / fall:.2f} of free fall, {s.num_asleep} asleep, "
          f"mean speed {speed.mean():.4f}, overlap {s.compute_overlaps():.4f}")
    assert fastest < 1.5 * fall
    assert speed.mean() < 0.02
    assert s.num_asleep > 0.5 * len(pos)
    assert s.compute_overlaps() < 0.05
