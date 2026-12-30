"""Small grains at a grid wall far from the origin.

A coordinate is stored in single precision: at 1000 grain sizes from the origin it is rounded to 6e-5 of a grain, at
10 000 to 1e-3. The normal of a grid wall came from a difference of the wall's field, and a difference step that is
small against the grain vanishes in that rounding. With a step of 1e-4 of a grain, `step` turned the normal of a
slanted wall by 48 degrees and more, and grains fell through a flat floor. `step` now takes the slope of the
interpolated samples in the cell, `step_hertz` a difference over one cell.
"""
import numpy as np
import pytest

from peclet import dem

SIZES = [1.0e-5, 1.0e-3, 1.0]        # diameter of a grain, m
FAR = [0.0, 1000.7, 10000.7]         # distance from the origin along each axis, in diameters
CELL = 0.47                          # spacing of the wall's grid, in diameters
SLANT = np.array([1.0, 2.0, 2.0]) / 3.0
COLUMN = 10.0                        # radius of the round wall, in diameters
# Largest error of the normal, degrees. `step` takes the slope inside the cell, which jumps from cell to cell on a
# curved wall: 1.14 for this wall near the origin in dem 1.1 (27b7e48), whose rule it keeps, plus 0.1.
LIMIT = {("round", "step"): 1.24}


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _radial(x):
    e = x * [1.0, 1.0, 0.0]
    return e / np.linalg.norm(e, axis=1)[:, None]


# distance to the wall, and its exact normal, of points in units of a diameter
WALLS = {
    "floor": (lambda p: p[..., 2], lambda x: np.tile([0.0, 0.0, 1.0], (len(x), 1))),
    "slanted": (lambda p: p @ SLANT, lambda x: np.tile(SLANT, (len(x), 1))),
    "round": (lambda p: COLUMN - np.hypot(p[..., 0], p[..., 1]), lambda x: -_radial(x)),
}


def _simulation(d, far, x, wall, half, restitution, friction):
    """Spheres of diameter `d` at x (in diameters) next to the grid wall `wall`, all moved by `far`."""
    s = dem.Simulation(len(x))
    s.initialize_shape("sphere", radius=0.5 * d)
    lo, hi = (far - half) * d, (far + half) * d
    s.set_domain((lo,) * 3, (hi,) * 3)
    s.set_periodic(False, False, False)
    s.set_material_params(restitution, 0.0, friction)
    s.set_hertz_material(0, 2.5e7, 0.25)
    s.set_solver_iterations(12, 12)
    s.set_sleeping(False)
    axis = np.arange(-half, half + CELL, CELL)
    p = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    s.add_sdf_wall(np.asfortranarray(wall(p) * d, dtype=np.float32), (lo,) * 3, (CELL * d,) * 3,
                   restitution, friction)
    s.set_positions(_f32((far + x) * d))
    s.set_inv_mass(np.full(len(x), 1.0 / (2500.0 * np.pi / 6.0 * d**3), np.float32))
    return s


def _starts(kind, normal):
    """32 places 0.01 d away from the wall, with room between the grains."""
    rng = np.random.default_rng(0)
    if kind == "round":
        t = 2.0 * np.pi * (np.arange(32) + 0.5) / 32
        side = np.column_stack([np.cos(t), np.sin(t), 0.0 * t])
        return side * (COLUMN - 0.51) + np.outer(rng.uniform(-8, 8, 32), [0, 0, 1])
    ab = np.array([(a, b) for a in range(8) for b in range(4)]) * 1.4 - [4.9, 2.1]
    ab += rng.uniform(-0.15, 0.15, ab.shape)
    n = normal(ab)[0]
    t1 = np.cross([1.0, 0.0, 0.0], n)
    t1 /= np.linalg.norm(t1)
    return ab[:, :1] * t1 + ab[:, 1:] * np.cross(n, t1) + 0.51 * n


def _hit(s, method, d):
    if method == "step":
        s.set_dt(0.01 * d)
        s.step(6)
    else:
        s.set_dt(1.0e-3 * d)
        s.step_hertz(400)


@pytest.mark.parametrize("method", ["step", "step_hertz"])
@pytest.mark.parametrize("kind", WALLS)
def test_the_normal_of_a_grid_wall(kind, method):
    """A grain thrown at the wall along the normal (1 m/s, no friction, restitution 1) comes back; the change of its
    velocity is along the normal the solver used. Within 0.1 degree of the exact one, but for `LIMIT`."""
    wall, normal = WALLS[kind]
    x = _starts(kind, normal)
    n = normal(x)
    # In step_hertz a grain moves 1e-3 d per step here, one rounding of a coordinate at 10 000 d: its path is bent,
    # not the normal (docs/solver_details.md, "Small grains in a large box"). A flat wall does not see that.
    far = FAR[:2] if (kind, method) == ("round", "step_hertz") else FAR
    worst = {}
    for d in SIZES:
        for h in far:
            s = _simulation(d, h, x, wall, 12.0, 1.0, 0.0)
            s.set_velocities(_f32(-n))
            _hit(s, method, d)
            dv = np.asarray(s.get_velocities(), dtype=np.float64) + n
            along = np.sum(dv * n, axis=1)
            assert along.min() > 1.9, f"d {d}, at {h} d: a grain did not come back"
            off = np.linalg.norm(np.cross(dv, n), axis=1)
            worst[d, h] = np.degrees(np.arctan2(off, along)).max()
    print(kind, method, {k: f"{v:.4f}" for k, v in worst.items()})
    assert max(worst.values()) < LIMIT.get((kind, method), 0.1), worst


@pytest.mark.parametrize("d", SIZES)
@pytest.mark.parametrize("far", FAR)
def test_a_bed_stays_on_its_floor(far, d):
    """48 grains settle under gravity in a box of grid walls: none leaves it, none sinks into the floor."""
    half = 2.4
    rng = np.random.default_rng(1)
    x = np.array([(a, b, c) for c in (0.6, 1.75, 2.9) for b in (-1.8, -0.6, 0.6, 1.8)
                  for a in (-1.8, -0.6, 0.6, 1.8)]) + rng.uniform(-0.05, 0.05, (48, 3))

    def box(p):
        return np.minimum.reduce([p[..., 2], half - np.abs(p[..., 0]), half - np.abs(p[..., 1])])

    s = _simulation(d, far, x, box, 5.0, 0.3, 0.5)
    s.set_gravity((0.0, 0.0, -9.81))
    s.set_dt(5.0e-3 * (d / 9.81)**0.5)
    s.step(1600)
    y = np.asarray(s.get_positions(), dtype=np.float64) / d - far
    assert np.isfinite(y).all()
    # half a diameter from every wall, up to three roundings of the coordinate
    slack = 1.0e-2 if far > 5000 else 2.0e-3
    assert y[:, 2].min() > 0.5 - slack
    assert np.abs(y[:, :2]).max() < half - 0.5 + slack
    assert np.sort(y[:, 2])[-5:].mean() < 3.1
