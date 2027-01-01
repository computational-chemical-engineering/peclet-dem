"""A periodic bed on a slope below its angle of repose comes to rest.

Every loaded pair across a periodic side must start a substep from its stored impulse. Until this
was repaired, about half of them started from zero in each substep: the bed crept without end, by
up to 0.18 diameters per time unit at 20 degrees.
"""

import numpy as np
import pytest
from peclet import dem

NX, NY, PITCH, G, DT = 8, 6, 1.12, 10.0, 0.01


def _bed_on_fixed_grains(layers, seed):
    """`layers` of spheres (diameter 1) above a rough layer of fixed ones, periodic in x and y."""
    rng = np.random.default_rng(seed)
    k, j, i = np.meshgrid(
        np.arange(layers + 1), np.arange(NY), np.arange(NX), indexing="ij"
    )
    pos = np.stack([PITCH * (i + 0.5), PITCH * (j + 0.5), 0.5 + 1.1 * k], -1).reshape(
        -1, 3
    )
    fixed = np.arange(len(pos)) < NX * NY
    pos[:, :2] += rng.uniform(-0.05, 0.05, (len(pos), 2))
    pos[fixed, 2] += rng.uniform(0.0, 0.25, fixed.sum())
    pos[~fixed, 2] += 0.3
    n = len(pos)
    s = dem.Simulation(n)
    s.initialize_shape("sphere", radius=0.5)
    s.set_domain((0.0, 0.0, -1.0), (NX * PITCH, NY * PITCH, 1.1 * (layers + 1) + 4.0))
    s.set_periodic(True, True, False)
    s.set_material_params(0.3, 0.0, 0.5)
    s.set_solver_iterations(12, 8)
    s.set_sleeping(False)
    s.set_dt(DT)
    s.set_positions(pos.astype(np.float32))
    s.set_velocities(np.zeros((n, 3), np.float32))
    s.set_scales_uniform(1.0)
    inv_mass = np.where(fixed, 0.0, 1.0).astype(np.float32)
    s.set_inv_mass(inv_mass)
    s.set_inv_inertia(np.repeat(10.0 * inv_mass[:, None], 3, 1))
    return s, ~fixed


# A second direction: down the diagonal, so that the pairs across both sides carry the slope.
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize(
    "layers, direction", [(5, (1.0, 0.0)), (6, (0.6, 0.8))], ids=["x", "xy"]
)
def test_a_periodic_bed_on_a_slope_of_15_degrees_comes_to_rest(layers, direction, seed):
    s, free = _bed_on_fixed_grains(layers, seed)
    s.set_gravity((0.0, 0.0, -G))
    s.step(round(8.0 / DT))
    slope = np.deg2rad(15.0)
    down = G * np.sin(slope) * np.asarray(direction)
    s.set_gravity((float(down[0]), float(down[1]), float(-G * np.cos(slope))))
    s.step(round(20.0 / DT))
    speed = np.linalg.norm(np.asarray(s.get_velocities())[free], axis=1).mean()
    assert speed < 1e-3
