"""`step_hertz` in many short calls does what it does in one long call.

The candidate pairs and wall candidates are searched again when a particle has moved half the skin.
That finding used to be lost at the end of a call, so with calls of 16 steps or fewer the list of the
first step was kept for good and grains passed through each other and through the floor.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from peclet import dem

R = 0.5
CALLS = (1, 10, 16, 17, 100)
RUN_STEPS = 13600  # a multiple of every call


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


W = 7.3  # width of the box


def _add_box(s):
    """A floor at z = 0 and four walls."""
    dem.build_wall_sdf(
        lambda p: np.minimum.reduce([p[:, 2], p[:, 0], W - p[:, 0], p[:, 1], W - p[:, 1]]),
        ((0.0, 0.0, -1.0), (W, W, 15.0)), resolution=(32, 32, 64)).add_to(
            s, restitution=0.2, friction=0.3)


def _scene(pos, dt=1.0e-4, box=True, shape="sphere"):
    """Grains of radius 0.5 at rest, with friction, in a box."""
    s = dem.Simulation(len(pos))
    s.initialize_shape(shape, radius=R)
    s.set_domain((0.0, 0.0, -1.0), (W, W, 15.0))
    s.set_periodic(False, False, False)
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_hertz_material(0, 5.0e6, 0.3)
    s.set_dt(dt)
    if box:
        _add_box(s)
    s.set_positions(_f32(pos))
    return s


def _state(s):
    return np.hstack([s.get_positions(), s.get_velocities(), s.get_angular_velocities()])


def _advance(s, call, steps):
    """`steps` steps in calls of `call`, each after a call of no steps, which must change nothing."""
    for _ in range(steps // call):
        s.step_hertz(0)
        s.step_hertz(call)


def _settle(call, steps=RUN_STEPS):
    """360 grains in 10 loose layers fall and settle."""
    ax = 0.55 + 1.05 * np.arange(6)
    pos = np.array([(x, y, 0.55 + 1.05 * k) for k in range(10) for y in ax for x in ax])
    pos += np.random.default_rng(1).uniform(-0.02, 0.02, pos.shape)
    s = _scene(pos)
    s.set_gravity((0.0, 0.0, -10.0))
    _advance(s, call, steps)
    return s


def _slide(call, steps=RUN_STEPS):
    """A layer of spheres dragged over another one: each contact slides, sticks and opens, and the
    list is renewed while the tangential springs are loaded."""
    ax = 0.6 + 0.998 * np.arange(4)
    pos = np.array([(x, y, z) for z in (R - 1e-3, R + 0.997) for x in ax for y in ax])
    vel = np.zeros_like(pos)
    vel[16:, 0] = 3.0
    s = _scene(pos)
    s.set_gravity((0.0, 0.0, -10.0))
    s.set_velocities(_f32(vel))
    _advance(s, call, steps)
    return s


def _cubes(call, steps=RUN_STEPS):
    """Spinning cubes that fall in a heap. Their contacts also keep a stiffness from step to step."""
    pos = np.array([(2.0 + 0.4 * (k % 2), 2.0, 0.8 + 1.5 * k) for k in range(6)])
    s = _scene(pos, shape="box")
    s.set_gravity((0.0, 0.0, -10.0))
    s.set_velocities(_f32(np.tile((1.0, 0.5, -8.0), (6, 1))))
    s.set_angular_velocities(_f32(np.random.default_rng(2).uniform(-3.0, 3.0, (6, 3))))
    _advance(s, call, steps)
    return s


RUNS = {"settle": _settle, "slide": _slide, "cubes": _cubes}


@pytest.mark.parametrize("call", CALLS)
def test_a_bed_settles(call):
    p = np.asarray(_settle(call).get_positions())
    gap = np.linalg.norm(p[:, None] - p[None], axis=2)[np.triu_indices(len(p), 1)]
    assert gap.min() > 0.98 * 2.0 * R, f"deepest overlap {1.0 - gap.min():.3f} of a diameter"
    assert p[:, 2].min() > 0.98 * R, f"lowest centre {p[:, 2].min():.3f}, a radius is {R}"


@pytest.mark.parametrize("name", RUNS)
def test_short_calls_are_one_long_call(name):
    """Bit for bit, so on one thread (a new process) and on a host build: only there is a run the
    same twice."""
    if not isinstance(_scene([[3.0, 3.0, 1.0]]).get_positions_view(), np.ndarray):
        pytest.skip("a device run is not bit-reproducible")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.abspath(__file__), name], env=env, check=True)


def _height_at_rest(s, steps=2500, **kwargs):
    s.set_gravity((0.0, 0.0, -10.0))
    for _ in range(steps):
        s.step_hertz(1, **kwargs)
    return np.asarray(s.get_positions())[0, 2]


def test_a_wall_added_between_two_calls():
    s = _scene([[3.0, 3.0, 0.52]], box=False)
    s.step_hertz(1)
    _add_box(s)
    assert _height_at_rest(s) == pytest.approx(R, abs=0.01)


def test_a_larger_skin_needs_a_new_list():
    """The list of the first call holds what comes within 0.05; a skin of 1 allows 0.5."""
    s = _scene([[3.0, 3.0, 0.7]])
    s.step_hertz(1, skin_frac=0.1)
    assert _height_at_rest(s, skin_frac=2.0) == pytest.approx(R, abs=0.01)


if __name__ == "__main__":
    run = RUNS[sys.argv[1]]
    long_call = _state(run(RUN_STEPS))
    assert np.array_equal(long_call, _state(run(RUN_STEPS))), "the run must repeat itself"
    for steps in CALLS:
        off = np.abs(_state(run(steps)) - long_call).max()
        assert off == 0.0, f"calls of {steps} steps: largest difference {off:.1e}"
