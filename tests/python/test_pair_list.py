"""The candidate pair list kept between steps (`set_verlet_skin`; `step_hertz` always keeps one) must
hold every pair the next step needs, whatever is called in between.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from peclet import dem

R = 0.5
SKIN = pytest.mark.parametrize("skin", [0.0, 0.2], ids=["rebuild", "verlet_skin"])


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _spheres(pos, skin, dt=1.0e-3):
    s = dem.Simulation(len(pos) + 8)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-20.0, -20.0, -20.0), (20.0, 20.0, 40.0))
    s.set_periodic(False, False, False)
    s.set_solver_iterations(8, 8)
    s.set_verlet_skin(skin)
    s.set_dt(dt)
    s.set_positions(_f32(pos))
    s.set_velocities(np.zeros((len(pos), 3), np.float32))
    return s


@SKIN
def test_a_small_grain_grown_to_its_neighbours_size(skin):
    """The large grain sets the skin, so the growth of the small one does not show in it."""
    s = _spheres([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [5.0, 0.0, 0.0]], skin)
    s.set_scales(_f32([1.0, 0.2, 1.0]))
    s.step(3)
    s.set_scales(_f32([1.0, 1.0, 1.0]))
    s.step(50)
    p = np.asarray(s.get_positions())
    assert p[1, 0] - p[0, 0] == pytest.approx(2.0 * R, abs=1e-4)


def test_a_small_grain_grown_between_two_calls_of_step_hertz():
    """The list of step_hertz is searched with the radii of that moment too."""
    pushed = []
    for steps_before in (0, 1):  # without a list, with one
        s = _spheres([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]], 0.0, dt=2.0e-5)
        s.set_hertz_material(0, 1.0e6, 0.25)
        s.set_scales(_f32([1.0, 0.2]))
        if steps_before:
            s.step_hertz(steps_before)
        s.set_scales(_f32([1.0, 1.0]))
        s.step_hertz(100)
        pushed.append(np.asarray(s.get_velocities())[1, 0])
    assert pushed[0] > 0.01, "overlapping spheres repel"
    assert pushed[1] == pytest.approx(pushed[0], rel=1e-5)


# Pairs in turn 0.12 apart, which only a list with a skin holds, and touching, which any search finds.
PAIRS = [[-14.0 + 2.5 * k + side * gap, y, 0.0] for k in range(12)
         for gap, y in ((1.12, 0.0), (1.0, 6.0)) for side in (0, 1)]


def _closing(speed):
    """The pairs that are apart close at `speed` each."""
    vel = np.zeros((len(PAIRS), 3))
    vel[0::4, 0], vel[1::4, 0] = speed, -speed
    return _f32(vel)


def _periodic_step(s):
    s.set_periodic(True, True, True)
    s.step(1)
    s.set_periodic(False, False, False)


@SKIN
@pytest.mark.parametrize("between", [lambda s: s.compute_overlaps(), _periodic_step],
                         ids=["overlap_probe", "periodic_step"])
def test_a_search_in_between_does_not_replace_the_kept_list(between, skin):
    """The pairs close at 0.5 each for 200 steps of 1 ms: 0.1, less than the half skin (0.15) that
    makes the step search again."""
    skin *= 3.0
    s = _spheres(PAIRS, skin)
    s.step(1)
    between(s)
    s.set_velocities(_closing(0.5))
    s.step(200)
    x = np.asarray(s.get_positions())[:, 0].reshape(24, 2)
    assert (x[:, 1] - x[:, 0]).min() == pytest.approx(2.0 * R, abs=1e-3)


@pytest.mark.parametrize("between", [lambda s: s.compute_overlaps(), lambda s: s.step(1)],
                         ids=["overlap_probe", "impulse_step"])
def test_step_hertz_keeps_its_contacts_after_another_search(between):
    """The pairs that are apart close and rebound."""
    s = _spheres(PAIRS, 0.0, dt=2.0e-5)
    s.set_hertz_material(0, 1.0e6, 0.25)
    s.step_hertz(1, skin_frac=1.0)
    between(s)
    s.set_velocities(_closing(5.0))
    s.step_hertz(900, skin_frac=1.0)
    v = np.asarray(s.get_velocities())[:, 0].reshape(24, 2)[::2]
    assert np.all(v[:, 0] < 0.0) and np.all(v[:, 1] > 0.0), f"every pair rebounds: {v}"


def _impulse_run(probe, skin):
    """100 spheres that fall and collide; `probe`: compute_overlaps after every step."""
    rng = np.random.RandomState(1)
    ax = 1.02 * np.arange(5) - 2.0
    pos = np.array([(x, y, R + 1.02 * k) for k in range(4) for x in ax for y in ax])
    pos[:, :2] += rng.uniform(-0.01, 0.01, (len(pos), 2))
    s = _spheres(pos, skin)
    s.set_gravity((0.0, 0.0, -9.81))
    s.set_material_params(0.0, 0.0, 0.5)
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s.set_velocities(_f32(rng.uniform(-1.0, 1.0, (len(pos), 3))))
    for _ in range(300):
        s.step(1)
        if probe:
            s.compute_overlaps()
    return np.hstack([s.get_positions(), s.get_velocities()])


def _hertz_run(probe, _skin):
    """Two layers of spheres that slide over each other; in y they are 0.2 apart, near enough for
    the pair list of step_hertz but not for the probe's."""
    ax = np.arange(4) * 0.998
    pos = np.array([(x, 1.2 * y, z) for z in (0.0, 0.998) for x in ax for y in range(4)])
    vel = np.zeros_like(pos)
    vel[:, 0] = np.where(pos[:, 2] > 0.5, 0.05, -0.05)
    s = _spheres(pos, 0.0, dt=2.0e-5)
    s.set_material_params(0.5, 0.0, 0.4)
    s.set_hertz_material(0, 1.0e6, 0.25)
    s.set_velocities(_f32(vel))
    for _ in range(20):
        s.step_hertz(20)
        if probe:
            s.compute_overlaps()
    return np.hstack([s.get_positions(), s.get_velocities(), s.get_angular_velocities()])


RUNS = {"impulse": (_impulse_run, 0.0), "impulse_verlet_skin": (_impulse_run, 0.2),
        "hertz": (_hertz_run, 0.0)}


@pytest.mark.parametrize("name", RUNS)
def test_a_probe_after_every_step_changes_nothing(name):
    """Bit for bit, so on one thread (a new process) and on a host build: only there is a run the
    same twice."""
    if not isinstance(_spheres([[0.0, 0.0, 0.0]], 0.0).get_positions_view(), np.ndarray):
        pytest.skip("a device run is not bit-reproducible")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.abspath(__file__), name], env=env, check=True)


if __name__ == "__main__":
    run, run_skin = RUNS[sys.argv[1]]
    plain, again, probed = run(False, run_skin), run(False, run_skin), run(True, run_skin)
    assert np.array_equal(plain, again), "the run must repeat itself"
    assert np.array_equal(plain, probed), f"largest difference {np.abs(plain - probed).max()}"
