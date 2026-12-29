"""The same run in two sets of units: every length times `a`, every time times `b`, every mass times `c`.

The equations of motion do not know the units, so the scaled run must give the scaled result. With powers of two the
scaling adds no round-off, and the two runs must agree in every bit; an absolute limit in the code (a length, a mass,
a speed) breaks that. 1e-3 (a grain of 1 mm in SI units) and 1e3 are checked with a tolerance.

The bitwise runs have no friction: the friction solves ignore a sliding speed below 1e-7 (1e-9 in the PGS solve),
an absolute number that is still there. It is far below every speed of a grain, but not zero bits.

The runs are made in one child process on one thread, because the impulse solver is reproducible bit by bit only
there. On a GPU the order of the contacts, and with it the order of the sweeps, changes from run to run: grains with
many surface points differ between two runs in the same units by up to order one within 10 substeps. Those scenes are
skipped there, and the others take the tolerance.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

G = 9.8125          # exact in a few bits
DT = 1.0 / 512.0
UNDERFLOW = 1e-25   # the speed of a resting grain, squared in single precision, leaves the number range
MARKS = (1, 10, 200)  # substeps after which the states are compared


class Units:
    """Factors on length, time and mass, and the factors on the derived quantities."""

    def __init__(self, length, time, mass, friction=1.0):
        self.length, self.time, self.mass, self.friction = length, time, mass, friction
        self.speed = length / time
        self.accel = length / time**2
        self.energy = mass * self.speed**2
        self.modulus = mass / (length * time**2)
        self.inv_inertia = 1.0 / (mass * length**2)


ONE = Units(1.0, 1.0, 1.0)
# Density and gravity keep their SI values: a = b^2, c = a^3.
EXACT = {
    "lengths_/1024": Units(2.0**-10, 2.0**-5, 2.0**-30),
    "lengths_*1024": Units(2.0**10, 2.0**5, 2.0**30),
    "only_time_/1024": Units(1.0, 2.0**-10, 1.0),
    "only_time_*1024": Units(1.0, 2.0**10, 1.0),
    "only_mass_/2^30": Units(1.0, 1.0, 2.0**-30),
    "only_mass_*2^30": Units(1.0, 1.0, 2.0**30),
}
ROUNDED = {
    "millimeter": Units(1e-3, 1e-3**0.5, 1e-9),
    "kilometer": Units(1e3, 1e3**0.5, 1e9),
}
# (units, factor on every friction coefficient) of each run of a case
RUNS = {"one": (ONE, 1.0), "one_smooth": (ONE, 0.0), **{k: (u, 1.0) for k, u in ROUNDED.items()},
        **{k: (u, 0.0) for k, u in EXACT.items()}}


def f32(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def vec(x, factor):
    return tuple(float(v) * factor for v in x)


# ---- shapes and walls in size-1 units ------------------------------------------------------------

BOX_HALF = 0.4
TUBE = {"radius": 0.5, "height": 0.8, "thickness": 0.2}


def rounded_box(p):
    q = np.abs(p) - np.array([0.3, 0.35, 0.4])
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0) - 0.1


def lattice(f, lo, hi, n):
    """Samples of f on n^3 nodes, the origin and the spacing."""
    axes = [np.linspace(lo[d], hi[d], n) for d in range(3)]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    spacing = [(hi[d] - lo[d]) / (n - 1) for d in range(3)]
    return np.asfortranarray(f(p), dtype=np.float32), lo, spacing


def grid_shape(u):
    """The rounded box as a grid SDF; the empty shell is sampled by dem itself."""
    grid, lo, h = lattice(rounded_box, (-0.625,) * 3, (0.625,) * 3, 21)
    side = 2.0 * np.array([0.4, 0.45, 0.5])
    inv_i = 12.0 / np.array([side[1]**2 + side[2]**2, side[0]**2 + side[2]**2, side[0]**2 + side[1]**2])
    return (np.asfortranarray(grid * np.float32(u.length)), vec(lo, u.length), vec(h, u.length),
            np.zeros((0, 3), np.float32), vec(f32(inv_i), 1.0 / u.length**2), 0.75 * u.length)


def bowl(p):
    """A round vessel, axis along x, positive inside."""
    return 3.0 - np.hypot(p[..., 1] - 3.0, p[..., 2] - 3.0)


def add_bowl(s, u, e=0.25, mu=0.5):
    grid, lo, h = lattice(bowl, (-1.0,) * 3, (7.0,) * 3, 33)
    s.add_sdf_wall(np.asfortranarray(grid * np.float32(u.length)), vec(lo, u.length), vec(h, u.length), e,
                   mu * u.friction)


def add_floor(s):
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))


# ---- the bodies ----------------------------------------------------------------------------------

def layers(spacing, lo, seed, jitter=0.05):
    """3 x 3 x 3 grains on a jittered lattice."""
    ax = lo + spacing * np.arange(3)
    pts = np.array([[x, y, z] for z in ax for y in ax for x in ax])
    return pts + np.random.RandomState(seed).uniform(-jitter, jitter, pts.shape)


def add_shapes(s, u, kinds):
    """Registers `kinds`, the first as shape 0."""
    adders = {
        "sphere": lambda one: (s.initialize_shape if one else s.add_shape)("sphere", 0.5 * u.length),
        "box": lambda one: (s.initialize_shape if one else s.add_shape)("box", BOX_HALF * u.length),
        "tube": lambda one: (s.initialize_shape if one else s.add_shape)(
            "hollow_cylinder", **{k: v * u.length for k, v in TUBE.items()}),
        "grid": lambda one: (s.set_sdf_shape if one else s.add_sdf_shape)(*grid_shape(u)),
    }
    for i, kind in enumerate(kinds):
        adders[kind](i == 0)


def place(s, u, pos, seed, speed=0.5, mass=1.0):
    """Positions, a random orientation, linear and angular velocity, and the grains' mass."""
    n = len(pos)
    rng = np.random.RandomState(seed)
    s.set_positions(f32(pos) * np.float32(u.length))
    if s.num_shapes > 1:
        s.set_shape_ids(np.arange(n, dtype=np.int32) % s.num_shapes)
    unit = np.asarray(s.get_inv_inertia(), dtype=np.float32).reshape(-1, 3)
    s.set_inv_mass(np.full(n, 1.0 / (mass * u.mass), np.float32))
    s.set_inv_inertia(f32(unit / np.float32(mass * u.mass)))
    q = rng.normal(size=(n, 4))
    s.set_quaternions(f32(q / np.linalg.norm(q, axis=1, keepdims=True)))
    s.set_velocities(f32(rng.normal(0.0, speed, (n, 3))) * np.float32(u.speed))
    s.set_angular_velocities(f32(rng.normal(0.0, speed, (n, 3))) * np.float32(1.0 / u.time))


def scene(u, kinds, pos, *, gravity=G, e=0.25, mu=0.5, periodic=False, dt=DT, vel_it=8, **placing):
    from peclet import dem
    s = dem.Simulation(len(pos))
    add_shapes(s, u, kinds)
    lo, hi = (0.0, 4.0) if periodic else (-1.0, 7.0)
    s.set_domain((lo * u.length,) * 3, (hi * u.length,) * 3)
    s.set_periodic(periodic, periodic, periodic)
    s.set_gravity((0.0, 0.0, -gravity * u.accel))
    s.set_material_params(e, 0.0, mu * u.friction)
    s.set_solver_iterations(8, vel_it)
    s.set_sleeping(False)
    s.set_dt(dt * u.time)
    place(s, u, pos, **placing)
    return s


# ---- the cases: each returns a simulation and the function that advances it ------------------------

def on_plane(u, kind, spacing):
    s = scene(u, [kind], layers(spacing, 0.6, seed=1), seed=2)
    add_floor(s)
    return s, s.step


def case_sphere(u):
    return on_plane(u, "sphere", 1.0)


def case_box(u):
    return on_plane(u, "box", 1.1)


def case_tube(u):
    return on_plane(u, "tube", 1.1)


def case_grid_shape(u):
    return on_plane(u, "grid", 1.05)


def case_mixture_in_bowl(u):
    s = scene(u, ["sphere", "box", "tube", "grid"], layers(1.1, 1.9, seed=3), seed=4)
    add_bowl(s, u)
    return s, s.step


def case_restitution(u):
    """No gravity: one impulse per contact, at the refined contact point for the grid shape."""
    s = scene(u, ["grid"], layers(1.15, 1.8, seed=5), gravity=0.0, e=0.75, mu=0.25, seed=6, speed=2.0)
    add_bowl(s, u, e=0.75, mu=0.25)
    return s, s.step


def case_relax(u):
    s = scene(u, ["box"], layers(1.0, 0.4, seed=7), periodic=True, gravity=0.0, seed=8)
    return s, s.relax


def case_growth(u):
    s = scene(u, ["sphere"], layers(1.3, 0.5, seed=9), periodic=True, gravity=0.0, seed=10)
    s.set_growth_params(2.0 / u.time, 0.75)
    return s, s.step


def case_thermostat(u):
    """Starts hot (velocities near 2, target 1): the bath cools it."""
    s = scene(u, ["sphere"], layers(1.3, 0.5, seed=11), periodic=True, gravity=0.0, e=1.0, seed=12, speed=2.0)
    s.set_thermostat(u.energy, 0.125 * u.time, 1.0)
    return s, s.step


def case_sleeping(u):
    """At rest, every contact slightly closed."""
    pos = layers(0.999, 0.4995, seed=13, jitter=0.0)
    s = scene(u, ["sphere"], pos, e=0.0, seed=14, speed=0.0)
    add_floor(s)
    s.set_sleeping(True, consecutive=8)
    return s, s.step


def case_poisson_multilevel(u):
    s, step = on_plane(u, "sphere", 1.0)
    s.set_restitution_model("poisson")
    s.set_stabilization("multilevel")
    return s, step


def hertz(u, kinds, seed):
    s = scene(u, kinds, layers(1.05, 1.9, seed=seed), dt=2.0**-13, seed=seed + 1)
    s.set_hertz_material(0, 2.0**20 * u.modulus, 0.25)
    add_bowl(s, u)
    return s, s.step_hertz


def case_hertz_sphere(u):
    return hertz(u, ["sphere"], 15)


def case_hertz_mixture(u):
    return hertz(u, ["box", "tube", "grid"], 17)


CASES = {k[5:]: v for k, v in list(globals().items()) if k.startswith("case_")}


# Impulse solves of grains with many surface points: no two runs on a GPU are the same.
ORDER_DEPENDENT = {"box", "tube", "grid_shape", "mixture_in_bowl", "restitution", "relax"}


def state(s, u):
    """Position, velocity, orientation and angular velocity in size-1 units, one row per grain."""
    n = s.num_particles
    parts = ((s.get_positions(), 3, 1.0 / u.length), (s.get_velocities(), 3, 1.0 / u.speed),
             (s.get_quaternions(), 4, 1.0), (s.get_angular_velocities(), 3, u.time))
    return np.hstack([np.asarray(x, dtype=np.float64).reshape(-1, m)[:n] * f for x, m, f in parts])


def run(case, u, friction):
    u = Units(u.length, u.time, u.mass, friction)
    s, advance = CASES[case](u)
    out, done = [], 0
    for mark in MARKS:
        advance(mark - done)
        done = mark
        out.append(state(s, u))
    return np.array(out)


def on_gpu():
    s, _ = case_sphere(ONE)
    return not hasattr(s.get_positions_view(), "__array_interface__")


def run_all(path):
    np.savez(path, on_gpu=on_gpu(), **{f"{case}|{name}": run(case, *how) for case in CASES
                                       for name, how in RUNS.items()})


# ---- the tests -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    path = tmp_path_factory.mktemp("unit_scale") / "runs.npz"
    subprocess.run([sys.executable, os.path.abspath(__file__), str(path)], check=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=900)
    with np.load(path) as f:
        return dict(f)


def skip_order_dependent(runs, case):
    if runs["on_gpu"] and case in ORDER_DEPENDENT:
        pytest.skip("on a GPU this scene differs between two runs in the same units")


def differences(got, ref):
    """The largest difference at each mark, as a fraction of the largest value."""
    return [float(np.abs(g - r).max() / np.abs(r).max()) for g, r in zip(got, ref)]


def assert_close(got, ref):
    """Until 10 substeps; later the collisions have amplified the round-off to order one."""
    worst = differences(got, ref)
    assert np.isfinite(ref).all() and worst[0] < 1e-3 and worst[1] < 3e-2, worst


@pytest.mark.parametrize("name", EXACT)
@pytest.mark.parametrize("case", CASES)
def test_a_scaling_by_powers_of_two_changes_no_bit(runs, case, name):
    skip_order_dependent(runs, case)
    ref, got = runs[f"{case}|one_smooth"], runs[f"{case}|{name}"]
    if runs["on_gpu"]:
        assert_close(got, ref)
    else:
        assert np.abs(got - ref).max() <= UNDERFLOW, f"largest differences after {MARKS} substeps: {differences(got, ref)}"


@pytest.mark.parametrize("name", ROUNDED)
@pytest.mark.parametrize("case", CASES)
def test_millimeters_and_kilometers_change_only_the_round_off(runs, case, name):
    skip_order_dependent(runs, case)
    ref, got = runs[f"{case}|one"], runs[f"{case}|{name}"]
    assert_close(got, ref)


@pytest.mark.parametrize("length", [1e-6, 1e-3, 1e3])
def test_build_particle_keeps_the_inertia_of_a_small_body(length):
    pytest.importorskip("skimage")
    from peclet.dem import build_particle
    one = build_particle(rounded_box, ((-0.6,) * 3, (0.6,) * 3), resolution=24)
    got = build_particle(lambda p: length * rounded_box(p / length), ((-0.6 * length,) * 3, (0.6 * length,) * 3),
                         resolution=24)
    assert got.inv_inertia_unit * length**2 == pytest.approx(one.inv_inertia_unit, rel=1e-6)
    assert len(got.shell) == pytest.approx(len(one.shell), rel=0.05)


@pytest.mark.parametrize("length", [2.0**-10, 2.0**10])
def test_the_exported_distances_scale(length):
    fields = []
    for a in (1.0, length):
        s = on_plane(Units(a, 1.0, 1.0), "sphere", 1.0)[0]
        fields.append(np.asarray(s.get_sdf_grid((24, 24, 24))) / a)
    assert np.array_equal(*fields)


def test_the_dump_keeps_every_digit_of_a_length_in_meters(tmp_path):
    s = on_plane(Units(1e-5, 1e-3, 1e-15), "sphere", 1.0)[0]
    s.export_lammps(str(tmp_path / "bed.dump"), 0)
    lines = (tmp_path / "bed.dump").read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS")) + 1
    written = np.array([line.split()[2:5] for line in lines[first:]], np.float32)
    assert np.array_equal(written, np.asarray(s.get_positions(), np.float32).reshape(-1, 3))


if __name__ == "__main__":
    run_all(sys.argv[1])
