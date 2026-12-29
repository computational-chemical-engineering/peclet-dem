"""Island sleeping (`set_sleeping`, on by default) against the same run without it.

A grain at rest falls asleep and is skipped by the integrator, so whatever sets it in motion must
wake it in the step in which it starts to act. Every test settles a scene until all grains sleep,
then applies one change to two copies of it: one keeps sleeping on, the other turns it off in the
same step. The two must agree from that step on, bit for bit for a single grain.
"""
import numpy as np
import pytest

from peclet import dem

R, G, DT = 0.5, 9.81, 1.0e-3


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _scene(pos, friction=0.5, skin=0.0, asleep=1.0):
    """Unit-mass spheres on the plane z = 0, stepped until the fraction `asleep` of them sleeps."""
    n = len(pos)
    s = dem.Simulation(n + 8)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-20.0, -20.0, -1.0), (20.0, 20.0, 40.0))
    s.set_periodic(False, False, False)
    s.set_gravity((0.0, 0.0, -G))
    s.set_material_params(0.0, 0.0, friction)
    s.set_solver_iterations(8, 8)
    s.set_verlet_skin(skin)
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s.set_dt(DT)
    s.set_positions(_f32(pos))
    s.set_velocities(np.zeros((n, 3), np.float32))
    for _ in range(40):
        s.step(50)
        if s.num_asleep >= asleep * n:
            return s
    raise AssertionError(f"{s.num_asleep} of {n} grains asleep after 2000 steps")


def _write_view(view, value):
    """Fill a zero-copy (N,3) view: NumPy on a host build, CuPy on a device one."""
    if isinstance(view, np.ndarray):
        view[...] = value
        return
    cp = pytest.importorskip("cupy")
    cp.from_dlpack(view)[...] = cp.asarray(np.asarray(value, np.float32))
    cp.cuda.get_current_stream().synchronize()


def _state(s):
    return np.hstack([np.asarray(a).reshape(s.num_particles, -1) for a in (
        s.get_positions(), s.get_velocities(), s.get_angular_velocities(), s.get_quaternions())])


def _compare(pos, change, steps=60, **scene):
    """Trajectories of `change` applied to the sleeping scene, with sleeping on and off from there
    on. `steps` stays below the 64 quiet steps after which a grain may sleep again."""
    out = []
    for sleeping in (True, False):
        s = _scene(pos, **scene)
        frames = [_state(s)]  # frame 0: before the change
        change(s)
        if not sleeping:
            s.set_sleeping(False)
        for _ in range(steps):
            s.step(1)
            frames.append(_state(s))
        out.append(np.array(frames))
    on, off = out
    assert np.array_equal(on[0], off[0]), "the two copies differ before the change"
    return on, off


ONE = [[0.0, 0.0, R]]
SKIN = pytest.mark.parametrize("skin", [0.0, 0.2], ids=["rebuild", "verlet_skin"])


@SKIN
@pytest.mark.parametrize("force", [(0.0, 0.0, 3.0 * G), (2.0 * G, 0.0, 0.0)], ids=["up", "side"])
@pytest.mark.parametrize("how", ["setter", "view"])
def test_external_force_moves_a_sleeping_grain(force, how, skin):
    """3 weights upward, or a sideways force above friction, by the setter and by the view."""
    def change(s):
        if how == "setter":
            s.set_external_forces(_f32([force]))
        else:
            _write_view(s.get_external_forces_view(), force)

    on, off = _compare(ONE, change, skin=skin)
    assert np.array_equal(on, off), np.abs(on - off).max()
    axis = 2 if force[2] else 0
    accel = 2.0 * G if force[2] else 1.5 * G  # friction 0.5 holds back half a weight
    dist = on[-1, 0, axis] - (R if axis == 2 else 0.0)
    assert dist == pytest.approx(0.5 * accel * (60 * DT) ** 2, rel=0.02)


def test_grain_falls_when_the_external_force_ends():
    """The force lifts the grain and is then cleared: no grain may sleep in mid-air."""
    s = _scene(ONE)
    s.set_external_forces(_f32([(0.0, 0.0, 3.0 * G)]))
    s.step(100)
    s.clear_external_forces()
    s.step(10)
    v = float(s.get_velocities()[0, 2])
    assert v == pytest.approx(2.0 * G * 100 * DT - G * 10 * DT, rel=1e-3)
    s.step(1000)
    assert float(s.get_positions()[0, 2]) == pytest.approx(R, abs=1e-3)


def test_zero_external_force_leaves_sleepers_asleep():
    s = _scene(ONE)
    s.set_external_forces(np.zeros((1, 3), np.float32))
    p = np.asarray(s.get_positions()).copy()
    s.step(20)
    assert s.num_asleep == 1
    assert np.array_equal(p, np.asarray(s.get_positions()))


def test_uniform_force_lifts_a_settled_bed():
    """400 grains, settled, at least 350 asleep, under 1.2 weights upward: all rise with 0.2 g."""
    rng = np.random.RandomState(5)
    ax = 1.02 * np.arange(10) - 4.6
    pos = np.array([(x, y, R + 1.02 * k) for k in range(4) for x in ax for y in ax])
    pos[:, :2] += rng.uniform(-0.01, 0.01, (len(pos), 2))
    s = _scene(pos, asleep=350 / 400)
    z0 = np.asarray(s.get_positions())[:, 2].copy()
    s.set_external_forces(_f32(np.tile((0.0, 0.0, 1.2 * G), (len(pos), 1))))
    s.step(500)
    rise = np.asarray(s.get_positions())[:, 2] - z0
    assert rise.mean() == pytest.approx(0.5 * 0.2 * G * 0.5**2, rel=0.02)
    assert rise.min() > 0.8 * rise.mean()


def _tray(s, half=(6.0, 6.0, 0.5), center=(0.0, 0.0, -0.5)):
    """An analytic box wall; the default one has its top face at z = 0. Returns its index."""
    kind_box = np.array([3, 0, 0], np.int32)
    reals = _f32([*half, 0, 0, 0, 0, 0, *center, 0, 0, 0, 1, 1])
    return s.add_analytic_wall(kind_box, reals, 0, False, 0.0, 0.5)


def _view_z(name, value):
    def change(s):
        view = getattr(s, name)()
        a = np.zeros((s.num_particles, 3), np.float32)
        a[:, 2] = value
        _write_view(view, a)
    return change


STACK = [[0.0, 0.0, R], [0.0, 0.0, 3.0 * R]]
CHANGES = {
    "gravity_tilted": (ONE, lambda s: s.set_gravity((G, 0.0, -0.1 * G))),
    "gravity_reversed": (ONE, lambda s: s.set_gravity((0.0, 0.0, G))),
    "velocity": (ONE, lambda s: s.set_velocities(_f32([[1.0, 0.0, 0.0]]))),
    "slow_velocity": (ONE, lambda s: s.set_velocities(_f32([[0.05, 0.0, 0.0]]))),
    "velocity_view": (ONE, _view_z("get_velocities_view", 1.0)),
    "spin": (ONE, lambda s: s.set_angular_velocities(_f32([[0.0, 5.0, 0.0]]))),
    "positions": (ONE, lambda s: s.set_positions(_f32([[0.0, 0.0, 2.0]]))),
    "positions_view": (ONE, _view_z("get_positions_view", 2.0)),
    "growth": (STACK, lambda s: s.set_growth_params(5.0, 0.5)),
    "scales": (STACK, lambda s: s.set_scales(_f32([1.1, 1.1]))),
    "global_scale": (STACK, lambda s: s.set_global_scale(1.1)),
}


@SKIN
@pytest.mark.parametrize("name", CHANGES)
def test_a_change_from_outside_wakes_sleepers(name, skin):
    """Gravity, state and size written while the grains sleep act from the next step on."""
    pos, change = CHANGES[name]
    on, off = _compare(pos, change, skin=skin)
    assert np.abs(off[-1] - off[0]).max() > 1e-3, "the change must move something"
    # A grain with two contacts gets its two stored impulses in the order of the threads.
    tolerance = 1e-7 if len(pos) > 1 else 0.0
    assert np.abs(on - off).max() <= tolerance, np.abs(on - off).max()


@pytest.mark.parametrize("velocity", [0.2, -0.2], ids=["up", "down"])
@pytest.mark.parametrize("surface_velocity", [True, False], ids=["with_velocity", "geometry_only"])
def test_sleepers_follow_a_moving_wall(velocity, surface_velocity):
    """Two stacked spheres on a tray that rises or sinks slower than free fall ride on it."""
    ends = []
    for sleeping in (True, False):
        s = dem.Simulation(8)
        s.initialize_shape("sphere", radius=R)
        s.set_domain((-20.0, -20.0, -5.0), (20.0, 20.0, 40.0))
        s.set_periodic(False, False, False)
        s.set_gravity((0.0, 0.0, -G))
        s.set_material_params(0.0, 0.0, 0.5)
        s.set_solver_iterations(8, 8)
        wall = _tray(s)
        s.set_dt(DT)
        s.set_positions(_f32(STACK))
        s.set_velocities(np.zeros((2, 3), np.float32))
        s.step(200)
        assert s.num_asleep == 2
        s.set_sleeping(sleeping)
        for i in range(500):
            s.set_wall_transform(wall, (0.0, 0.0, velocity * (i + 1) * DT))
            if surface_velocity:
                s.set_wall_velocity(wall, (0.0, 0.0, velocity))
            s.step(1)
        ends.append(np.asarray(s.get_positions())[:, 2].copy())
    assert ends[0] == pytest.approx(ends[1], abs=1e-6)
    assert ends[0] == pytest.approx([R + velocity * 0.5, 3.0 * R + velocity * 0.5], abs=5e-3)


def test_a_wall_added_under_sleepers_pushes_them_out():
    s = _scene(ONE)
    _tray(s, half=(6.0, 6.0, 0.6), center=(0.0, 0.0, -0.5))  # its top face at z = 0.1
    s.step(50)
    assert float(s.get_positions()[0, 2]) == pytest.approx(R + 0.1, abs=5e-3)


@SKIN
def test_new_particle_set_forgets_the_cached_pairs(skin):
    """A second set_positions with one more grain, 0.12 deep in the first: the pair list kept for
    the first set (Verlet skin) does not hold the pair and must not hide it."""
    s = dem.Simulation(8)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0))
    s.set_solver_iterations(8, 8)
    s.set_verlet_skin(skin)
    s.set_dt(DT)
    s.set_positions(_f32([[0.9, 0.0, 0.0]]))
    s.step(5)
    s.set_positions(_f32([[0.9, 0.0, 0.0], [0.02, 0.0, 0.0]]))
    s.step(1)
    p = np.asarray(s.get_positions())
    assert p[0, 0] - p[1, 0] > 0.98


def test_writing_the_same_state_back_leaves_sleepers_asleep():
    s = _scene(ONE)
    s.set_velocities(_f32(s.get_velocities()))
    s.set_quaternions(_f32(s.get_quaternions()))
    s.set_gravity((0.0, 0.0, -G))
    s.compute_overlaps()
    s.step(1)
    assert s.num_asleep == 1


def test_overlap_probe_does_not_hide_a_write():
    """compute_overlaps between a write to a sleeping grain and the step."""
    s = _scene(ONE)
    s.set_velocities(_f32([[0.0, 0.0, 1.0]]))
    s.compute_overlaps()
    s.step(10)
    assert float(s.get_positions()[0, 2]) > R + 5e-3


@pytest.mark.parametrize("change", ["periodic_off", "wider_box"])
def test_sleeper_on_a_periodic_image_falls_when_the_image_goes(change):
    """A sphere rests on three pinned ones, two of them through the periodic face x = 0. Without the
    periodicity, or with the face moved away, two of its supports are gone."""
    ends = []
    for sleeping in (True, False):
        s = dem.Simulation(8)
        s.initialize_shape("sphere", radius=R)
        s.set_domain((0.0, -20.0, -1.0), (6.0, 20.0, 40.0))
        s.set_periodic(True, False, False)
        s.set_gravity((0.0, 0.0, -G))
        s.set_material_params(0.0, 0.0, 0.5)
        s.set_solver_iterations(8, 8)
        s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        s.set_dt(DT)
        s.set_positions(_f32([[0.6, 0.0, R], [5.4, 0.52, R], [5.4, -0.52, R], [0.0, 0.0, 1.25]]))
        s.set_velocities(np.zeros((4, 3), np.float32))
        s.set_inv_mass(_f32([0.0, 0.0, 0.0, 1.0]))
        s.step(3000)
        assert s.num_asleep == 4
        s.set_sleeping(sleeping)
        z0 = float(s.get_positions()[3, 2])
        if change == "periodic_off":
            s.set_periodic(False, False, False)
        else:
            s.set_domain((-6.0, -20.0, -1.0), (12.0, 20.0, 40.0))
        s.step(60)
        ends.append(_state(s))
    assert ends[1][3, 2] < z0 - 3e-3, "without sleeping it must fall"
    assert np.abs(ends[0] - ends[1]).max() < 1e-4  # the order of the contacts may differ


def test_a_slow_belt_carries_a_pile():
    """Four spheres and a fifth on top of them on a wall whose surface moves at 0.03 m/s, slower than
    the speed below which a grain may fall asleep: the top one, which does not touch the wall, rides
    along with the rest."""
    a = 0.5 * 1.01
    pile = [[-a, -a, R], [a, -a, R], [-a, a, R], [a, a, R], [0.0, 0.0, R + 0.7]]
    travel = []
    for sleeping in (True, False):
        s = dem.Simulation(8)
        s.initialize_shape("sphere", radius=R)
        s.set_domain((-20.0, -20.0, -5.0), (20.0, 20.0, 40.0))
        s.set_periodic(False, False, False)
        s.set_gravity((0.0, 0.0, -G))
        s.set_material_params(0.0, 0.0, 0.8)
        s.set_solver_iterations(8, 8)
        belt = _tray(s)
        s.set_dt(DT)
        s.set_positions(_f32(pile))
        s.set_velocities(np.zeros((5, 3), np.float32))
        s.set_inv_inertia(np.zeros((5, 3), np.float32))  # no rolling
        s.step(1000)
        assert s.num_asleep == 5
        s.set_sleeping(sleeping)
        x0 = np.asarray(s.get_positions())[:, 0].copy()
        s.set_wall_velocity(belt, (0.03, 0.0, 0.0))
        s.step(2000)
        travel.append(np.asarray(s.get_positions())[:, 0] - x0)
    assert travel[1] == pytest.approx(np.full(5, 0.03 * 2000 * DT), rel=0.05)
    assert travel[0] == pytest.approx(travel[1], abs=1e-3)
    s = _scene(ONE)
    belt = _tray(s, center=(0.0, 0.0, -10.0))  # out of reach
    s.set_wall_velocity(belt, (0.03, 0.0, 0.0))
    s.step(200)
    assert s.num_asleep == 0
    s.set_wall_velocity(belt, (0.0, 0.0, 0.0))
    s.step(200)
    assert s.num_asleep == 1, "a wall at rest lets the bed sleep again"


def test_an_awake_support_taken_away_through_the_view():
    """The lower of two spheres spins without friction and stays awake; the upper sleeps on it."""
    ends = []
    for sleeping in (True, False):
        s = _scene(STACK, friction=0.0)
        s.set_angular_velocities(_f32([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]))
        s.step(500)
        assert s.num_asleep == 1
        s.set_sleeping(sleeping)
        p = _f32(s.get_positions())
        p[0, 0] += 8.0
        _write_view(s.get_positions_view(), p)
        s.step(60)
        ends.append(_state(s))
    assert ends[1][1, 2] == pytest.approx(3.0 * R - 0.5 * G * (60 * DT) ** 2, abs=2e-3)
    assert np.array_equal(ends[0], ends[1]), np.abs(ends[0] - ends[1]).max()


SETTERS = {
    "scales": (lambda s, x: s.set_scales(_f32([x]))),
    "scales_uniform": (lambda s, x: s.set_scales_uniform(x)),
    "inv_mass": (lambda s, x: s.set_inv_mass(_f32([x]))),
    "material_ids": (lambda s, x: s.set_material_ids(np.array([0 if x == 1.0 else 1], np.uint8))),
    "growth": (lambda s, x: s.set_growth_params(0.0, x)),
}


@pytest.mark.parametrize("name", SETTERS)
def test_only_a_new_value_wakes_sleepers(name):
    """A setter that repeats the present value leaves the grain asleep, a new value wakes it."""
    s = _scene(ONE)
    for _ in range(3):
        SETTERS[name](s, 1.0)
        s.step(1)
        assert s.num_asleep == 1
    SETTERS[name](s, 0.9)
    s.step(1)
    assert s.num_asleep == 0


def _dropped_on(mass, dt=0.01):
    """A grain asleep on the floor under one of `mass` times its own that falls 2.3 diameters and
    hits it below the speed that wakes a sleeper (6.7 of 7.8 m/s)."""
    s = dem.Simulation(8)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-20.0, -20.0, -1.0), (20.0, 20.0, 40.0))
    s.set_periodic(False, False, False)
    s.set_gravity((0.0, 0.0, -G))
    s.set_material_params(0.0, 0.0, 0.3)
    s.set_solver_iterations(12, 8)
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s.set_dt(dt)
    s.set_positions(_f32([(0.0, 0.0, R), (0.0, 0.0, 3.8)]))
    s.set_velocities(np.zeros((2, 3), np.float32))
    s.set_inv_mass(_f32([1.0, 1.0 / mass]))
    s.set_inv_inertia(_f32([[10.0] * 3, [10.0 / mass] * 3]))
    return s


@pytest.mark.parametrize("mass", [1.0, 10.0, 100.0])
def test_a_push_does_not_move_a_sleeper(mass):
    """The neighbour rests on the sleeper, which stays where it fell asleep. It used to take the
    push as a body of 100 times its mass and to keep that motion, while its contact with the floor
    was not solved: 0.013 (mass 10) and 0.133 (mass 100) into the floor."""
    s = _dropped_on(mass)
    s.step(65)
    assert s.num_asleep == 1, "the lower grain is not asleep when the other one hits it"
    asleep_at = np.asarray(s.get_positions())[0].copy()
    s.step(235)
    x = np.asarray(s.get_positions())
    assert s.num_asleep == 2
    assert np.array_equal(x[0], asleep_at)
    assert x[1, 2] == pytest.approx(3 * R, abs=5e-3)


def test_a_sleeper_does_not_turn_under_friction():
    """A slowly spinning grain falls on a sleeping one and sticks: the slip at the contact stops in
    that step, as on a fixed body. A sleeper with its full inverse inertia turned along inside the
    solve, and 0.4 of the slip was left."""
    s = _dropped_on(1.0)
    spin = 0.5
    s.set_angular_velocities(_f32([(0.0, 0.0, 0.0), (spin, 0.0, 0.0)]))
    s.step(65)
    assert s.num_asleep == 1
    for _ in range(100):
        s.step(1)
        v = np.asarray(s.get_velocities())[1]
        if v[2] > -1.0:
            break
    assert s.num_asleep == 1
    slip = v[1] + np.asarray(s.get_angular_velocities())[1, 0] * R  # w x (0, 0, -R)
    assert abs(slip) < 0.03 * spin * R


def test_max_overlap_counts_the_contacts_of_sleepers():
    """Two grains fall asleep 0.1 deep in the floor and 0.2 in each other (no position solve until
    then). The solver leaves their contacts out, and max_overlap used to read 0."""
    s = dem.Simulation(10)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-20.0, -20.0, -1.0), (20.0, 20.0, 40.0))
    s.set_periodic(False, False, False)
    s.set_gravity((0.0, 0.0, -G))
    s.set_material_params(0.0, 0.0, 0.5)
    s.set_solver_iterations(0, 8)
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s.set_dt(DT)
    s.set_positions(_f32([(0.0, 0.0, 0.4), (0.0, 0.0, 1.2)]))
    s.set_velocities(np.zeros((2, 3), np.float32))
    s.step(200)
    assert s.num_asleep == 2
    s.set_solver_iterations(8, 8)
    s.step(1)
    assert s.num_asleep == 2
    seen = s.max_overlap
    assert seen == pytest.approx(0.2, abs=2e-3)
    assert seen == pytest.approx(s.compute_overlaps(), abs=1e-6)
