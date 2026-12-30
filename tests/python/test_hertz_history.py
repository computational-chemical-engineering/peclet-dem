"""What `step_hertz` keeps of a contact from step to step: the tangential spring and, for bodies with
a point shell, the stiffness of the contact patch.

It belongs to the contact. Renewing the list of candidate pairs (`skin_frac` decides how often) or
giving it more room must not touch it, and a new set of bodies must not inherit it.
"""
import numpy as np
import pytest

from peclet import dem
from peclet.dem.particle_builder import build_particle

V, DT, STEPS = 1.5, 1.0e-4, 2000


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _ellipsoid():
    """Half-axes 0.5, 0.3 and 0.225."""
    a = np.array([0.5, 0.3, 0.225])

    def f(p):
        k0 = np.linalg.norm(p / a, axis=1)
        k1 = np.linalg.norm(p / a**2, axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)

    return build_particle(f, ((-0.6, -0.4, -0.3), (0.6, 0.4, 0.3)), resolution=48,
                          target_shell_points=600)


SHELL = _ellipsoid()


def _simulation(shape, n, capacity=None):
    s = dem.Simulation(capacity or n)
    if shape == "ellipsoid":
        SHELL.apply_to(s)
    else:
        s.initialize_shape("sphere", radius=0.5)
    s.set_domain((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0))
    s.set_periodic(False, False, False)
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_hertz_material(0, 1.0e4, 0.3)
    s.set_dt(DT)
    return s


def _place(s, pos, vel, quat=None):
    n = len(pos)
    s.set_positions(_f32(pos))
    s.set_velocities(_f32(vel))
    if quat is not None:
        s.set_quaternions(_f32(np.tile(quat, (n, 1))))


def _state(s):
    return np.hstack([s.get_positions(), s.get_velocities(), s.get_angular_velocities()])


TILT = (0.0, np.sin(0.7), 0.0, np.cos(0.7))


def _pair(shape):
    s = _simulation(shape, 2)
    _place(s, [[0.05, 0.02, 1.02], [0.0, 0.0, 0.0]], [[0.4, 0.2, -V], [0.0, 0.0, 0.0]], TILT)
    return s


def _wall(shape):
    s = _simulation(shape, 1)
    dem.build_wall_sdf(lambda p: p[:, 2], ((-3.0, -3.0, -1.0), (3.0, 3.0, 3.0)),
                       resolution=(25, 25, 17)).add_to(s, restitution=0.5, friction=0.3)
    _place(s, [[0.0, 0.0, 0.52]], [[0.4, 0.2, -V]], TILT)
    return s


@pytest.mark.parametrize("shape", ["sphere", "ellipsoid"])
@pytest.mark.parametrize("scene", [_pair, _wall])
def test_the_list_does_not_change_a_collision(scene, shape):
    """Bit for bit: list renewed every few steps, now and then or never; one long call or short ones."""
    want = None
    for skin in (50.0, 0.3, 0.1, 0.03):
        for call in (STEPS, 1):
            s = scene(shape)
            v0 = np.array(s.get_velocities())
            for _ in range(STEPS // call):
                s.step_hertz(call, skin_frac=skin)
            got = _state(s)
            want = got if want is None else want
            assert np.abs(got[:, 3:6] - v0).max() > 0.1 * V, "there must be a collision"
            assert np.array_equal(got, want), (
                f"skin {skin}, calls of {call}: changed by {np.abs(got - want).max():.1e}")


def test_a_longer_list_keeps_the_springs():
    """The list outgrows its buffer while two of the grains are in contact."""
    n = 140  # 64 pairs per body fit
    pos = np.array([(3.0 * (k % 5), 3.0 * (k // 5 % 5), 3.0 * (k // 25)) for k in range(n)],
                   float)
    vel = np.zeros_like(pos)
    pos[1] = pos[0] + (0.05, 0.02, 0.98)
    vel[1] = (0.4, 0.2, -V)

    def run(first):
        s = _simulation("sphere", n)
        _place(s, pos, vel)
        s.step_hertz(300, skin_frac=first)  # in the middle of the contact
        s.step_hertz(STEPS, skin_frac=60.0)  # every pair
        return _state(s)

    assert np.array_equal(run(0.1), run(60.0))


def test_new_bodies_start_without_springs():
    """`set_positions` in the middle of a sliding contact with a wall."""
    old, new = _wall("sphere"), _wall("sphere")
    old.step_hertz(400)
    assert np.abs(np.array(old.get_angular_velocities())).max() > 0.1, "in contact, with friction"
    start = [[0.0, 0.0, 0.49]], [[0.0, 0.0, -V]], TILT
    _place(old, *start)
    old.set_angular_velocities(np.zeros((1, 3), np.float32))
    _place(new, *start)
    old.step_hertz(STEPS)
    new.step_hertz(STEPS)
    assert np.array_equal(_state(old), _state(new))


def test_a_sphere_in_a_corner_of_three_walls():
    """Every wall within reach is seen, also with no more capacity than bodies."""
    s = _simulation("sphere", 1)
    for axis in range(3):
        dem.build_wall_sdf(lambda p, axis=axis: p[:, axis], ((-1.0,) * 3, (3.0,) * 3),
                           resolution=17).add_to(s, restitution=0.2, friction=0.0)
    _place(s, [[0.51] * 3], [[0.0] * 3])
    s.set_gravity((-1.0, -1.0, -1.0))
    s.step_hertz(20000)
    assert np.asarray(s.get_positions())[0] == pytest.approx([0.5] * 3, abs=0.01)
