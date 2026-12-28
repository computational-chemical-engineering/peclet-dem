"""`set_solver_iterations(pos, vel)`: `vel` is 0 by default, which switches the velocity solve off.

Under a load a supported grain then stays where it is, held by the position solve, while its velocity
grows as g t. The run says so once, because everything that reads velocities is wrong.
"""
import warnings

import numpy as np
import pytest

from peclet import dem

G, DT = 9.81, 1.0e-3


def _sphere(gravity=G, iterations=None):
    s = dem.Simulation(4)
    s.initialize_shape("sphere", radius=0.5)
    s.set_domain((-5.0, -5.0, -1.0), (5.0, 5.0, 9.0))
    s.set_gravity((0.0, 0.0, -gravity))
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    if iterations is not None:
        s.set_solver_iterations(*iterations)
    s.set_positions(np.array([[0.0, 0.0, 0.5]], np.float32))
    s.set_dt(DT)
    return s


def _messages(s, steps):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(steps):
            s.step(1)
    assert all(w.filename == __file__ for w in caught), "the message points at the call of step"
    return [str(w.message) for w in caught]


def test_solver_iterations_reads_back():
    s = _sphere()
    assert s.solver_iterations[1] == 0, "the velocity solve is off by default"
    s.set_solver_iterations(12, 7)
    assert s.solver_iterations == (12, 7)
    with pytest.raises(AttributeError):
        s.solver_iterations = (1, 1)


def test_gravity_without_a_velocity_solve_warns_once():
    s = _sphere()
    got = _messages(s, 200)
    assert len(got) == 1 and "set_solver_iterations" in got[0], got
    # What the message is about: the sphere rests on the plane, its velocity says it falls.
    assert float(s.get_positions()[0, 2]) == pytest.approx(0.5, abs=1e-3)
    assert float(s.get_velocities()[0, 2]) == pytest.approx(-G * 200 * DT, rel=1e-3)


def test_an_external_force_without_a_velocity_solve_warns_once():
    s = _sphere(gravity=0.0)
    assert _messages(s, 2) == [], "no load, no message"
    s.set_external_forces(np.array([[0.0, 0.0, -G]], np.float32))
    assert len(_messages(s, 3)) == 1


def test_no_message_with_a_velocity_solve_or_without_dynamics():
    assert _messages(_sphere(iterations=(8, 4)), 3) == []
    s = _sphere()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.relax(2)


def test_a_warning_turned_into_an_error_comes_after_the_steps():
    s = _sphere()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning):
            s.step(5)
        assert float(s.get_velocities()[0, 2]) == pytest.approx(-G * 5 * DT, rel=1e-3)
        s.step(1)
