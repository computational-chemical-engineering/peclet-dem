"""step() says once that a periodic side is shorter than 2.05 times the largest particle diameter.

In such a box a contact across the side can be lost: a grain gets one image per axis, and a pair
may be seen only from the side that the solve leaves out. Measured with a grain pressed on a fixed
one: in 14 of 160 places of the pair in a box of 1.52 diameters it went on as in free fall.
"""

import warnings

import numpy as np
import pytest
from peclet import dem

SIDE = 6.0


def _grains(extent, periodic=(False, True, False), diameter=1.0, shape=("sphere", 0.5), g=10.0):
    """Two grains far apart, the second one with half the diameter."""
    s = dem.Simulation(2)
    s.initialize_shape(*shape)
    s.set_domain(extent=extent, origin=(0.0, 0.0, 0.0), periodic=periodic)
    s.set_positions(np.array([[1, 0.5, 1], [4, 0.5, 4]], np.float32))
    s.set_scales(np.array([diameter, 0.5 * diameter], np.float32))
    s.set_solver_iterations(4, 4)
    s.set_gravity((0.0, 0.0, -g))
    s.set_dt(1e-3)
    return s


def _messages(s, calls=3):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(calls):
            s.step(1)
    return [str(w.message) for w in caught if "periodic side" in str(w.message)]


@pytest.mark.parametrize("g", [10.0, 0.0], ids=["gravity", "no gravity"])
def test_below_the_limit_one_message_with_the_numbers(g):
    got = _messages(_grains((SIDE, 2.0, SIDE), g=g))
    assert len(got) == 1
    assert "along y is 2 long" in got[0] and "(2.05;" in got[0]


@pytest.mark.parametrize(
    "options",
    [
        {"extent": (SIDE, 2.1, SIDE)},
        {"extent": (SIDE, 2.0, SIDE), "periodic": (True, False, False)},
        {"extent": (SIDE, 2.0, SIDE), "periodic": (False, False, False)},
    ],
    ids=["2.1 diameters", "the thin side is not periodic", "not periodic"],
)
def test_no_message(options):
    assert _messages(_grains(**options)) == []


def test_the_shortest_periodic_side_is_named():
    got = _messages(_grains((1.5, 2.0, 1.2), periodic=(True, True, False)))
    assert len(got) == 1 and "along x is 1.5 long" in got[0]


def test_a_box_is_measured_by_the_sphere_around_it():
    """A cube of edge 1 (half extent 0.5) has the diagonal sqrt(3): the limit is 3.551."""
    assert len(_messages(_grains((SIDE, 3.5, SIDE), shape=("box", 0.5)))) == 1
    assert _messages(_grains((SIDE, 3.6, SIDE), shape=("box", 0.5))) == []


@pytest.mark.parametrize("change", ["domain", "periodic", "scales", "global scale", "shape", "growth"])
def test_later_changes_are_seen(change):
    s = _grains((SIDE, 3.0, SIDE), periodic=(False, change != "periodic", False))
    if change in ("periodic", "growth"):
        s.set_scales_uniform(2.0)
    if change == "growth":
        s.set_growth_params(200.0, 0.5)  # diameter 1.22 after the first step, 1.49 after the second
    assert _messages(s, 1) == []
    if change == "domain":
        s.set_domain((0.0, 0.0, 0.0), (SIDE, 2.0, SIDE))
    elif change == "periodic":
        s.set_periodic(False, True, False)
    elif change == "scales":
        s.set_scales(np.array([0.5, 2.0], np.float32))
    elif change == "global scale":
        s.set_global_scale(2.0)
    elif change == "shape":
        s.initialize_shape("sphere", radius=1.0)
    assert len(_messages(s)) == 1


def test_without_a_velocity_solve_nothing_is_lost():
    s = _grains((SIDE, 2.0, SIDE))
    s.set_solver_iterations(4, 0)
    assert _messages(s) == []
