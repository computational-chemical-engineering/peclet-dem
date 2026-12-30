"""What `step_hertz` cannot do it refuses, with the way out in the message.

Each of these settings was dropped without a word: grains fell through a wall made with
add_analytic_wall, and a force, a torque, a thermostat or growth had no effect.
"""
import numpy as np
import pytest

from peclet import dem


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _pair(floor=None):
    """Two spheres at rest at z = 0.6 under gravity, above a floor at z = 0."""
    s = dem.Simulation(2)
    s.initialize_shape("sphere", radius=0.5)
    lo, hi = (-4.0, -4.0, -1.0), (4.0, 4.0, 4.0)
    s.set_domain(lo, hi)
    s.set_hertz_material(0, 1.0e6, 0.25)
    if floor == "analytic":  # a box with its top face at z = 0
        s.add_analytic_wall(np.array([3, 0, 0], np.int32),
                            _f32([4, 4, 0.5, 0, 0, 0, 0, 0, 0, 0, -0.5, 0, 0, 0, 1, 1]), 0, False,
                            0.5, 0.3)
    else:
        dem.build_wall_sdf(lambda p: p[:, 2], (lo, hi), resolution=(17, 17, 21)).add_to(
            s, restitution=0.5, friction=0.3)
    s.set_positions(_f32([[-1, 0, 0.6], [1, 0, 0.6]]))
    s.set_gravity((0.0, 0.0, -10.0))
    s.set_dt(1.0e-4)
    return s


REFUSED = {
    "force": (lambda s: s.set_external_forces(_f32([[0, 0, 0], [1, 0, 0]])),
              "clear_external_forces", lambda s: s.clear_external_forces()),
    "torque": (lambda s: s.set_external_torques(_f32([[0, 0, 0], [0, 1, 0]])),
               "clear_external_torques", lambda s: s.clear_external_torques()),
    "thermostat": (lambda s: s.set_thermostat(1.0, 0.1), "set_thermostat",
                   lambda s: s.set_thermostat(0.0, 0.0)),
    "growth": (lambda s: s.set_growth_params(1.0, 0.5), "set_growth_params",
               lambda s: s.set_growth_params(0.0)),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_setting_without_effect_is_refused(name):
    apply, way_out, undo = REFUSED[name]
    s = _pair()
    apply(s)
    before = np.asarray(s.get_positions()).copy()
    with pytest.raises(RuntimeError, match=way_out):
        s.step_hertz(1)
    assert np.array_equal(before, s.get_positions())
    undo(s)
    s.step_hertz(1)


def test_an_analytic_wall_is_refused():
    s = _pair("analytic")
    with pytest.raises(RuntimeError, match="add_sdf_wall or build_wall_sdf"):
        s.step_hertz(1)


def test_the_same_wall_as_a_grid_holds():
    s = _pair()
    s.step_hertz(20000)
    assert np.asarray(s.get_positions())[:, 2] == pytest.approx(0.5, abs=5e-3)


def test_growth_that_has_ended_is_no_growth():
    s = _pair()
    s.set_growth_params(1.0, 1.0)
    s.step_hertz(1)


def test_the_read_out_of_an_earlier_step_is_not_given():
    """`step_hertz` does not write `num_contacts`, `num_manifolds` and `max_overlap`: they showed the
    numbers of the last impulse step, or 0."""
    s = _pair()
    s.set_solver_iterations(4, 4)
    s.step(1)
    assert s.max_overlap == 0.0 and s.num_contacts >= 0 and s.num_manifolds >= 0
    s.step_hertz(2000)
    for name in ("num_contacts", "num_manifolds", "max_overlap"):
        with pytest.raises(RuntimeError, match="step_hertz"):
            getattr(s, name)
    info = s.diagnostics.profiling_info()
    assert info["num_particles"] == 2 and info["num_contacts"] is None
    overlap = s.compute_overlaps()  # fills two of the three
    assert s.num_contacts >= 0 and s.max_overlap >= 0.0
    info = s.diagnostics.profiling_info()  # raised here
    assert info["num_contacts"] == s.num_contacts and info["max_overlap"] == pytest.approx(overlap)
    assert info["num_manifolds"] is None
    with pytest.raises(RuntimeError, match="manifolds"):
        s.num_manifolds
    s.step(1)
    assert s.num_manifolds >= 0


@pytest.mark.parametrize("name", [*REFUSED, "plane"])
def test_a_refused_call_changes_nothing(name):
    """The bed stays asleep, and the read-outs of the last impulse step stay readable."""
    s = _pair()
    s.set_solver_iterations(8, 8)
    s.set_material_params(0.0, 0.0, 0.3)
    s.set_dt(1.0e-3)
    s.step(1500)
    seen = s.num_contacts, s.num_manifolds, s.max_overlap, s.num_asleep
    assert seen[0] == 2 and seen[3] == 2
    if name == "plane":
        s.add_plane((0.0, 0.0, -0.5), (0.0, 0.0, 1.0))
    else:
        REFUSED[name][0](s)
    with pytest.raises(RuntimeError):
        s.step_hertz(1)
    assert (s.num_contacts, s.num_manifolds, s.max_overlap, s.num_asleep) == seen
    assert s.diagnostics.profiling_info()["num_manifolds"] == seen[1]
