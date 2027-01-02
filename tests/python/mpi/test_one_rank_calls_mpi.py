"""What a distributed simulation does with the calls written for one rank (mpirun -np 1, 2, 4).

`step`, `relax` and `step_hertz` see only the particles of their own rank: two spheres that approach
each other from two ranks would fly through one another without a word. After `init_mpi` on more than
one rank these calls raise and name the call to use; on one rank they are allowed and unchanged.
Sleeping is not part of the distributed step: `step_mpi` says so once, on rank 0, as it does for
gravity without a velocity solve.
"""
import warnings

import numpy as np
from _mpi_common import SKIP, script_main, skip_unless_mpi

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem

LO, EXTENT, CELLS = (-4.0, -2.0, -2.0), (8.0, 4.0, 4.0), (32, 16, 16)
STEPS, DT = 100, 0.01  # each sphere travels 1.0 = its diameter; they touch after 0.5


def _pair(bodies, distributed, gravity=(0.0, 0.0, 0.0), periodic=(False, False, False)):
    """The spheres `bodies` (0 left, 1 right, 0.5 off the centre plane) approaching head-on."""
    s = dem.Simulation(4 if not any(periodic) else 64)  # room for the images
    s.set_domain(LO, tuple(a + b for a, b in zip(LO, EXTENT)))
    s.set_periodic(False, False, False)
    s.initialize_shape("sphere", radius=0.5)
    s.set_material_params(1.0, 1.0, 0.0)
    s.set_solver_iterations(20, 20)
    s.set_gravity(gravity)
    side = np.array([-1.0, 1.0])[bodies]
    zero = np.zeros_like(side)
    s.set_positions(np.column_stack([side, zero, zero]).astype(np.float32).reshape(-1, 3))
    s.set_velocities(np.column_stack([-side, zero, zero]).astype(np.float32).reshape(-1, 3))
    if distributed:
        s.init_mpi(origin=LO, extent=EXTENT, cells=CELLS, periodic=periodic)
        s.enable_mpi_step()
    s.set_dt(DT)
    return s


def _mine(comm):
    return [0, 1] if comm.size == 1 else [comm.rank] if comm.rank < 2 else []


def _state(s):
    n = s.num_particles
    return np.hstack([np.asarray(s.get_positions())[:n, :3], np.asarray(s.get_velocities())[:n, :3]])


def _gathered(comm, s):
    rows = np.vstack(comm.allgather(_state(s)))
    return rows[np.argsort(rows[:, 0])]


@skip_unless_mpi
def test_one_rank_steppers_refuse_or_agree():
    comm = MPI.COMM_WORLD
    serial = _pair([0, 1], distributed=False)
    serial.step(STEPS)
    want = _state(serial)
    assert want[0, 3] < -0.9 and want[1, 3] > 0.9, "the reference pair must bounce"
    s = _pair(_mine(comm), distributed=True)
    if comm.size == 1:
        s.step(STEPS)
        assert np.array_equal(_state(s), want), "one rank after init_mpi: step() must not change"
        s.relax(2)
        s.step_hertz(1)
        return
    before = _state(s)
    for name, args in (("step", (STEPS,)), ("relax", (2,)), ("step_hertz", (1,))):
        message = None
        try:
            getattr(s, name)(*args)
        except RuntimeError as exc:
            message = str(exc)
        got = _gathered(comm, s)
        assert message is not None, (
            f"np={comm.size}: {name}() ran on each rank alone. Velocities along x now "
            f"{got[:, 3]}; the pair on one rank after step({STEPS}) has {want[:, 3]}")
        named = {"step": "step_mpi", "relax": "init_mpi", "step_hertz": "step_hertz_mpi"}[name]
        assert message.startswith(name + ":") and named in message, message
        assert np.array_equal(_state(s), before), f"a refused {name}() must not move anything"
    s.step_mpi(STEPS)
    got = _gathered(comm, s)
    print(f"np={comm.size}: step_mpi against one rank, max difference {np.abs(got - want).max():.1e}")
    assert np.abs(got - want).max() < 1e-5


def _messages(s, calls, about="sleeping"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(calls):
            s.step_mpi(1)
    return [str(w.message) for w in caught if about in str(w.message)]


@skip_unless_mpi
def test_sleeping_notice():
    comm = MPI.COMM_WORLD
    down = (0.0, 0.0, -9.81)
    s = _pair(_mine(comm), distributed=True, gravity=down)
    assert s.sleeping, "sleeping is on by default"
    got = comm.allgather(len(_messages(s, 3)))
    assert got == [1] + [0] * (comm.size - 1), f"one notice, on rank 0 only; got {got}"

    s = _pair(_mine(comm), distributed=True, gravity=down)
    s.set_sleeping(False)
    assert _messages(s, 2) == [], "switched off: nothing to report"
    s = _pair(_mine(comm), distributed=True)
    assert _messages(s, 2) == [], "without gravity nothing sleeps on one rank either"


@skip_unless_mpi
def test_a_notice_turned_into_an_error_stops_no_rank():
    """With warnings as errors the notice is an exception on rank 0. It comes after the steps, so the
    other ranks do not wait for rank 0 in the middle of one."""
    comm = MPI.COMM_WORLD
    down = (0.0, 0.0, -9.81)
    ends = []
    for action in ("ignore", "error"):
        s = _pair(_mine(comm), distributed=True, gravity=down)
        raised = 0
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            try:
                s.step_mpi(STEPS)
            except UserWarning:
                raised = 1
        ends.append((comm.allgather(raised), _gathered(comm, s)))
    assert ends[0][0] == [0] * comm.size
    assert ends[1][0] == [1] + [0] * (comm.size - 1)
    assert np.array_equal(ends[0][1], ends[1][1]), "the steps must be complete on every rank"


@skip_unless_mpi
def test_velocity_solve_notice():
    """Gravity with 0 velocity iterations: one message, on rank 0."""
    comm = MPI.COMM_WORLD
    s = _pair(_mine(comm), distributed=True, gravity=(0.0, 0.0, -9.81))
    s.set_solver_iterations(20, 0)
    s.set_sleeping(False)
    got = comm.allgather(len(_messages(s, 3, "velocity solve")))
    assert got == [1] + [0] * (comm.size - 1), f"one notice, on rank 0 only; got {got}"


@skip_unless_mpi
def test_tangential_restitution_notice():
    """A tangential restitution without gravity, with a friction: one message, on rank 0."""
    comm = MPI.COMM_WORLD
    s = _pair(_mine(comm), distributed=True)
    assert _messages(s, 2, "restitution_tangent") == [], "the pair has no friction"
    s.set_material_params(1.0, 1.0, 0.3)
    got = comm.allgather(len(_messages(s, 3, "restitution_tangent")))
    assert got == [1] + [0] * (comm.size - 1), f"one notice, on rank 0 only; got {got}"


@skip_unless_mpi
def test_thin_periodic_side_notice():
    """The side y of init_mpi is 4 long; the larger sphere is on the last rank that has one. At a
    diameter of 2 (limit 4.1) one message, on rank 0; none at 1.9 (3.895) or if y is not periodic."""
    comm = MPI.COMM_WORLD
    for periodic, largest in ((True, 1.9), (True, 2.0), (False, 2.0)):
        s = _pair(_mine(comm), distributed=True, periodic=(False, periodic, False))
        s.set_scales(np.array([0.5, largest], np.float32)[_mine(comm)])
        got = comm.allgather(len(_messages(s, 3, "periodic side along y is 4 long")))
        expected = int(periodic and largest == 2.0)
        assert got == [expected] + [0] * (comm.size - 1), f"on rank 0 only; got {got}"


if __name__ == "__main__":
    script_main(test_one_rank_steppers_refuse_or_agree, test_sleeping_notice,
                test_a_notice_turned_into_an_error_stops_no_rank, test_velocity_solve_notice,
                test_tangential_restitution_notice, test_thin_periodic_side_notice)
