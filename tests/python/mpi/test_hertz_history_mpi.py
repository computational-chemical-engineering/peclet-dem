"""What `step_hertz_mpi` keeps of a contact moves with the bodies to another rank (np 1, 2, 4).

The tangential spring and, for bodies with a point shell, the stiffness of the contact patch belong
to the contact. A pair that changes ranks in the middle of a collision ends as it does on one rank.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from _mpi_common import SKIP, script_main, skip_unless_mpi  # noqa: E402

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem
    from peclet.dem.particle_builder import build_particle

BOX = (16.0, 8.0, 8.0)  # two ranks meet at x = 8
V, DT, STEPS = 1.5, 1.0e-4, 2000
TILT = (0.0, np.sin(0.7), 0.0, np.cos(0.7))


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _ellipsoid():
    a = np.array([0.5, 0.3, 0.225])

    def f(p):
        k0 = np.linalg.norm(p / a, axis=1)
        k1 = np.linalg.norm(p / a**2, axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)

    return build_particle(f, ((-0.6, -0.4, -0.3), (0.6, 0.4, 0.3)), resolution=48,
                          target_shell_points=600)


def _scene(shell, pos, vel):
    s = dem.Simulation(64)
    shell.apply_to(s)
    s.set_domain((0.0, 0.0, 0.0), BOX)
    s.set_periodic(False, False, False)
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_hertz_material(0, 1.0e4, 0.3)
    s.set_dt(DT)
    s.set_positions(_f32(pos).reshape(-1, 3))
    s.set_velocities(_f32(vel).reshape(-1, 3))
    s.set_quaternions(_f32(np.tile(TILT, (len(pos), 1))).reshape(-1, 4))
    return s


def _state(s):
    n = s.num_particles
    rows = [np.asarray(a).reshape(-1, k)[:n] for a, k in (
        (s.get_positions(), 3), (s.get_velocities(), 3), (s.get_angular_velocities(), 3),
        (s.get_quaternions(), 4))]
    return np.hstack(rows)


def _collision(comm, shell, x0, drift, moves):
    """The two bodies fly in x at the speed `drift`; `moves`: rebalance twice during the contact."""
    pos = np.array([[x0 + 0.05, 4.02, 5.02], [x0, 4.0, 4.0]])
    vel = np.array([[drift + 0.4, 0.2, -V], [drift, 0.0, 0.0]])
    one = _scene(shell, pos, vel)
    one.step_hertz(STEPS, skin_frac=50.0)  # the list is never renewed
    s = _scene(shell, pos[comm.rank::comm.size], vel[comm.rank::comm.size])
    s.init_mpi(origin=(0.0,) * 3, extent=BOX, cells=(32, 16, 16), periodic=(False,) * 3)
    s.enable_mpi_step()
    for _ in range(STEPS // 100):
        s.step_hertz_mpi(100, skin_frac=0.1)
        if moves:
            s.rebalance()
            s.rebalance()
    if comm.size == 2 and not moves:
        assert s.diagnostics.split_stats()["drift_migrations"] > 1, "the pair must change ranks"
    want = _state(one)
    got = np.vstack(comm.allgather(_state(s)))
    order = np.argsort(-got[:, 2])
    assert np.abs(want[:, 3:6] - vel).max() > 0.1 * V, "there must be a collision"
    return got[order], want[np.argsort(-want[:, 2])]


@skip_unless_mpi
def test_a_contact_that_changes_ranks():
    comm = MPI.COMM_WORLD
    shell = _ellipsoid()
    for x0, drift, moves in ((7.6, 6.0, False), (8.0, 0.0, True)):
        got, want = _collision(comm, shell, x0, drift, moves)
        off = np.abs(got - want).max()
        if comm.rank == 0:
            print(f"np={comm.size}, drift {drift}, rebalance {moves}: against one rank {off:.1e}")
        assert np.array_equal(got, want)


if __name__ == "__main__":
    script_main(test_a_contact_that_changes_ranks)
