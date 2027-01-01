"""Friction at zero gravity under the distributed step: the friction of a collision belongs to its normal impulse, and
only the rank that fires the impulse applies it.

Pairs of spheres meet across the faces between the ranks, each pair once inside one block and once split over two,
also across the faces of a periodic box: every rank count must give the impulse of one rigid-body impact (the same number as `test_impulse_friction.py`). A gas
must follow the run on one rank to the rounding of the sums. Before the repair the friction had its own pass with a
bound from every listed pair and a division by the number of contacts of a body.

Run:  PYTHONPATH=<dem-build>:<core-python-build> mpirun -np 2 python tests/python/mpi/test_impulse_friction_mpi.py
      (also collected by pytest; skipped unless the MPI Python stack is importable)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _mpi_common import SKIP, script_main, skip_unless_mpi  # noqa: E402

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem

R, W = 0.5, 16.0


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _np(a):
    return np.asarray(a.get() if hasattr(a, "get") else a).astype(np.float64)


def _run(comm, pos, vel, mu, e, dt, steps, periodic=False):
    """`steps` steps without gravity; all grains on all ranks, sorted by their mark (the inverse mass, 1 to 1e-4)."""
    n = len(pos)
    mine = np.arange(comm.rank, n, comm.size)
    s = dem.Simulation(4 * n + 64)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((0.0,) * 3, (W,) * 3)
    s.set_periodic(periodic, periodic, periodic)
    s.set_material_params(e, 0.0, mu)
    s.set_gravity((0.0, 0.0, 0.0))
    s.set_dt(dt)
    s.set_solver_iterations(8, 30)
    s.set_positions(_f32(pos[mine].reshape(-1, 3)))
    s.set_velocities(_f32(vel[mine].reshape(-1, 3)))
    mark = 1.0 + 1e-4 * np.arange(n) / n
    s.set_inv_mass(_f32(mark[mine]))
    if comm.size == 1:
        s.step(steps)
    else:
        s.init_mpi(origin=(0.0,) * 3, extent=(W,) * 3, cells=(16,) * 3, periodic=(periodic,) * 3)
        s.enable_mpi_step()
        s.rebalance()
        s.step_mpi(steps)
    k = s.num_particles
    rows = np.vstack(comm.allgather(np.hstack([
        1.0 / _np(s.get_masses()).reshape(-1, 1)[:k], _np(s.get_positions())[:k, :3],
        _np(s.get_velocities()).reshape(-1, 3)[:k], _np(s.get_angular_velocities()).reshape(-1, 3)[:k]])))
    assert len(rows) == n, "a grain is lost or doubled"
    return rows[np.argsort(rows[:, 0]), 1:]


def _pairs():
    """60 pairs: the plane between two grains is at 8 (a face between ranks) or at 4, along x or y; five start gaps."""
    rng = np.random.default_rng(8)
    pos, vel = [], []
    for axis in range(2):
        for face in (8.0, 4.0):
            for k in range(15):
                mid = np.empty(3)
                mid[axis], mid[1 - axis] = face, (1.5, 11.5, 14.0)[k // 5] + 1.0 * (face == 8.0) * (k < 5)
                mid[2] = 1.2 + 2.9 * (k % 5) + 1.45 * axis
                n = np.eye(3)[axis]
                gap = (0.0001, 0.0005, 0.0015, 0.0045, 0.0095)[k % 5]
                t = rng.normal(size=3)
                t[axis] = 0.0
                t *= (3.0 if k % 3 else 0.3) / np.linalg.norm(t)
                pos += [mid - (R + 0.5 * gap) * n, mid + (R + 0.5 * gap) * n]
                vel += [0.5 * (n + t), -0.5 * (n + t)]
    return np.array(pos), np.array(vel)


def _check_pairs(shift, periodic):
    """Every pair against the exact impact and against the run on one rank, all pairs moved by `shift` along x and y."""
    comm = MPI.COMM_WORLD
    pos, vel = _pairs()
    gaps = np.linalg.norm(pos[:, None] - pos[None], axis=2) + 9.0 * np.eye(len(pos))
    assert np.sort(gaps, axis=1)[:, 1].min() > 1.3, "the pairs are independent"
    mu, e = 0.2, 0.5
    start = (pos + np.array([shift, shift, 0.0])) % W
    # The error left is the moment of contact: one step, and the rounding of the position over the steps before. At this
    # step the two together are least.
    got, one = (_run(c, start, vel, mu, e, 2e-4, 100, periodic) for c in (comm, MPI.COMM_SELF))
    d, u = pos[1::2] - pos[::2], vel[::2] - vel[1::2]
    b, c, uu = (d * u).sum(1), (d * d).sum(1) - 4 * R * R, (u * u).sum(1)
    n = d - u * ((b - np.sqrt(b * b - uu * c)) / uu)[:, None]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    vn = (u * n).sum(1, keepdims=True)
    vt = u - vn * n
    speed = np.linalg.norm(vt, axis=1, keepdims=True)
    size = np.minimum(speed / 7.0, mu * (1.0 + e) * vn / 2.0)  # two unit masses
    want = -(1.0 + e) * vn / 2.0 * n - size * vt / speed
    dv = got[:, 3:6] - vel
    err = max(np.linalg.norm(dv[::2] - want, axis=1).max(), np.linalg.norm(dv[1::2] + want, axis=1).max())
    if comm.rank == 0:
        print(f"np={comm.size}, shift {shift}: {len(want)} pairs, {int((size < 0.999 * speed / 7.0).sum())} sliding, "
              f"largest error of the impulse {err:.1e}, smallest tangential impulse {size.min():.3f}, against one rank "
              f"{np.abs(got - one).max():.1e}")
    assert err < 0.03 * size.min() and np.abs(got - one).max() < 1e-5


@skip_unless_mpi
def test_a_pair_split_over_ranks_gets_the_impulse_of_one_impact():
    _check_pairs(0.0, periodic=False)


@skip_unless_mpi
def test_a_pair_split_over_a_periodic_face_gets_the_impulse_of_one_impact():
    """The same pairs, half of them now across the faces of a periodic box: between ranks or within one."""
    _check_pairs(0.5 * W, periodic=True)


@skip_unless_mpi
def test_a_gas_follows_the_run_on_one_rank():
    """Thin enough that no grain is hit twice in one step: there the order of the two hits, which depends on the
    blocks of the ranks, decides the outcome, with friction and without.

    A check of the ranks, not of the law: up to 1.1.0 the friction was wrong but the same on every number of ranks, and
    this test passes there. The size of the friction is checked by the pairs above and in `test_impulse_friction.py`."""
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(3)
    q = (np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * 1.5 + 2.0
    v = rng.normal(size=q.shape)
    v -= v.mean(0)
    got, one = (_run(c, q, v, 0.5, 0.9, 1e-3, 400) for c in (comm, MPI.COMM_SELF))
    spin = np.abs(one[:, 6:]).max()
    off = np.abs(got - one).max()
    mass = 1.0 / (1.0 + 1e-4 * np.arange(len(v)) / len(v))
    drift = np.abs(mass @ (got[:, 3:6] - v)).max() / np.abs(v).sum()
    if comm.rank == 0:
        print(f"np={comm.size}: gas after 400 steps, against one rank {off:.1e}, largest spin {spin:.2f}, grains that "
              f"turn {int((np.abs(one[:, 6:]).max(1) > 0.01).sum())}, momentum {drift:.1e}")
    assert spin > 1.0 and off < 2e-4
    assert drift < 1e-6


if __name__ == "__main__":
    script_main(test_a_pair_split_over_ranks_gets_the_impulse_of_one_impact,
                test_a_pair_split_over_a_periodic_face_gets_the_impulse_of_one_impact,
                test_a_gas_follows_the_run_on_one_rank)
