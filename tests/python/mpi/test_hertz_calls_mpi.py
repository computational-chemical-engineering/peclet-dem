"""`step_hertz_mpi` in many short calls does what it does in one long call (mpirun -np 1, 2, 4).

The displacement of the grains decides when the pair lists and the ghosts are renewed. That finding
used to be lost at the end of a call: with calls of 16 steps or fewer grains passed through each
other. The ranks must also agree on it, or they wait for each other for ever.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"  # only then is a run the same twice, bit for bit

import numpy as np  # noqa: E402
from _mpi_common import SKIP, script_main, skip_unless_mpi  # noqa: E402

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem

R, W, H, DT = 0.5, 8.0, 8.0, 1.0e-4
STEPS = 6800


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _scene(comm, pos, walls=True):
    """Spheres with friction in a box of 8 x 8 x 8; each rank starts with those of its own block."""
    s = dem.Simulation(4 * len(pos) + 64)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((0.0, 0.0, 0.0), (W, W, H))
    s.set_periodic(False, False, False)
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_hertz_material(0, 5.0e6, 0.3)
    s.set_dt(DT)
    if walls:
        dem.build_wall_sdf(
            lambda p: np.minimum.reduce([p[:, 2], p[:, 0], W - p[:, 0], p[:, 1], W - p[:, 1]]),
            ((-1.0, -1.0, -1.0), (W + 1.0, W + 1.0, H)), resolution=(41, 41, 37)).add_to(
                s, restitution=0.2, friction=0.3)
    s.set_positions(_f32(pos[comm.rank::comm.size].reshape(-1, 3)))
    s.init_mpi(origin=(0.0, 0.0, 0.0), extent=(W, W, H), cells=(16, 16, 16),
               periodic=(False, False, False))
    s.enable_mpi_step()
    s.rebalance()
    return s


def _gathered(comm, s):
    n = s.num_particles
    mine = np.hstack([np.asarray(a)[:n] for a in (s.get_positions(), s.get_velocities(),
                                                  s.get_angular_velocities())])
    rows = np.vstack(comm.allgather(mine))
    return rows[np.lexsort(rows[:, :3].T)]


def _settle(comm, call):
    """245 grains in 5 loose layers that fall and settle, sheared by an initial velocity."""
    ax = 0.55 + 1.12 * np.arange(7)
    pos = np.array([(x, y, 0.6 + 1.45 * k) for k in range(5) for y in ax for x in ax])
    pos += np.random.default_rng(1).uniform(-0.04, 0.04, pos.shape)
    s = _scene(comm, pos)
    s.set_gravity((0.0, 0.0, -10.0))
    z = np.asarray(s.get_positions())[:, 2]
    s.set_velocities(_f32(np.column_stack([0.4 * z, 0.2 * z, 0.0 * z]).reshape(-1, 3)))
    for _ in range(STEPS // call):
        s.step_hertz_mpi(call)
    return _gathered(comm, s)


@skip_unless_mpi
def test_short_calls_are_one_long_call():
    comm = MPI.COMM_WORLD
    want = _settle(comm, STEPS)
    host = isinstance(_scene(comm, np.full((comm.size, 3), 4.0), False).get_positions_view(),
                      np.ndarray)
    for call in (1, 10, 17):
        got = _settle(comm, call)
        gap = np.linalg.norm(got[:, None, :3] - got[None, :, :3], axis=2)
        gap = gap[np.triu_indices(len(got), 1)].min()
        if comm.rank == 0:
            print(f"np={comm.size}, calls of {call}: deepest overlap {1.0 - gap:.4f}, "
                  f"lowest centre {got[:, 2].min():.4f}, against one long call "
                  f"{np.abs(got - want).max():.1e}")
        assert gap > 0.98 * 2.0 * R and got[:, 2].min() > 0.98 * R
        if host:
            assert np.array_equal(got, want), f"calls of {call} steps are not one long call"


@skip_unless_mpi
def test_new_masses_reach_the_neighbour_ranks():
    """Both ranks compute the force of a contact between them, each from its own copy of the other
    body. A mass set between two calls must be in that copy: the momentum stays zero."""
    comm = MPI.COMM_WORLD
    s = _scene(comm, np.array([[4.0 + a * 0.497, 4.0 + b * 0.497, 4.0 + c * 0.497]
                               for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]), walls=False)
    s.step_hertz_mpi(1)
    x = np.asarray(s.get_positions())[:, 0]
    s.set_velocities(np.zeros((len(x), 3), np.float32))
    mass = np.where(x < 4.0, 1.0, 20.0)
    s.set_inv_mass(_f32(1.0 / mass))
    for _ in range(100):
        s.step_hertz_mpi(1)
    v = np.asarray(s.get_velocities()).reshape(-1, 3)
    total = comm.allreduce(mass @ v)
    scale = comm.allreduce(mass @ np.abs(v))
    if comm.rank == 0:
        print(f"np={comm.size}: momentum / sum |m v| {np.abs(total / scale).max():.1e}")
    assert np.all(scale > 1.0e-2) and np.all(np.abs(total) < 1.0e-5 * scale)


def _move_the_boundary(s, k):
    """Put four times the weight on the low or on the high part of x, in turn: bodies change ranks."""
    weights = np.ones((16, 16, 16), np.float32)  # z, y, x
    weights[:, :, :(4 if k % 2 else 12)] = 4.0
    s.migrate_to_weights(weights.ravel())


@skip_unless_mpi
def test_a_boundary_moved_between_calls_keeps_the_momentum():
    """A rank keeps the forces it computed on its ghosts. A body that came over between two calls got
    them in its first step: the momentum was wrong by up to 2.4e-2 of the sum of |m v|."""
    comm = MPI.COMM_WORLD
    ax = 4.0 + 0.8 * (np.arange(4) - 1.5)  # overlap 0.2: they push each other apart
    s = _scene(comm, np.array([[x, y, z] for z in ax for y in ax for x in ax]), walls=False)
    worst, owned = 0.0, set()
    for k in range(60):
        s.step_hertz_mpi(1 + k % 5)
        (_move_the_boundary if k % 3 else lambda s, k: s.rebalance())(s, k)
        owned.add(s.num_particles)
        v = np.asarray(s.get_velocities(), dtype=np.float64).reshape(-1, 3)
        total, scale = comm.allreduce(v.sum(axis=0)), comm.allreduce(np.abs(v).sum())
        worst = max(worst, np.abs(total).max() / scale)
    if comm.rank == 0:
        print(f"np={comm.size}: momentum / sum |m v| {worst:.1e}, bodies here {sorted(owned)}")
    assert comm.size == 1 or len(owned) > 1
    assert worst < 1.0e-6


def _shapes(pos, ids, walls_of):
    """Spheres, boxes and tubes on a floor between four walls."""
    s = dem.Simulation(1024)
    s.initialize_shape("sphere", radius=0.5)
    s.add_shape("box", 0.35)
    s.add_shape("hollow_cylinder", radius=0.4, height=1.0, thickness=0.4)
    s.set_domain((0.0, 0.0, 0.0), (W, W, H))
    s.set_periodic(False, False, False)
    s.set_gravity((0.0, 0.0, -10.0))
    s.set_material_params(0.4, 0.0, 0.4)
    s.set_hertz_material(0, 2.0e5, 0.3)
    s.set_dt(2.0e-4)
    dem.build_wall_sdf(walls_of, ((0.0, 0.0, -1.0), (W, W, H)), resolution=(33, 33, 37)).add_to(
        s, restitution=0.3, friction=0.4)
    q = np.random.default_rng(3).normal(size=(64, 4))[ids]
    v = np.random.default_rng(4).normal(0.0, 0.5, (64, 3))[ids]
    s.set_positions(_f32(pos[ids].reshape(-1, 3)))
    s.set_shape_ids((ids % 3).astype(np.int32))
    s.set_quaternions(_f32((q / np.linalg.norm(q, axis=1)[:, None]).reshape(-1, 4)))
    s.set_velocities(_f32(v.reshape(-1, 3)))
    return s


def _nothing(s, k):
    pass


def _same_scales(s, k):
    s.set_scales(np.ones(s.num_particles, np.float32))


@skip_unless_mpi
def test_a_bed_of_shapes_is_that_of_one_rank():
    """64 bodies of three shapes settle, 700 steps in calls of 7. Between the calls: nothing, a boundary
    that moves to and fro, or set_scales with the scales they have (that gave NaN: it overwrote the
    scales of the ghosts). The numbering is that of the one-rank run, because a pair of shapes is not
    symmetric in it (docs/solver_details.md section 9)."""
    comm = MPI.COMM_WORLD
    ax = 2.3 + 1.15 * np.arange(4)
    pos = np.array([(x, y, 0.7 + 1.2 * k) for k in range(4) for y in ax for x in ax])

    def box(p):
        return np.minimum.reduce([p[:, 2], p[:, 0] - 1.5, W - 1.5 - p[:, 0], p[:, 1] - 1.5,
                                  W - 1.5 - p[:, 1]])

    one = _shapes(pos, np.arange(64), box)
    host = isinstance(one.get_positions_view(), np.ndarray)
    for _ in range(100):
        one.step_hertz(7)
    want = _gathered(MPI.COMM_SELF, one)
    for between in (_nothing, _move_the_boundary, _same_scales):
        s = _shapes(pos, np.array_split(np.arange(64), comm.size)[comm.rank], box)
        s.init_mpi(origin=(0.0, 0.0, 0.0), extent=(W, W, H), cells=(16, 16, 16),
                   periodic=(False, False, False))
        s.enable_mpi_step()
        s.step_hertz_mpi(0)  # numbers the bodies, before the first of them changes ranks
        s.rebalance()
        for k in range(100):
            s.step_hertz_mpi(7)
            between(s, k)
        got = _gathered(comm, s)
        assert np.isfinite(got).all() and len(got) == 64
        gap = np.linalg.norm(got[:, None, :3] - want[None, :, :3], axis=2)
        nearest = gap.argmin(axis=1)
        diff = np.abs(got - want[nearest]).max()
        if comm.rank == 0:
            print(f"np={comm.size}, between calls {between.__name__}: against one rank {diff:.1e}")
        assert len(set(nearest)) == 64
        if host:
            assert diff < 1.0e-4


@skip_unless_mpi
def test_a_force_on_one_rank_is_refused_on_all():
    """A rank that raises alone leaves the others waiting for it."""
    comm = MPI.COMM_WORLD
    s = _scene(comm, np.array([[4.0 + 2.0 * a, 4.0 + 2.0 * b, 4.0]
                               for a in (-1, 1) for b in (-1, 1)]), walls=False)
    force = np.zeros((s.num_particles, 3), np.float32)
    if comm.rank == comm.size - 1:
        force[:1, 0] = 1.0
    s.set_external_forces(force)
    message = ""
    try:
        s.step_hertz_mpi(1)
    except RuntimeError as exc:
        message = str(exc)
    assert comm.allgather("external forces" in message) == [True] * comm.size
    s.clear_external_forces()
    s.step_hertz_mpi(1)


if __name__ == "__main__":
    script_main(test_short_calls_are_one_long_call, test_new_masses_reach_the_neighbour_ranks,
                test_a_boundary_moved_between_calls_keeps_the_momentum,
                test_a_bed_of_shapes_is_that_of_one_rank,
                test_a_force_on_one_rank_is_refused_on_all)
