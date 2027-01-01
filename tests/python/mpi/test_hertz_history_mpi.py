"""What the distributed steps keep of a contact moves with the bodies to another rank (np 1, 2, 4).

The tangential spring and, for bodies with a point shell, the stiffness of the contact patch belong
to the contact. A pair that changes ranks in the middle of a collision ends as it does on one rank.
`step_mpi` keeps the pairs of the last step with their impulses, also where the impulse is zero. A
body may have any number of contacts: 14 of them came along, whichever body moved, and the others
lost what they had kept.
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


R, SMALL, NUM_SMALL = 1.5, 0.3, 24
LOW, HIGH = slice(0, 8), slice(24, 32)


def _around_a_large_one(comm, side, gap):
    """A large sphere at one side of x = 8 and 24 small ones that touch it on the other (`side`).
    The large one is on the first rank for side = 1, on another one for side = -1."""
    k = np.arange(NUM_SMALL) + 0.5
    nx = side * (1.0 - k / NUM_SMALL * 0.5)
    phi, rho = np.pi * (1.0 + 5.0**0.5) * k, np.sqrt(1.0 - nx**2)
    n = np.column_stack([nx, rho * np.cos(phi), rho * np.sin(phi)])
    center = np.array([8.0 - 0.05 * side, 4.1, 4.1])
    pos = np.vstack([center, center + n * (R + SMALL + gap)])
    radius = np.r_[R, np.full(NUM_SMALL, SMALL)]
    mine = (np.flatnonzero((pos[:, 0] < 8.0) == (comm.rank == 0)) if comm.size > 1
            else np.arange(len(pos)))
    return pos, n, radius, mine if comm.rank < 2 else mine[:0]


def _spheres(pos, vel, spin, radius, inv_mass, restitution=0.5):
    s = dem.Simulation(512)
    s.initialize_shape("sphere", radius=1.0)
    s.set_domain((0.0, 0.0, 0.0), BOX)
    s.set_periodic(False, False, False)
    s.set_material_params(restitution, 0.0, 0.5)
    s.set_positions(_f32(pos).reshape(-1, 3))
    s.set_scales(_f32(radius))
    s.set_velocities(_f32(vel).reshape(-1, 3))
    s.set_angular_velocities(_f32(spin).reshape(-1, 3))
    s.set_inv_mass(_f32(inv_mass))
    inertia = np.repeat(inv_mass / (0.4 * radius**2), 3)
    s.set_inv_inertia(_f32(inertia).reshape(-1, 3))
    return s


def _over_ranks(s):
    s.init_mpi(origin=(0.0,) * 3, extent=BOX, cells=(32, 16, 16), periodic=(False,) * 3)
    s.enable_mpi_step()
    _blocks(s)
    return s


def _blocks(s, heavy=slice(0, 0)):
    """Migrate to equal blocks (once there, no body moves), or towards the `heavy` quarter in x."""
    weights = np.ones((16, 16, 32), np.float32)  # z, y, x
    weights[:, :, heavy] = 4.0
    s.migrate_to_weights(weights.ravel())


def _momentum(rows, mass):
    return (mass[:, None] * rows[:, 3:6]).sum(axis=0)


@skip_unless_mpi
def test_a_large_body_keeps_every_spring():
    """24 small spheres hit a large spinning one, with friction. After a migration the large one had
    lost the springs of 10 of them, which had kept theirs: the velocities were off by 0.08, and the
    momentum by 3e-2 of the sum of |m v|."""
    comm = MPI.COMM_WORLD
    pos, n, radius, mine = _around_a_large_one(comm, -1.0, -1.0e-4)
    mass = 4.0 / 3.0 * np.pi * radius**3
    vel, spin = np.vstack([np.zeros(3), -n]), np.zeros_like(pos)
    spin[0] = (0.3, 0.6, 0.4)
    for shifted in (False, True):
        one = _spheres(pos, vel, spin, radius, 1.0 / mass)
        s = _over_ranks(_spheres(*(a[mine] for a in (pos, vel, spin, radius, 1.0 / mass))))
        for sim in (one, s):
            sim.set_hertz_material(0, 1.0e4, 0.3)
            sim.set_dt(DT)
        off = drift = 0.0
        owners = set()  # of the large one
        for k in range(12):
            one.step_hertz(50)
            s.step_hertz_mpi(50)
            want, got = _state(one), np.vstack(comm.allgather(_state(s)))
            got = got[[np.argmin(np.linalg.norm(got[:, :3] - w[:3], axis=1)) for w in want]]
            off = max(off, np.abs(got[:, 3:9] - want[:, 3:9]).max())
            lost = np.abs(_momentum(got, mass) - _momentum(np.hstack([pos, vel]), mass)).max()
            drift = max(drift, lost / np.abs(mass[:, None] * vel).sum())
            _blocks(s, (LOW, HIGH)[k % 2] if shifted else slice(0, 0))
            here = np.asarray(s.get_scales()).max(initial=0.0) == np.float32(R)
            owners.add(comm.allgather(bool(here)).index(True))
        assert np.abs(want[0, 6:9] - spin[0]).max() > 0.01, "the small ones must turn the large one"
        assert comm.size == 1 or len(owners) == (2 if shifted else 1)
        if comm.rank == 0:
            print(f"np={comm.size}, bodies change ranks {shifted}: velocity and spin against one "
                  f"rank {off:.1e}, momentum {drift:.1e}")
        assert off < 1.0e-4 and drift < 2.0e-6


@skip_unless_mpi
def test_a_migration_that_moves_no_body_changes_no_step():
    """24 small spheres rest on a large fixed one. The rank of the large one solves the contacts and
    started 10 of them from zero after every migration: speeds up to 0.1 off."""
    comm = MPI.COMM_WORLD
    pos, _, radius, mine = _around_a_large_one(comm, 1.0, 2.0e-3)
    inv_mass = 1.0 / (4.0 / 3.0 * np.pi * radius**3)
    inv_mass[0] = 0.0
    still = np.zeros_like(pos)
    runs = [_over_ranks(_spheres(*(a[mine] for a in (pos, still, still, radius, inv_mass)), 0.0))
            for _ in range(2)]
    for s in runs:
        s.set_gravity((-10.0, 0.0, 0.0))
        s.set_solver_iterations(2, 2)
        s.set_dt(2.0e-3)
    off = 0.0
    for _ in range(16):
        for s in runs:
            s.step_mpi(3)
        a, b = (_state(s) for s in runs)
        off = max(off, np.abs(a - b).max(initial=0.0))
        _blocks(runs[1])
    off = comm.allreduce(off, MPI.MAX)
    if comm.rank == 0:
        print(f"np={comm.size}: with against without migrations {off:.1e}")
    assert off < 1.0e-5


def _bed_between_walls(comm, pos, box):
    mine = slice(comm.rank, None, comm.size)
    ones = np.ones(len(pos))
    still = np.zeros_like(pos)
    s = dem.Simulation(4000)
    s.initialize_shape("sphere", radius=0.5)
    s.set_domain((0.0, 0.0, 0.0), box)
    s.set_periodic(False, False, False)
    for axis in range(3):
        for face, side in ((0.0, 1.0), (box[axis], -1.0)):
            s.add_plane(tuple(face * np.eye(3)[axis]), tuple(side * np.eye(3)[axis]))
    s.set_gravity((0.0, 0.0, -10.0))
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_solver_iterations(8, 8)
    s.set_sleeping(False)
    s.set_dt(5.0e-3)
    s.set_positions(_f32(pos[mine]))
    s.set_velocities(_f32(still[mine]))
    s.set_inv_mass(_f32(ones[mine]))
    s.init_mpi(origin=(0.0,) * 3, extent=box, cells=(32, 32, 32), periodic=(False,) * 3)
    s.enable_mpi_step()
    s.migrate_to_weights(np.ones(32**3, np.float32))
    return s


@skip_unless_mpi
def test_a_bed_between_walls_keeps_its_pairs():
    """A collapsing bed migrates onto the blocks it is in, every step, and is compared with one that
    does not. A pair whose last impulse was zero stayed behind and came back as a new contact: speeds
    0.15 off from step 45 on. From the first step that gives a body to another rank in only one of
    the two beds on, the order of the contacts differs, so the comparison ends there. On a device two
    equal runs differ already, by the order in which the threads add contacts: nothing to compare."""
    comm = MPI.COMM_WORLD
    if any(k in dem.execution_space for k in ("Cuda", "HIP")):
        return
    k, j, i = np.meshgrid(np.arange(6), np.arange(8), np.arange(8), indexing="ij")
    pos = np.stack([i, j, k], -1).reshape(-1, 3) * 1.05 + (0.68, 0.68, 0.6)
    pos += np.random.default_rng(3).uniform(-0.02, 0.02, pos.shape)
    runs = [_bed_between_walls(comm, pos, (8.7, 8.7, 15.2)) for _ in range(2)]
    same, off = 0, 0.0
    for _ in range(120):
        for s in runs:
            s.step_mpi(1)
        a, b = (_state(s) for s in runs)
        if comm.allreduce(len(a) != len(b), MPI.LOR):
            break
        same += 1
        off = max(off, comm.allreduce(np.abs(a - b).max(initial=0.0), MPI.MAX))
        runs[1].migrate_to_weights(np.ones(32**3, np.float32))
    speed = comm.allreduce(np.abs(a[:, 3:6]).max(initial=0.0), MPI.MAX)
    if comm.rank == 0:
        print(f"np={comm.size}: {same} steps alike in ownership, difference {off:.1e}, speed "
              f"{speed:.1f}")
    assert same >= 80
    assert off == 0.0


if __name__ == "__main__":
    script_main(test_a_contact_that_changes_ranks, test_a_large_body_keeps_every_spring,
                test_a_migration_that_moves_no_body_changes_no_step,
                test_a_bed_between_walls_keeps_its_pairs)
