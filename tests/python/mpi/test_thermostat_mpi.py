"""The thermostat of the distributed step sees the whole system (mpirun -np 1, 2, 4).

It relaxes the kinetic temperature of all grains to the target and is deterministic. Grains that
never touch therefore end at the same temperature, and with the same velocities, on any number of
ranks. The temperature alone does not show a thermostat that works per rank: the relaxation is
linear in it, so the mean over the ranks comes out right while each rank goes to the target on its
own. The velocity of every grain does.
"""
import numpy as np
from _mpi_common import SKIP, script_main, skip_unless_mpi

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem, halo

R, DT, STEPS = 0.5, 0.01, 100
TARGET, TAU = 1.0e-3, 0.5


def _two():
    pos = np.array([[2.0, 3.0, 3.0], [10.0, 9.0, 9.0]])
    vel = np.array([[0.09, 0.0, 0.0], [0.0, 0.01, 0.0]])
    return pos, vel, np.array([[0.0, 0.0, 0.2], [0.05, 0.0, 0.0]])


def _thousand():
    """A 10 x 10 x 10 lattice with gaps of 0.2, faster on the left; nothing travels 0.1."""
    ax = 0.6 + 1.2 * np.arange(10)
    pos = np.array([(x, y, z) for x in ax for y in ax for z in ax])
    rng = np.random.RandomState(7)
    scale = np.where(pos[:, :1] < 6.0, 0.03, 0.01)
    return pos, scale * rng.uniform(-1.0, 1.0, pos.shape), rng.uniform(-0.1, 0.1, pos.shape)


def _simulation(pos, vel, spin, capacity):
    s = dem.Simulation(capacity)
    s.set_domain((0.0, 0.0, 0.0), (12.0, 12.0, 12.0))
    s.set_periodic(False, False, False)
    s.initialize_shape("sphere", radius=R)
    s.set_solver_iterations(4, 4)
    s.set_thermostat(TARGET, TAU)
    s.set_dt(DT)
    s.set_positions(pos.astype(np.float32).reshape(-1, 3))
    s.set_velocities(vel.astype(np.float32).reshape(-1, 3))
    s.set_angular_velocities(spin.astype(np.float32).reshape(-1, 3))
    return s


def _grains(comm, s):
    """Position, velocity and spin of every grain of all ranks, in the order of the positions."""
    n = s.num_particles
    rows = np.hstack([np.asarray(a, dtype=np.float64)[:n, :3] for a in (
        s.get_positions(), s.get_velocities(), s.get_angular_velocities())])
    rows = np.vstack(comm.allgather(rows))
    cell = np.floor(rows[:, :3] / 1.2).astype(int)
    return rows[np.lexsort(cell.T)]


def _temperatures(rows):
    """Translational and rotational temperature (unit masses, moment of inertia 0.4 R^2, kB = 1)."""
    return (rows[:, 3:6]**2).mean(), 0.4 * R**2 * (rows[:, 6:]**2).mean()


def _check(state):
    comm = MPI.COMM_WORLD
    pos, vel, spin = state
    serial = _simulation(pos, vel, spin, len(pos))
    serial.step(STEPS)
    want = _grains(MPI.COMM_SELF, serial)

    mig = halo.ParticleMigrator(origin=[0.0] * 3, extent=[12.0] * 3, cells=[16] * 3,
                                periodic=[False] * 3)
    mine = [i for i, p in enumerate(pos) if mig.owner_of(tuple(p)) == comm.rank]
    s = _simulation(pos[mine], vel[mine], spin[mine], 2 * len(pos) + 64)
    s.init_mpi(origin=(0.0,) * 3, extent=(12.0,) * 3, cells=(16,) * 3, periodic=(False,) * 3)
    s.enable_mpi_step()
    s.step_mpi(STEPS)
    got = _grains(comm, s)
    temp, temp1 = _temperatures(got), _temperatures(want)
    dv, dw = (np.abs(got[:, c] - want[:, c]).max() / np.abs(want[:, c]).max()
              for c in (slice(3, 6), slice(6, 9)))
    if comm.rank == 0:
        print(f"np={comm.size}, {len(pos)} grains: T {temp[0]:.6e} / {temp[1]:.6e}, one rank "
              f"{temp1[0]:.6e} / {temp1[1]:.6e}; largest velocity difference {dv:.1e}, spin {dw:.1e}")
    assert np.allclose(temp, temp1, rtol=1e-6, atol=0.0)
    assert dv <= 1e-6 and dw <= 1e-6


@skip_unless_mpi
def test_two_grains_on_different_ranks():
    _check(_two())


@skip_unless_mpi
def test_thousand_grains():
    _check(_thousand())


if __name__ == "__main__":
    script_main(test_two_grains_on_different_ranks, test_thousand_grains)
