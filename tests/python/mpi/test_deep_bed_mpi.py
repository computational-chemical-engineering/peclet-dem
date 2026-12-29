"""A deep bed under the distributed step stays up and stops flowing at every number of ranks
(docs/deep_beds.md; the single-rank cases are in tests/python/test_deep_bed.py).

A cross-rank contact is solved by one rank; both must agree on which contacts are closed. The
second case has periodic sides, so contacts also cross the box through images.

Run:  PYTHONPATH=<dem-build>:<core-python-build> mpirun -np 4 python tests/python/mpi/test_deep_bed_mpi.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _mpi_common import SKIP, script_main, skip_unless_mpi

if SKIP is None:
    from mpi4py import MPI
    from peclet import dem, halo
    from peclet.dem import build_wall_sdf

R, G, DT, PITCH, N, LAYERS = 0.5, 10.0, 0.01, 1.05, 6, 40


def _lattice(margin):
    k, j, i = np.meshgrid(np.arange(LAYERS), np.arange(N), np.arange(N), indexing="ij")
    pos = np.stack(
        [margin + PITCH * i, margin + PITCH * j, 0.55 + PITCH * k], -1
    ).reshape(-1, 3)
    return pos + np.random.default_rng(1).uniform(-0.02, 0.02, pos.shape)


def _walls(width, periodic):
    def sdf(p):
        faces = [p[:, 2]]
        if not periodic:
            faces += [p[:, 0], width - p[:, 0], p[:, 1], width - p[:, 1]]
        return np.minimum.reduce(faces)

    return sdf


def _deepest_overlap(pos, width, periodic):
    """Direct sum over all pairs, with the minimum image along the periodic sides."""
    worst = 0.0
    for a in range(len(pos)):
        d = pos[a + 1 :] - pos[a]
        if periodic:
            d[:, :2] -= width * np.round(d[:, :2] / width)
        if len(d):
            worst = max(worst, 1.0 - np.sqrt((d**2).sum(1).min()))
    return worst


def _mean_speed(s, comm):
    vel = np.concatenate(comm.allgather(np.asarray(s.get_velocities())))
    return np.linalg.norm(vel, axis=1).mean()


def _rest_speed(s, comm):
    """The mean speed, averaged over 41 moments in two time units, as in test_deep_bed.py."""
    speeds = [_mean_speed(s, comm)]
    for _ in range(40):
        s.step_mpi(5)
        speeds.append(_mean_speed(s, comm))
    return np.mean(speeds)


def _run(periodic):
    comm = MPI.COMM_WORLD
    width = PITCH * N + (0.0 if periodic else 1.0)
    pos = _lattice(0.5 * PITCH if periodic else 0.55)
    lo, extent = (0.0, 0.0, -1.0), (width, width, 45.0)
    hi = tuple(a + b for a, b in zip(lo, extent))
    cells, wrap = (4, 4, 24), (periodic, periodic, False)
    mig = halo.ParticleMigrator(origin=lo, extent=extent, cells=cells, periodic=wrap)
    mine = np.array([mig.owner_of(tuple(x)) for x in pos]) == comm.rank
    s = dem.Simulation(20 * len(pos))
    s.initialize_shape("sphere", radius=R)
    s.set_domain(lo, hi)
    s.set_periodic(False, False, False)  # the halo supplies the images
    build_wall_sdf(_walls(width, periodic), (lo, hi), resolution=(32, 32, 96)).add_to(
        s, restitution=0.2, friction=0.3
    )
    s.set_gravity((0.0, 0.0, -G))
    s.set_material_params(0.5, 0.0, 0.3)
    s.set_solver_iterations(12, 8)
    s.set_dt(DT)
    s.set_positions(pos[mine].astype(np.float32))
    s.set_velocities(np.zeros((int(mine.sum()), 3), np.float32))
    s.init_mpi(origin=lo, extent=extent, cells=cells, periodic=wrap)
    s.step_mpi(400)
    speed = _rest_speed(s, comm)
    pos = np.concatenate(comm.allgather(np.asarray(s.get_positions())[:, :3]))
    overlap = _deepest_overlap(pos, width, periodic)
    height = np.quantile(pos[:, 2], 0.95)
    if comm.rank == 0:
        print(
            f"np={comm.size} periodic={periodic}: {len(pos)} grains, deepest overlap "
            f"{overlap:.4f}, mean speed {speed:.4f}, height {height:.3f}",
            flush=True,
        )
    assert len(pos) == N * N * LAYERS
    assert overlap < 0.01
    assert speed < G * DT
    # 25.2, and 30.3 in the narrower periodic box: packing fraction 0.6
    assert 23.0 < height < (31.0 if periodic else 26.0)


@skip_unless_mpi
def test_deep_bed_in_a_box():
    _run(periodic=False)


@skip_unless_mpi
def test_deep_bed_with_periodic_sides():
    _run(periodic=True)


if __name__ == "__main__":
    script_main(test_deep_bed_in_a_box, test_deep_bed_with_periodic_sides)
