"""The refined impulsive contact point under the distributed step (docs/impulse_contact_point.md
§7 F2d): two grid-SDF ellipsoids (1, 0.6, 0.45) in an oblique g = 0 newton + coloured-GS
collision across the rank split (x = 0), serial step() on rank 0 vs step_mpi.

The refinement runs per manifold on the rank that owns it, against the predicted pose the narrow
phase detected with, so the distributed run must refine the same manifolds and, on a deterministic
backend (one OpenMP thread, no GPU), end bit for bit on the serial state (measured: np = 1 and 2,
1 refined manifold, max |state - serial| = 0).

Run:  PYTHONPATH=<dem-build>:<core-python-build> mpirun -np 2 python tests/python/mpi/test_contact_point_mpi.py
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
    from peclet.dem import build_particle
    from scipy.spatial.transform import Rotation

AXES = np.array([1.0, 0.6, 0.45])
P = np.array([[-1.25, 0.15, 0.1], [1.25, -0.15, -0.1]])
EULER = [[20, 35, 10], [-15, 50, 30]]
V = np.array([[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]])
NST, DT = 400, 1e-3


def ellipsoid_sdf(p):
    """First-order distance (f - 1) / |grad f|, f = sum (x_i / a_i)^2: exact zero level set."""
    a2 = AXES**2
    f = (p**2 / a2).sum(axis=1)
    g = 2.0 * np.sqrt(((p / a2) ** 2).sum(axis=1)) + 1e-30
    return (f - 1.0) / g


def make(sh, idx):
    q = Rotation.from_euler("xyz", EULER, degrees=True).as_quat()
    s = dem.Simulation(16)
    s.set_sdf_shape(np.asfortranarray(sh.grid, dtype=np.float32), tuple(float(v) for v in sh.origin),
                    tuple(float(v) for v in sh.spacing),
                    np.ascontiguousarray(sh.shell, dtype=np.float32),
                    tuple(float(v) for v in sh.inv_inertia_unit), float(sh.bounding_radius))
    s.set_domain((-4.0, -4.0, -4.0), (4.0, 4.0, 4.0))
    s.set_periodic(False, False, False)
    s.set_positions(np.hstack([P[idx], np.ones((len(idx), 1))]).astype(np.float32))
    s.set_quaternions(q[idx].astype(np.float32))
    s.set_velocities(V[idx].astype(np.float32))
    s.set_gravity((0.0, 0.0, 0.0))
    s.set_material_params(0.5, 0.0, 0.0)
    s.set_dt(DT)
    s.set_solver_iterations(10, 50)
    s.set_sleeping(False)
    return s


def state(s, n):
    return np.hstack([np.asarray(s.get_positions())[:n, :3], np.asarray(s.get_velocities())[:n, :3],
                      np.asarray(s.get_angular_velocities())[:n, :3]]).astype(np.float64)


@skip_unless_mpi
def test_refined_contact_point_matches_serial():
    comm = MPI.COMM_WORLD
    b = 1.15 * AXES
    sh = build_particle(ellipsoid_sdf, (tuple(-b), tuple(b)), resolution=64, density=1.0,
                        target_shell_points=1600)
    ref, refined = None, 0
    if comm.rank == 0:
        r = make(sh, [0, 1])
        for _ in range(NST):
            r.step(1)
            refined += r.diagnostics.split_stats()["contact_points_refined"]
        ref = state(r, 2)
    mine = [0, 1] if comm.size == 1 else [comm.rank] if comm.rank < 2 else []
    s = make(sh, mine)
    s.init_mpi(origin=(-4.0, -4.0, -4.0), extent=(8.0, 8.0, 8.0), cells=(16, 16, 16),
               periodic=(False, False, False))
    s.enable_mpi_step(0.0)
    refined_mpi = 0
    for _ in range(NST):
        s.step_mpi(1)
        refined_mpi += s.diagnostics.split_stats()["contact_points_refined"]
    allst = comm.gather(state(s, s.num_particles), root=0)
    tot = comm.reduce(refined_mpi, op=MPI.SUM, root=0)
    if comm.rank == 0:
        D = np.vstack(allst)
        D = D[np.argsort(D[:, 0])]  # body 0 ends at the smaller x
        R = ref[np.argsort(ref[:, 0])]
        err = float(np.abs(D - R).max())
        print(f"np={comm.size}: refined manifolds serial {refined}, distributed {tot}; "
              f"max|state - serial| = {err:.3e}; |w0| {np.linalg.norm(R[0, 6:9]):.4f}")
        assert refined >= 1 and tot == refined, "the distributed step must refine the same manifolds"
        assert np.linalg.norm(R[0, 6:9]) > 0.1, "an oblique impact must spin the bodies"
        deterministic = (os.environ.get("OMP_NUM_THREADS") == "1"
                         and not any(k in dem.execution_space for k in ("Cuda", "HIP")))
        assert err == 0.0 if deterministic else err < 1e-4


if __name__ == "__main__":
    script_main(test_refined_contact_point_matches_serial)
