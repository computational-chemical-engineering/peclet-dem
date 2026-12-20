"""The refined impulsive contact point is NOT used for a multi-patch manifold
(docs/impulse_contact_point.md §7 F1, src/contact_point.hpp `patchSpreadBound`).

A grid-SDF ring (torus R 0.5, r 0.15) lands almost flat (0.01 deg tilt) on a plane at g = 0,
impulsive newton + coloured GS, e = 0.5. Its active shell points lie all around the rim, the
centroid sits in the hole, and the refinement alone would end on one rim point and fire the full
impulse there (spurious tilt spin: vz 0.408, |w| 1.58 before the guard). The guard rejects the
manifold on its tangential extent, so both impact substeps keep the centroid (counted as kept) and
the rebound is the centroid result of bf8bdc4 (vz 0.705435, |w| 1.02357, bitwise there in
serial, at 1 and at 8 threads).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from peclet import dem
from peclet.dem import build_particle

R0, R1 = 0.5, 0.15


def ring_sdf(p):
    return np.hypot(np.hypot(p[:, 0], p[:, 1]) - R0, p[:, 2]) - R1


def test_ring_landing_flat_keeps_the_centroid():
    b = 1.15 * np.array([R0 + R1, R0 + R1, R1])
    sh = build_particle(ring_sdf, (tuple(-b), tuple(b)), resolution=64, density=1.0,
                        target_shell_points=1600)
    s = dem.Simulation(1)
    s.set_sdf_shape(np.asfortranarray(sh.grid, dtype=np.float32), tuple(float(v) for v in sh.origin),
                    tuple(float(v) for v in sh.spacing),
                    np.ascontiguousarray(sh.shell, dtype=np.float32),
                    tuple(float(v) for v in sh.inv_inertia_unit), float(sh.bounding_radius))
    s.set_domain((-4.0,) * 3, (4.0,) * 3)
    s.set_periodic(False, False, False)
    s.add_plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    q = Rotation.from_euler("zx", [17.0, 0.01], degrees=True).as_quat()
    low = Rotation.from_quat(q).apply(np.asarray(sh.shell))[:, 2].min()
    s.set_positions(np.array([[0.0, 0.0, -low + 0.02, 1.0]], np.float32))
    s.set_quaternions(np.array([q], np.float32))
    s.set_inv_mass(np.array([1.0], np.float32))
    s.set_velocities(np.array([[0.0, 0.0, -1.5]], np.float32))
    s.set_gravity((0.0, 0.0, 0.0))
    s.set_material_params(0.5, 0.0, 0.0)
    s.set_dt(1e-3 / 8)
    s.set_solver_iterations(10, 50)
    s.set_sleeping(False)
    refined = kept = 0
    for _ in range(200):
        s.step(1)
        d = s.diagnostics.split_stats()
        refined += d["contact_points_refined"]
        kept += d["contact_points_kept"]
    vz = float(np.asarray(s.get_velocities())[0, 2])
    w = float(np.linalg.norm(np.asarray(s.get_angular_velocities())[0]))
    print(f"[ring] refined {refined} kept {kept}  vz {vz:.6f}  |w| {w:.5f}")
    assert refined == 0 and kept == 2, "the multi-patch ring manifold must keep its centroid"
    assert abs(vz - 0.705435) < 1e-4 and abs(w - 1.02357) < 1e-4, "not the centroid rebound"
