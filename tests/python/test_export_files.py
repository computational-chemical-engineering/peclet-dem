"""The files dem writes say what the simulation holds.

Each file is read back with a plain XML / text parser (nothing of peclet.dem) and compared with the
analytic geometry:

1. export_sdf: the value at every node of the VTI, at the coordinates the VTI itself states, is the
   signed distance there.
2. get_sdf_grid / export_sdf draw every shape kind, boxes included.
3. The far field, outside the band around the grains, does not depend on the voxels being cubes.
4. write_vtp / export_lammps on a mixture: every grain's radius is its own shape's bounding radius
   times its scale, its shape is named, and the dump's boundary flags are per axis.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from peclet import dem

LO = np.array([-1.3, 2.7, 10.1])
EXTENT = np.array([4.0, 6.0, 5.0])
# (shape type, constructor arguments, bounding radius): two spheres, a tube, a box.
SHAPES = [
    ("sphere", dict(radius=0.5), 0.5),
    ("sphere", dict(radius=0.2), 0.2),
    ("hollow_cylinder", dict(radius=0.4, height=1.0, thickness=0.1), np.hypot(0.4, 0.5)),
    ("box", dict(radius=0.3), 0.3 * np.sqrt(3.0)),
]


def _bed(shapes, positions, ids=None, scales=None, global_scale=1.0, periodic=(False,) * 3):
    s = dem.Simulation(len(positions))
    s.set_domain(tuple(LO), tuple(LO + EXTENT))
    s.set_periodic(*periodic)
    s.set_global_scale(global_scale)
    s.initialize_shape(shapes[0][0], **shapes[0][1])
    for kind, args, _ in shapes[1:]:
        s.add_shape(kind, **args)
    s.set_positions(np.asarray(positions, np.float32))
    if ids is not None:
        s.set_shape_ids(np.asarray(ids, np.int32))
    if scales is not None:
        s.set_scales(np.asarray(scales, np.float32))
    return s


def _read_vti(path):
    """(coordinates (N, 3), values (N,)) of a point-data ImageData file, x fastest."""
    image = ET.parse(path).getroot().find("ImageData")
    ext = [int(v) for v in image.get("WholeExtent").split()]
    origin = np.array([float(v) for v in image.get("Origin").split()])
    spacing = np.array([float(v) for v in image.get("Spacing").split()])
    axes = [origin[d] + spacing[d] * np.arange(ext[2 * d], ext[2 * d + 1] + 1) for d in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    values = np.array(image.find("Piece/PointData/DataArray").text.split(), np.float64)
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()]), values


@pytest.mark.parametrize("resolution", [(24, 36, 30), (30, 40, 50), (64, 96, 80)])
def test_export_sdf_values_belong_to_the_coordinates_in_the_file(tmp_path, resolution):
    centers = LO + np.array([[0.9, 1.1, 1.2], [2.7, 3.2, 3.1], [1.4, 4.6, 1.6]])
    scales = np.array([1.0, 1.6, 1.2])
    s = _bed([SHAPES[0]], centers, scales=scales)
    path = tmp_path / "bed.vti"
    s.export_sdf(str(path), resolution)
    x, sdf = _read_vti(path)
    assert sdf.size == np.prod(resolution)
    d = np.min(np.linalg.norm(x[:, None, :] - centers, axis=2) - 0.5 * scales, axis=1)
    # Inside the grains and in the band around them the field is the exact distance; farther out
    # it is a numerical solution of the Eikonal equation and no reference for the coordinates.
    near = d < 0.05
    assert near.sum() > 100
    err = np.abs(sdf[near] - d[near]).max()
    print(f"{resolution}: {near.sum()} nodes, max error {err:.2e} (box {EXTENT.max():g})")
    assert err <= 1e-5 * EXTENT.max()


def test_get_sdf_grid_samples_cell_centres():
    res = (30, 40, 50)
    c, r = LO + 0.5 * EXTENT, 0.5
    g = np.asarray(_bed([SHAPES[0]], [c]).get_sdf_grid(res))
    axes = [LO[d] + (np.arange(res[d]) + 0.5) * EXTENT[d] / res[d] for d in range(3)]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    d = np.linalg.norm(x - c, axis=-1) - r
    assert np.abs(g - d)[d < 0.05].max() <= 1e-5 * EXTENT.max()


def test_get_sdf_grid_draws_a_box():
    """A bed of boxes came out as the constant 100: the splat had no branch for them."""
    c, half = LO + 0.5 * EXTENT, 0.3
    res = (40, 60, 50)
    g = np.asarray(_bed([SHAPES[3]], [c]).get_sdf_grid(res))
    axes = [LO[d] + (np.arange(res[d]) + 0.5) * EXTENT[d] / res[d] for d in range(3)]
    q = np.abs(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) - c) - half
    d = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    assert g.min() < 0.0 < g.max() < 50.0, f"constant field? range {g.min()} .. {g.max()}"
    assert np.abs(g - d)[d < 0.05].max() <= 1e-5 * EXTENT.max()


def _far_field_error(resolution):
    """Largest error of get_sdf_grid for one sphere of radius 0.9 in a cube of side 12."""
    side, center, radius = 12.0, np.array([5.0, 6.3, 7.1]), 0.9
    s = dem.Simulation(1)
    s.set_domain((0.0, 0.0, 0.0), (side,) * 3)
    s.set_periodic(False, False, False)
    s.initialize_shape("sphere", radius=radius)
    s.set_positions(center.astype(np.float32).reshape(1, 3))
    grid = np.asarray(s.get_sdf_grid(resolution), dtype=np.float64)
    axes = [(np.arange(n) + 0.5) * side / n for n in resolution]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    exact = np.sqrt((x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2) - radius
    return np.abs(grid - exact).max()


@pytest.mark.parametrize("resolution", [(60, 120, 120), (120, 60, 60), (120, 80, 60),
                                        (60, 80, 120)], ids=str)
def test_far_field_with_unequal_voxels(resolution):
    """Voxels 2:1 and 1:1.5:2, coarsest side 0.2, against cubes of side 0.2."""
    cubes = _far_field_error((60, 60, 60))
    unequal = _far_field_error(resolution)
    print(f"{resolution}: {unequal:.4f}, cubes {cubes:.4f}")
    assert unequal <= 1.5 * cubes


def _mixture(**kw):
    n = 12
    rng = np.random.default_rng(3)
    positions = LO + 0.1 * EXTENT + 0.8 * EXTENT * rng.random((n, 3))
    ids = np.arange(n) % len(SHAPES)
    scales = rng.uniform(0.5, 1.5, n)
    radii = np.array([SHAPES[i][2] for i in ids]) * scales * 1.25
    return _bed(SHAPES, positions, ids, scales, global_scale=1.25, **kw), positions, ids, radii


def test_write_vtp_of_a_mixture(tmp_path):
    s, positions, ids, radii = _mixture()
    path = tmp_path / "bed.vtp"
    s.write_vtp(str(path))
    piece = ET.parse(path).getroot().find("PolyData/Piece")
    fields = {a.get("Name"): np.array(a.text.split(), np.float64)
              for a in piece.findall("PointData/DataArray")}
    np.testing.assert_allclose(fields["Radius"], radii, rtol=1e-5)
    assert np.array_equal(fields["ShapeId"], ids)
    x = np.array(piece.find("Points/DataArray").text.split(), np.float64).reshape(-1, 3)
    np.testing.assert_allclose(x, positions, rtol=1e-5)


def _read_dump(path):
    lines = path.read_text().splitlines()
    columns = lines[8].split()[2:]
    rows = np.array([row.split() for row in lines[9:]], np.float64)
    return lines[4], dict(zip(columns, rows.T))


def test_export_lammps_of_a_mixture(tmp_path):
    s, positions, ids, radii = _mixture()
    path = tmp_path / "bed.dump"
    s.export_lammps(str(path), 7)
    _, col = _read_dump(path)
    assert np.array_equal(col["id"], np.arange(len(ids)) + 1)
    assert np.array_equal(col["type"], ids + 1)  # a LAMMPS type counts from 1
    np.testing.assert_allclose(col["radius"], radii, atol=1e-6)
    np.testing.assert_allclose(np.column_stack([col[c] for c in "xyz"]), positions, atol=2e-6)


@pytest.mark.parametrize("periodic", [(False,) * 3, (True, False, False), (False, True, True),
                                      (True,) * 3])
def test_export_lammps_marks_each_axis(tmp_path, periodic):
    s = _mixture(periodic=periodic)[0]
    path = tmp_path / "bed.dump"
    s.export_lammps(str(path), 0)
    flags = " ".join("pp" if p else "ff" for p in periodic)
    assert _read_dump(path)[0] == f"ITEM: BOX BOUNDS {flags}"


def test_one_shape_with_different_scales(tmp_path):
    """Nothing to tell apart: every grain is shape 0 (type 1) with radius bound * scale."""
    scales = np.array([0.5, 1.0, 1.5])
    s = _bed([SHAPES[2]], LO + 0.25 * EXTENT * np.array([[1.0], [2.0], [3.0]]), scales=scales)
    s.export_lammps(str(tmp_path / "bed.dump"), 0)
    _, col = _read_dump(tmp_path / "bed.dump")
    assert np.array_equal(col["type"], np.ones(3))
    np.testing.assert_allclose(col["radius"], SHAPES[2][2] * scales, atol=1e-6)
