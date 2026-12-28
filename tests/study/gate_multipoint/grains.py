"""Shapes, boxes and geometric read-outs shared by the drivers of this study (see README.md).

Units: grain size d = 1, gravity g = 1, grain mass 1. A cube has edge d, a cylinder diameter d and
height d, a trilobe circumscribed diameter d and length 2 d, a sphere diameter d. For d = 3 mm the
unit of velocity is 0.1716 m/s, the unit of time 17.5 ms, and DT = 0.003 is 52 microseconds.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DT = 0.003
THR = 8.0 * DT  # the ballistic threshold speed, 8 g dt
V5 = 5.0 / np.sqrt(9.81 * 3e-3)  # 5 m/s for d = 3 mm
MU, E = 0.4, 0.2
ITERS = (12, 8)  # position, velocity iterations: the ones of the stacking examples

LOBE_R, LOBE_C, TRI_L = 0.27, 0.23, 2.0  # lobe radius, lobe-axis distance from the centre, length
LOBES = np.array([(LOBE_C * np.sin(a), LOBE_C * np.cos(a)) for a in 2 * np.pi * np.arange(3) / 3])


def cylinder_sdf(p, r, h):
    """Exact signed distance of a solid cylinder about the y axis, radius r, half height h."""
    a = np.hypot(p[..., 0], p[..., 2]) - r
    b = np.abs(p[..., 1]) - h
    return np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0))


def sdf(shape, p):
    if shape == "sphere":
        return np.linalg.norm(p, axis=-1) - 0.5
    if shape == "cube":
        q = np.abs(p) - 0.5
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
    if shape == "cylinder":
        return cylinder_sdf(p, 0.5, 0.5)
    return np.min([cylinder_sdf(p - np.array([x, 0, z]), LOBE_R, 0.5 * TRI_L) for x, z in LOBES], 0)


def shell(shape, h=0.25):
    """Surface points at a spacing of about h: rims, caps and sides on a regular pattern."""
    if shape == "sphere":
        k = np.arange(300) + 0.5
        t, c = np.pi * (1 + 5**0.5) * k, 1 - 2 * k / 300
        s = np.sqrt(1 - c * c)
        return 0.5 * np.c_[s * np.cos(t), s * np.sin(t), c]
    if shape == "cube":
        g = np.linspace(-0.5, 0.5, int(round(1 / h)) + 1)
        P = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
        return P[np.abs(P).max(1) > 0.499]
    r, half = (0.5, 0.5) if shape == "cylinder" else (LOBE_R, 0.5 * TRI_L)
    axes = [(0.0, 0.0)] if shape == "cylinder" else LOBES
    ys = np.linspace(-half, half, int(round(2 * half / h)) + 1)
    out = []
    for x, z in axes:
        for rr in np.arange(r, -1e-9, -h):
            n = max(1, int(np.ceil(2 * np.pi * rr / h - 1e-9)))
            a = 2 * np.pi * np.arange(n) / n
            for y in ys if rr == r else ys[[0, -1]]:
                out.append(np.c_[x + rr * np.cos(a), np.full(n, y), z + rr * np.sin(a)])
    P = np.concatenate(out)
    return P[sdf(shape, P) > -1e-6]  # drop points inside another lobe


def bounding(shape):
    return {"sphere": 0.5, "cube": 0.75**0.5, "cylinder": 0.5**0.5,
            "trilobe": float(np.hypot(0.5, 0.5 * TRI_L))}[shape]


def inv_inertia(shape):
    """Unit-mass principal inverse inertia (body axes; y = the axis of the cylinder shapes)."""
    if shape == "sphere":
        return (10.0,) * 3
    if shape == "cube":
        return (6.0,) * 3
    if shape == "cylinder":
        a, b = 0.125, 0.0625 + 1 / 12
        return (1 / b, 1 / a, 1 / b)
    g = np.linspace(-0.5, 0.5, 1001)  # section moments of the three-lobe area
    X, Z = np.meshgrid(g, g)
    inside = np.min([np.hypot(X - x, Z - z) for x, z in LOBES], 0) < LOBE_R
    sx, sz, ll = (X[inside] ** 2).mean(), (Z[inside] ** 2).mean(), TRI_L**2 / 12
    return (1 / (sz + ll), 1 / (sx + sz), 1 / (sx + ll))


def register(sim, shape):
    """Register `shape` and return its index: built-in sphere and box, else an exact CSG tree."""
    if shape in ("sphere", "cube"):
        sim.initialize_shape({"sphere": "sphere", "cube": "box"}[shape], radius=0.5)
        return 0
    from peclet import geom

    b = geom.SceneBuilder()
    if shape == "cylinder":
        root = b.add_leaf("cone", [0.5, 0.5, 0.5])  # equal radii: a solid cylinder about y
    else:
        lobes = [b.add_leaf("cone", [LOBE_R, LOBE_R, 0.5 * TRI_L], translation=[x, 0.0, z])
                 for x, z in LOBES]
        root = b.add_union(b.add_union(lobes[0], lobes[1]), lobes[2])
    ni, nr = b.encode()[:2]
    return sim.add_scene_shape(ni, nr, root, np.ascontiguousarray(shell(shape), np.float32),
                               inv_inertia(shape), bounding(shape))


def make_sim(shape, box, pos, quat, vel=None, omega=None, mode="onesided", floor=True,
             sleeping=False, periodic=False):
    """A simulation of `shape` in the box [0, box[0]] x [0, box[1]] x [0, ...) with plane walls.

    `periodic`: the two horizontal axes are periodic instead of walled."""
    from peclet import dem

    n = len(pos)
    s = dem.Simulation(n)
    shape_id = register(s, shape)
    m = 0.0 if periodic else 1.0
    s.set_domain((-m, -m, -1.0), (box[0] + m, box[1] + m, box[2]))
    s.set_periodic(periodic, periodic, False)
    if floor:
        s.add_plane((0, 0, 0), (0, 0, 1))
    for axis in () if periodic else (0, 1):
        e = np.eye(3)[axis]
        s.add_plane((0, 0, 0), tuple(e))
        s.add_plane(tuple(box[axis] * e), tuple(-e))
    s.set_gravity((0.0, 0.0, -1.0))
    s.set_material_params(E, 0.0, MU)
    s.set_solver_iterations(*ITERS)
    s.set_dt(DT)
    s.set_sleeping(sleeping)
    s.set_stabilization(mode)

    def f4(a):
        return np.ascontiguousarray(a, np.float32)

    s.set_positions(f4(pos))
    s.set_shape_ids(np.full(n, shape_id, np.int32))
    s.set_quaternions(f4(quat))
    s.set_inv_inertia(f4(np.tile(inv_inertia(shape), (n, 1))))
    s.set_velocities(f4(np.zeros((n, 3)) if vel is None else vel))
    s.set_angular_velocities(f4(np.zeros((n, 3)) if omega is None else omega))
    return s


def state(s):
    """pos, quat, vel, omega (world frame) as float64 arrays."""
    return [np.array(a, np.float64) for a in (s.get_positions(), s.get_quaternions(),
                                              s.get_velocities(), s.get_angular_velocities())]


def kinetic_energy(shape, quat, vel, omega):
    """Kinetic energy per grain in units of m g d, rotation included."""
    wb = Rotation.from_quat(quat).inv().apply(omega)
    return float((0.5 * (vel**2).sum(1) + 0.5 * (wb**2 / np.array(inv_inertia(shape))).sum(1))
                 .mean())


def overlaps(shape, pos, quat, box, h=0.125, floor=True):
    """(pair overlaps, wall overlaps): the deepest penetration of each touching pair / grain-wall.

    Independent of the solver's own contact points: the surface points, twice as dense as the
    collision shell, of each grain against the exact signed distance of the other, both ways.
    """
    R = Rotation.from_quat(quat).as_matrix()
    pts = shell(shape, h)
    W = np.einsum("nij,kj->nki", R, pts) + pos[:, None]
    pairs = cKDTree(pos).query_pairs(2 * bounding(shape), output_type="ndarray")
    depth = np.zeros(len(pairs))
    if shape == "sphere":
        depth = 1.0 - np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    else:
        for a, b in (pairs.T, pairs.T[::-1]):
            local = np.einsum("nji,nkj->nki", R[b], W[a] - pos[b][:, None])
            depth = np.maximum(depth, -sdf(shape, local).min(1))
    lo, hi = W.min(1), W.max(1)
    wall = np.concatenate([-lo[:, 0], -lo[:, 1], hi[:, 0] - box[0], hi[:, 1] - box[1]]
                          + ([-lo[:, 2]] if floor else []))
    return depth[depth > 0], np.maximum(wall, 0)


def loose_lattice(shape, n, width, seed, gap=0.1):
    """n grains with random orientations on a jittered lattice that cannot overlap."""
    r = np.random.default_rng(seed)
    a = 2 * bounding(shape) + gap
    k = int(width // a)
    ijk = np.array([(i, j, l) for l in range(n // k**2 + 1) for j in range(k) for i in range(k)])
    step = np.array([width / k, width / k, a])
    pos = (ijk[:n] + 0.5) * step + r.uniform(-0.45 * gap, 0.45 * gap, (n, 3))
    return pos, Rotation.random(n, random_state=np.random.RandomState(seed)).as_quat()
