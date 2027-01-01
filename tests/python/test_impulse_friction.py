"""Friction at zero gravity: the friction of a collision belongs to its normal impulse.

Without gravity `step` fires one normal impulse J_n per approaching pair. The tangential impulse of the same pair is
the one that stops the sliding of the contact point, at most mu J_n. For spheres that is the textbook result for an
instantaneous impact, so every case below has an exact answer. Before the repair a separate pass took its bound from
every pair in the contact list, touching or not, in every iteration and without the restitution: the tangential impulse
of one collision was 0.64 to 5.9 times the right one, depending on the gap at the start of the step.

Each scene holds many independent impacts, far apart.
"""
import functools
import itertools
import warnings

import numpy as np
import pytest

from peclet import dem
from peclet.dem import build_particle, build_wall_sdf

R = 0.5
ZERO = (0.0, 0.0, 0.0)
MU, E = (0.05, 0.1, 0.3, 1.0), (0.0, 0.5, 0.9, 1.0)
ANGLES = (10, 30, 45, 60, 80)  # of the velocity with the normal, degrees


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, np.float32))


def _np(a):
    return np.asarray(a.get() if hasattr(a, "get") else a).astype(np.float64)


def _spheres(pos, vel, spin, radius, box, mu, e, dt, periodic=False):
    """Solid spheres of unit density; the largest radius is 0.5."""
    n, scale = len(pos), np.asarray(radius) / R
    s = dem.Simulation(n + 8)
    s.initialize_shape("sphere", radius=R)
    s.set_domain(ZERO, tuple(box))
    s.set_periodic(periodic, periodic, periodic)
    s.set_positions(_f32(pos))
    s.set_scales(_f32(scale))
    mass = 4.0 / 3.0 * np.pi * np.asarray(radius) ** 3
    s.set_inv_mass(_f32(1.0 / mass))
    s.set_inv_inertia(_f32(np.repeat(1.0 / (0.4 * mass * np.asarray(radius) ** 2)[:, None], 3, 1)))
    s.set_velocities(_f32(vel))
    s.set_angular_velocities(_f32(spin))
    s.set_material_params(e, 0.0, mu)
    s.set_gravity(ZERO)
    s.set_dt(dt)
    s.set_solver_iterations(8, 30)
    return s, mass


def _state(s, n):
    return _np(s.get_velocities()).reshape(-1, 3)[:n], _np(s.get_angular_velocities()).reshape(-1, 3)[:n]


def _impact(n, v, w_a, w_b, r_a, r_b, m_a, m_b, mu, e):
    """Impulse on the first body of an instantaneous impact: unit normal n from it to the second body, relative
    velocity v of the centers. Returns the normal and the tangential impulse vector."""
    inv = 1.0 / m_a + 1.0 / m_b
    dot = lambda a, b: np.sum(a * b, 1, keepdims=True)  # noqa: E731
    slip = v + np.cross(w_a, r_a * n) - np.cross(w_b, -r_b * n)
    vn = dot(slip, n)
    vt = slip - vn * n
    speed = np.linalg.norm(vt, axis=1, keepdims=True)
    size = np.minimum(speed / (3.5 * inv), mu * (1.0 + e) * vn / inv)
    return -(1.0 + e) * vn / inv * n, -size * vt / speed


def _report(what, got, want):
    """Largest error of a set of impulse vectors, each against its own size."""
    worst = (np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)).max()
    print(f"{what}: largest error {worst:.1e} of {len(got)} impacts")
    return worst


def _directions(rng, angles):
    """A random normal for each angle, and a unit velocity that makes this angle with it."""
    n = rng.normal(size=(len(angles), 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = np.cross(n, rng.normal(size=n.shape))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.radians(angles)[:, None]
    return n, np.cos(a) * n + np.sin(a) * t


@pytest.mark.parametrize("gap", [0.0005, 0.0015, 0.0045, 0.0095])
@pytest.mark.parametrize("mu", [0.1, 0.5])
def test_start_gap_does_not_matter(gap, mu):
    """Two spheres, sliding at 3 across a normal speed of 1, in the step of 1e-3: they come into the contact list up
    to ten steps before they touch. The normal is that of the moment they touch."""
    pos = np.array([[6.0 - gap, 4.0, 4.0], [7.0, 4.0, 4.0]])
    vel = np.array([[1.0, 3.0, 0.0], ZERO])
    s, mass = _spheres(pos, vel, np.zeros((2, 3)), [R, R], (16.0, 8.0, 8.0), mu, 0.5, 1e-3)
    s.step(40)
    v, w = _state(s, 2)
    d, u = pos[1] - pos[0], vel[0]
    b, c = d @ u, d @ d - 1.0
    t = (b - np.sqrt(b * b - (u @ u) * c)) / (u @ u)
    n = (d - u * t)[None]
    zero = np.zeros((1, 3))
    jn, jt = _impact(n, vel[:1], zero, zero, R, R, mass[0], mass[1], mu, 0.5)
    got = mass[0] * (v[:1] - vel[:1])
    got_n = np.sum(got * n, 1, keepdims=True) * n
    assert _report(f"gap {gap}, mu {mu}, tangential", got - got_n, jt) < 0.03
    assert _report(f"gap {gap}, mu {mu}, normal", got_n, jn) < 0.01


@pytest.mark.parametrize("mu,e", list(itertools.product(MU, E)))
def test_two_spheres(mu, e):
    """Angles 10 to 80 degrees, equal spheres and radii 1 : 3, without and with spin: all four unknowns."""
    rng = np.random.default_rng(5)
    cases = list(itertools.product(ANGLES, (1.0, 3.0), (0.0, 1.0), range(3)))
    angle, ratio, spin = (np.array([c[k] for c in cases], float) for k in range(3))
    k = len(cases)
    n, v = _directions(rng, angle)
    r_a, r_b = np.full((k, 1), R), (R / ratio)[:, None]
    grid = np.stack(np.meshgrid(*[np.arange(5)] * 3, indexing="ij"), -1).reshape(-1, 3)[:k] * 2.5 + 1.5
    w = rng.normal(size=(2 * k, 3)) * 3.0 * np.concatenate([spin, spin])[:, None]
    pos = np.concatenate([grid, grid + (r_a + r_b + 2e-5) * n])
    vel = np.concatenate([v, np.zeros((k, 3))])
    s, mass = _spheres(pos, vel, w, np.concatenate([r_a, r_b])[:, 0], (14.0,) * 3, mu, e, 2e-4)
    s.step(3)
    v1, w1 = _state(s, 2 * k)
    m_a, m_b = mass[:k, None], mass[k:, None]
    jn, jt = _impact(n, v, w[:k], w[k:], r_a, r_b, m_a, m_b, mu, e)
    got = m_a * (v1[:k] - vel[:k])
    assert _report(f"mu {mu}, e {e}, impulse", got, jn + jt) < 0.02
    got_t = got - np.sum(got * n, 1, keepdims=True) * n
    assert np.linalg.norm(got_t - jt, axis=1).max() < 0.02 * np.linalg.norm(jt, axis=1).max()
    assert np.abs(got + m_b * (v1[k:] - vel[k:])).max() < 1e-6, "equal and opposite"
    for body, r, m, sign in ((slice(0, k), r_a, m_a, 1.0), (slice(k, 2 * k), r_b, m_b, 1.0)):
        dw = np.cross(r * n, jt) / (0.4 * m * r**2) * sign
        assert np.abs(w1[body] - w[body] - dw).max() < 0.02 * np.abs(dw).max(), "its torque"


def test_a_pair_across_a_periodic_face():
    """Pairs of unequal spheres with spin, their contact points on the faces, edges and the corner of a periodic box
    (19 pairs) and inside it (8): each body gets the exact impulse once, with its torque."""
    rng = np.random.default_rng(7)
    box, mu, e = 12.0, 0.2, 0.5
    mid = np.stack(np.meshgrid(*[np.arange(3) * 4.0] * 3, indexing="ij"), -1).reshape(-1, 3)
    k = len(mid)
    n, v = _directions(rng, np.resize(ANGLES, k))
    r_a, r_b = np.full((k, 1), R), np.resize([0.5, 0.3], k)[:, None]
    w = rng.normal(size=(2 * k, 3)) * 2.0
    pos = np.concatenate([mid - (r_a + 1e-5) * n, mid + (r_b + 1e-5) * n]) % box
    vel = np.concatenate([0.5 * v, -0.5 * v])
    split = (np.abs(pos[:k] - pos[k:]) > 0.5 * box).any(1)
    assert split.sum() >= 15, "the two centers of most pairs lie at opposite sides of the box"
    s, mass = _spheres(pos, vel, w, np.concatenate([r_a, r_b])[:, 0], (box,) * 3, mu, e, 2e-4, periodic=True)
    s.step(3)
    v1, w1 = _state(s, 2 * k)
    m_a, m_b = mass[:k, None], mass[k:, None]
    jn, jt = _impact(n, v, w[:k], w[k:], r_a, r_b, m_a, m_b, mu, e)
    for body, r, m, sign in ((slice(0, k), r_a, m_a, 1.0), (slice(k, 2 * k), r_b, m_b, -1.0)):
        got = sign * m * (v1[body] - vel[body])
        assert _report(f"across the faces, body {sign:+.0f}", got, jn + jt) < 0.02
        got_t = got - np.sum(got * n, 1, keepdims=True) * n
        assert np.linalg.norm(got_t - jt, axis=1).max() < 0.02 * np.linalg.norm(jt, axis=1).max()
        dw = np.cross(r * n, jt) / (0.4 * m * r**2)
        assert np.abs(w1[body] - w[body] - dw).max() < 0.02 * np.abs(dw).max(), "its torque"


@pytest.mark.parametrize("wall", ["plane", "grid wall", "moving grid wall"])
@pytest.mark.parametrize("mu,e", [(0.05, 1.0), (0.1, 0.5), (0.5, 0.9), (1.0, 0.0)])
def test_sphere_on_a_wall(wall, mu, e):
    """Spheres on a horizontal wall. The wall is 1e9 times heavier; a moving one drags them along."""
    rng = np.random.default_rng(6)
    cases = list(itertools.product(ANGLES, (1.0, 3.0), (0.0, 1.0)))
    angle, ratio, spin = (np.array([c[k] for c in cases], float) for k in range(3))
    k = len(cases)
    radius = (R / ratio)[:, None]
    a, phi = np.radians(angle), rng.uniform(0, 2 * np.pi, k)
    vel = np.stack([np.sin(a) * np.cos(phi), np.sin(a) * np.sin(phi), -np.cos(a)], 1)
    w = rng.normal(size=(k, 3)) * 3.0 * spin[:, None]
    pos = np.stack([1.0 + 1.5 * (np.arange(k) % 5), 1.0 + 1.5 * (np.arange(k) // 5), radius[:, 0] + 2e-5], 1)
    global_mu = mu if wall == "plane" else 0.0
    s, mass = _spheres(pos, vel, w, radius[:, 0], (8.0,) * 3, global_mu, e, 2e-4)
    drag = np.zeros((1, 3))
    if wall == "plane":
        s.add_plane(ZERO, (0.0, 0.0, 1.0))
    else:
        build_wall_sdf(lambda p: p[:, 2], ((-1.0,) * 3, (9.0,) * 3), resolution=(41, 41, 41)).add_to(
            s, restitution=e, friction=mu)
        if wall == "moving grid wall":
            drag = np.array([[0.7, -0.4, 0.0]])
            s.set_wall_velocity(0, lin_vel=tuple(drag[0]))
    s.step(3)
    v1, w1 = _state(s, k)
    m = mass[:, None]
    n = np.tile([[0.0, 0.0, -1.0]], (k, 1))
    jn, jt = _impact(n, vel - drag, w, np.zeros((k, 3)), radius, 0.0, m, 1e9, mu, e)
    got = m * (v1 - vel)
    assert _report(f"{wall}, mu {mu}, e {e}, impulse", got, jn + jt) < 0.02
    assert _report(f"{wall}, mu {mu}, e {e}, tangential", got[:, :2], jt[:, :2]) < 0.02
    dw = np.cross(radius * n, jt) / (0.4 * m * radius**2)
    assert _report(f"{wall}, mu {mu}, e {e}, spin", w1 - w, dw) < 0.02


def test_friction_of_a_material_pair_alone():
    """The friction stands only in the pair table: the global material and the walls have none."""
    vel = np.array([[1.0, 3.0, 0.0], ZERO])
    s, mass = _spheres(np.array([[3.0 - 1e-5, 4.0, 4.0], [4.0, 4.0, 4.0]]), vel, np.zeros((2, 3)), [R, R], (8.0,) * 3,
                       0.0, 0.5, 1e-4)
    s.set_material_ids([0, 1])
    s.set_pair_material(0, 1, 0.5, 0.2)
    s.step(3)
    j = mass[0] * (vel[0] - _state(s, 2)[0][0])
    print(f"tangential over mu times normal impulse: {j[1] / (0.2 * j[0]):.4f}")
    assert j[1] == pytest.approx(0.2 * j[0], rel=0.02)


def _set_shape(s, sh):
    s.set_sdf_shape(np.asfortranarray(sh.grid, dtype=np.float32), tuple(map(float, sh.origin)),
                    tuple(map(float, sh.spacing)), _f32(sh.shell), tuple(map(float, sh.inv_inertia_unit)),
                    float(sh.bounding_radius))


AXES = np.array([0.5, 0.35, 0.25])


def _ellipsoid(p):
    f = ((p / AXES) ** 2).sum(1)
    return (f - 1.0) / (2.0 * np.sqrt(((p / AXES**2) ** 2).sum(1)) + 1e-30)


def _cube(p):
    q = np.abs(p) - 0.4
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)


@functools.lru_cache(maxsize=None)
def _solid(shape, resolution=None, points=2000):
    sdf, half, usual = {"ellipsoid": (_ellipsoid, AXES, 96), "cube": (_cube, np.full(3, 0.4), 64)}[shape]
    b = 1.15 * half
    return build_particle(sdf, (tuple(-b), tuple(b)), resolution=resolution or usual, density=1.0,
                          target_shell_points=points)


@pytest.mark.parametrize("shape", ["ellipsoid", "cube"])
@pytest.mark.parametrize("mu,slides", [(0.05, True), (5.0, False)])
def test_shapes_rub_at_the_contact_point(shape, mu, slides):
    """An ellipsoid and a cube on its corner hit a plane obliquely. The spin they get is the torque of the whole
    impulse about the one contact point, which is known from the shape. With little friction the tangential part is
    mu times the normal part, against the sliding; with much friction the contact point stands still.

    The limit of the direction is a cosine of -0.9, 26 degrees. It sees friction that points the wrong way. It does not
    see the angle that the law itself leaves between the friction and the sliding for bodies that are not spheres: 1 to
    3 degrees here, more for long bodies (docs/solver_details.md)."""
    from scipy.spatial.transform import Rotation
    sh = _solid(shape)
    turn = Rotation.from_euler("xyz", [35.0, 25.0, 15.0], degrees=True)
    down = turn.inv().apply([0.0, 0.0, -1.0])
    low = AXES**2 * down / np.linalg.norm(AXES * down) if shape == "ellipsoid" else 0.4 * np.sign(down)
    arm = turn.apply(low)
    s = dem.Simulation(4)
    _set_shape(s, sh)
    s.set_domain((-4.0,) * 3, (4.0,) * 3)
    s.set_periodic(False, False, False)
    s.add_plane(ZERO, (0.0, 0.0, 1.0))
    s.set_positions(_f32([[0.0, 0.0, -arm[2] + 2e-3]]))
    s.set_quaternions(_f32([turn.as_quat()]))
    s.set_inv_mass(_f32([1.0]))
    v0 = np.array([1.2, 0.5, -1.0])
    s.set_velocities(_f32([v0]))
    s.set_gravity(ZERO)
    s.set_material_params(0.5, 0.0, mu)
    s.set_dt(1e-4)
    s.set_solver_iterations(10, 50)
    s.step(400)
    v, w = (a[0] for a in _state(s, 1))
    j = v - v0  # unit mass
    inertia = turn.as_matrix() @ np.diag(1.0 / np.asarray(sh.inv_inertia_unit)) @ turn.as_matrix().T
    torque, want = inertia @ w, np.cross(arm, j)
    off = np.linalg.norm(torque - want) / (np.linalg.norm(arm) * np.linalg.norm(j))
    across = np.linalg.norm(j[:2]) / j[2]
    slip = np.linalg.norm((v + np.cross(w, arm))[:2])
    print(f"{shape}, mu {mu}: torque off by {off:.1e} of |arm||J|, tangential / normal {across:.4f}, sliding left "
          f"{slip:.1e}")
    assert j[2] > 0.5 and off < 0.02
    if slides:
        assert across == pytest.approx(mu, rel=0.02)
        before = v0[:2]
        assert j[:2] @ before < -0.9 * np.linalg.norm(j[:2]) * np.linalg.norm(before)
    else:
        assert across < mu and slip < 0.02 * np.linalg.norm(v0[:2])


@pytest.mark.parametrize("mu,slides", [(0.1, True), (5.0, False)])
def test_two_ellipsoids(mu, slides):
    """Pairs of ellipsoids of different size and mass, each pair built from its contact point: a point of each surface,
    turned until the two normals are opposite. Both bodies get the same impulse and its torque about that point. The
    friction is mu times the normal part, against the sliding that the normal part leaves (within 26 degrees, as above),
    or no sliding is left. The normal of the solver comes from the sampled shape and is off by up to half a degree."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(9)
    sh, k = _solid("ellipsoid"), 27
    size = np.concatenate([np.ones(k), np.resize([1.0, 0.6], k)])
    turn = Rotation.random(2 * k, random_state=4)
    n, v = _directions(rng, np.full(k, 50.0))
    d = turn.inv().apply(np.concatenate([n, -n]))  # the outward normals in the frames of the bodies
    arm = turn.apply(size[:, None] * AXES**2 * d / np.linalg.norm(AXES * d, axis=1, keepdims=True))
    mid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3) * 3.0 + 2.0
    s = dem.Simulation(2 * k + 8)
    _set_shape(s, sh)
    s.set_domain(ZERO, (10.0,) * 3)
    s.set_periodic(False, False, False)
    s.set_positions(_f32(np.concatenate([mid - 1e-4 * n, mid + 1e-4 * n]) - arm))
    s.set_quaternions(_f32(turn.as_quat()))
    s.set_scales(_f32(size))
    mass = size[:, None] ** 3
    s.set_inv_mass(_f32(1.0 / mass[:, 0]))
    unit = np.asarray(sh.inv_inertia_unit, float)
    s.set_inv_inertia(_f32(unit / (mass * size[:, None] ** 2)))
    vel = np.concatenate([0.5 * v, -0.5 * v])
    s.set_velocities(_f32(vel))
    s.set_gravity(ZERO)
    s.set_material_params(0.5, 0.0, mu)
    s.set_dt(1e-4)
    s.set_solver_iterations(10, 50)
    s.step(60)
    v1, w1 = _state(s, 2 * k)
    j = mass * (v1 - vel)

    def spin(j):
        return turn.apply(turn.inv().apply(np.cross(arm, j)) * unit / (mass * size[:, None] ** 2))

    def sliding(vel, w):
        point = vel + np.cross(w, arm)
        slip = point[:k] - point[k:]
        return slip - np.sum(slip * n, 1, keepdims=True) * n

    jn = -np.sum(j[:k] * n, 1)
    jt = j[:k] + jn[:, None] * n
    normal = np.concatenate([-jn[:, None] * n, jn[:, None] * n])
    before = sliding(vel + normal / mass, spin(normal))
    ratio = np.linalg.norm(jt, axis=1) / jn
    against = -np.sum(jt * before, 1) / np.linalg.norm(jt, axis=1) / np.linalg.norm(before, axis=1)
    left = np.linalg.norm(sliding(v1, w1), axis=1).max() / np.linalg.norm(before, axis=1).max()
    print(f"ellipsoids, mu {mu}: {k} pairs, sum of both impulses {np.abs(j[:k] + j[k:]).max():.1e}, tangential over "
          f"normal {ratio.min():.4f} to {ratio.max():.4f}, cosine with the sliding {-against.min():.3f}, sliding left "
          f"{left:.1e}")
    assert jn.min() > 0.02, "every pair meets"
    assert np.abs(j[:k] + j[k:]).max() < 1e-5 * jn.max(), "equal and opposite"
    assert _report(f"ellipsoids, mu {mu}, spin", w1, spin(j)) < 0.06
    if slides:
        assert ratio == pytest.approx(np.full(k, mu), rel=0.1)
        assert against.min() > 0.9
    else:
        assert ratio.max() < mu and left < 0.02


def _pressed_cubes(pulls, sh, steps):
    """Cubes on a plane, far apart, no gravity: each pressed by an external force of 9.81 per mass and pulled sideways
    by its own part of that, friction 0.3, restitution 0. Returns velocities, spins and displacements after the steps."""
    n = len(pulls)
    s = dem.Simulation(n + 4)
    _set_shape(s, sh)
    s.set_domain((-5.0,) * 3, (25.0,) * 3)
    s.set_periodic(False, False, False)
    s.add_plane(ZERO, (0.0, 0.0, 1.0))
    start = _f32([[5.0 * (k // 5), 2.0 * (k % 5), 0.4] for k in range(n)])
    s.set_positions(start)
    s.set_inv_mass(_f32(np.ones(n)))
    s.set_material_params(0.0, 0.0, 0.3)
    s.set_gravity(ZERO)
    s.set_external_forces(_f32([[p * 9.81, 0.0, -9.81] for p in pulls]))
    s.set_dt(1e-3)
    s.set_solver_iterations(20, 30)
    s.step(steps)
    return *_state(s, n), _np(s.get_positions())[:n, :3] - start


@pytest.mark.parametrize("pull", [0.28, 0.35, 0.50])
def test_a_cube_pressed_by_an_external_force(pull):
    """A contact that lasts, for one second. The cube rests up to a pull of 0.3; above it slides with the rest of the
    pull. Up to 1.1.0 it stuck far above 0.3: speed 0.003 at 0.35 (right: 0.490), 0.16 at 0.50 (right: 1.962)."""
    v, w, moved = (a[0] for a in _pressed_cubes([pull], _solid("cube"), 1000))
    want = max(0.0, pull - 0.3) * 9.81
    print(f"pull {pull}: speed {v[0]:.4f} (exact {want:.4f}), moved up {moved[2]:.1e}, spin {np.abs(w).max():.1e}")
    assert v[0] == pytest.approx(want, abs=0.02)
    assert abs(moved[2]) < 1e-3 and np.abs(w).max() < 0.05


@pytest.mark.parametrize("resolution,points", [(64, 2000), (48, 600)])
def test_a_sticking_contact_stays_finite(resolution, points):
    """14 cubes pulled at less than the friction, 2000 steps. The iterations bring the sliding of the contact point down
    to the rounding of the velocity and sometimes to exactly zero; it then has no direction. The first version of this
    friction law divided by zero there, and a cube became NaN after some hundred steps. At rest: no cube moves by more
    than 1e-3. The speed of one moment is larger, because a cube rocks a little about the one contact point of its
    face, by 2e-3 to 4e-3 (the force adds 1e-2 per step)."""
    pulls = [0.05, 0.07, 0.10, 0.12, 0.15, 0.17, 0.20, 0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29]
    v, w, moved = _pressed_cubes(pulls, _solid("cube", resolution, points), 2000)
    print(f"grid {resolution}: largest speed {np.abs(v).max():.1e}, spin {np.abs(w).max():.1e}, moved by "
          f"{np.abs(moved).max():.1e}, NaN {int(np.isnan(v).any(1).sum())} of {len(pulls)}")
    assert np.isfinite(v).all() and np.isfinite(w).all() and np.isfinite(moved).all()
    assert np.abs(moved).max() < 1e-3 and np.abs(v).max() < 1e-2


def _rubbing(tangent=0.5, mu=0.0, gravity=0.0):
    rest = np.zeros((2, 3))
    s = _spheres(np.array([[3.0, 4.0, 4.0], [5.0, 4.0, 4.0]]), rest, rest, [R, R], (8.0,) * 3, mu, 0.5, 1e-4)[0]
    s.set_material_params(0.5, tangent, mu)
    s.set_gravity((0.0, 0.0, -gravity))
    return s


def _tangent_messages(s, step):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            step(1)
    got = [w for w in caught if "restitution_tangent" in str(w.message)]
    assert all(w.category is UserWarning and w.filename == __file__ for w in got)
    return len(got)


@pytest.mark.parametrize("where", ["global", "wall", "pair"])
def test_a_tangential_restitution_without_gravity_says_so_once(where):
    """It has no effect there. The friction that makes it matter can be global, of a wall or of a material pair."""
    s = _rubbing(mu=0.3 if where == "global" else 0.0)
    if where == "wall":
        build_wall_sdf(lambda p: p[:, 2], ((-1.0,) * 3, (9.0,) * 3), resolution=(11, 11, 11)).add_to(s, friction=0.3)
    elif where == "pair":
        s.set_material_ids([0, 1])
        s.set_pair_material(0, 1, 0.5, 0.3)
    assert _tangent_messages(s, s.step) == 1
    assert _tangent_messages(s, s.step) == 0, "once per simulation"


def test_no_message_where_the_tangential_restitution_acts_or_nothing_rubs():
    for settings in ({"mu": 0.0}, {"mu": 0.3, "tangent": 0.0}, {"mu": 0.3, "gravity": 9.81}):
        s = _rubbing(**settings)
        assert _tangent_messages(s, s.step) == 0, settings
    s = _rubbing(mu=0.3)
    assert _tangent_messages(s, s.relax) == 0, "no dynamics"


def _gas(m, mu, e, seed=3):
    rng = np.random.default_rng(seed)
    q = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * 1.2 + 20.0
    n = len(q)
    vel = rng.normal(size=(n, 3)) - 0.3 * (q - q.mean(0))  # drawn together: many contacts per grain
    vel -= vel.mean(0)
    radius = np.full(n, R)
    radius[::3] *= 0.6
    s, mass = _spheres(q, vel, rng.normal(size=(n, 3)) * 2.0, radius, (40.0 + 1.2 * m,) * 3, mu, e, 2e-3)
    return s, mass[:, None], 0.4 * mass[:, None] * radius[:, None] ** 2


@pytest.mark.parametrize("mu,e", [(0.1, 0.9), (0.5, 0.5), (1.0, 1.0)])
def test_a_closed_gas_keeps_its_momentum_and_never_gains_energy(mu, e):
    """512 grains of two sizes in empty space. The overlap projection moves positions without touching the velocities,
    so the angular momentum is summed over the velocity changes, with the arms at the positions of the solve."""
    s, m, inertia = _gas(8, mu, e)
    n = len(m)
    v, w = _state(s, n)
    p0, scale = (m * v).sum(0), (m * np.abs(v)).sum()
    energy, spin_up = [0.5 * (m * v**2).sum() + 0.5 * (inertia * w**2).sum()], np.zeros(3)
    about = np.abs(inertia * w).sum()
    for _ in range(300):
        x = _np(s.get_positions())[:n, :3]
        s.step(1)
        v1, w1 = _state(s, n)
        arm = x + 2e-3 * v
        spin_up += (np.cross(arm - arm.mean(0), m * (v1 - v)) + inertia * (w1 - w)).sum(0)
        energy.append(0.5 * (m * v1**2).sum() + 0.5 * (inertia * w1**2).sum())
        v, w = v1, w1
    rise = max(0.0, float(np.max(np.diff(energy)))) / energy[0]
    drift = np.abs((m * v).sum(0) - p0).max() / scale
    turned = np.abs(spin_up).max() / about
    print(f"mu {mu}, e {e}: momentum {drift:.1e}, angular momentum {turned:.1e}, energy left "
          f"{energy[-1] / energy[0]:.3f}, largest rise in a step {rise:.1e}")
    assert drift < 1e-6 and turned < 1e-5 and rise < 1e-6
    # The same gas in free fall runs the cone solve: the two laws must dissipate alike.
    s = _gas(8, mu, e)[0]
    s.set_gravity((0.0, 0.0, -1e-3))
    s.step(300)
    vf, wf = _state(s, n)
    vf -= (m * vf).sum(0) / m.sum()
    fall = [(m * vf**2).sum(), (inertia * wf**2).sum()]
    here = [(m * v**2).sum(), (inertia * w**2).sum()]
    print(f"  against free fall: translation {here[0] / fall[0]:.3f}, rotation {here[1] / fall[1]:.3f}")
    assert here == pytest.approx(fall, rel=0.04)
