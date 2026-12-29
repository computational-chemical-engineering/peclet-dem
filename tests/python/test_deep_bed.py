"""Deep beds stay up and stop flowing (docs/deep_beds.md).

The velocity solve must keep every loaded contact, also one that the overlap projection left with
a tiny gap. When it loses them, the bed sinks through itself: 60 layers went from 40 to 32
diameters in height with grains 0.9 d inside each other, in releases 1.1.0 to 1.1.x. Shallow beds
only showed a restless mean speed that grew with depth.
"""

import numpy as np
import pytest
from peclet import dem

R, G, DT = 0.5, 10.0, 0.01  # sphere diameter 1, unit mass


def _bed(
    layers,
    n=6,
    dt=DT,
    friction=0.3,
    restitution=0.5,
    model="newton",
    gravity=-G,
    force=0.0,
    stabilization=None,
):
    """n x n columns of spheres (gap 0.05) in a box of five planes, falling into a bed; with
    `force` a constant external force along z, and a lid just above the lattice."""
    pitch, width = 1.05, 1.05 * n + 1.0
    top = pitch * layers + 1.0
    k, j, i = np.meshgrid(np.arange(layers), np.arange(n), np.arange(n), indexing="ij")
    pos = 0.55 + pitch * np.stack([i, j, k], -1).reshape(-1, 3)
    pos += np.random.default_rng(1).uniform(-0.02, 0.02, pos.shape)
    count = len(pos)
    s = dem.Simulation(count)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((0.0, 0.0, -1.0), (width, width, top + 1.0))
    s.set_periodic(False, False, False)
    for point, normal in (
        ((0, 0, 0), (0, 0, 1)),
        ((0, 0, top), (0, 0, -1)),
        ((0, 0, 0), (1, 0, 0)),
        ((width, 0, 0), (-1, 0, 0)),
        ((0, 0, 0), (0, 1, 0)),
        ((0, width, 0), (0, -1, 0)),
    ):
        s.add_plane(tuple(map(float, point)), tuple(map(float, normal)))
    s.set_gravity((0.0, 0.0, gravity))
    s.set_material_params(restitution, 0.0, friction)
    s.set_restitution_model(model)
    s.set_solver_iterations(12, 8)
    if stabilization:
        s.set_stabilization(stabilization)
    s.set_sleeping(False)
    s.set_dt(dt)
    s.set_positions(pos.astype(np.float32))
    s.set_velocities(np.zeros((count, 3), np.float32))
    if force:
        s.set_external_forces(np.tile(np.float32([0, 0, force]), (count, 1)))
    return s


def _mean_speed(s):
    return np.linalg.norm(np.asarray(s.get_velocities()), axis=1).mean()


def _run(s, time, dt=DT):
    """Deepest overlap, mean speed and height after `time`. The speed is the average over 41 moments
    of the last two time units: a bed at rest still moves for a moment now and then (docs/deep_beds.md),
    so one moment, or the median of a few, is chance. Seen with this average: at most 0.071 in 240
    runs on the host and 0.050 in 39 on a GPU; at least 0.47 in 30 runs that lose contacts."""
    window = round(2.0 / dt)
    s.step(round(time / dt) - window)
    speeds = [_mean_speed(s)]
    for steps in np.diff(np.linspace(0, window, 41).round().astype(int)):
        s.step(int(steps))
        speeds.append(_mean_speed(s))
    height = np.quantile(np.asarray(s.get_positions())[:, 2], 0.95)
    return s.compute_overlaps(), np.mean(speeds), height


@pytest.mark.parametrize("stabilization", ["onesided", "multilevel"])
def test_sixty_layers_stay_up_and_rest(stabilization):
    overlap, speed, height = _run(_bed(60, stabilization=stabilization), 8.0)
    assert overlap < 0.01  # diameters; 0.9 when the contacts are lost
    assert speed < G * DT  # one step of free fall
    # step_hertz: 36.8, here 37.0 to 37.6, 32 when the contacts are lost
    assert 36.0 < height < 38.0


@pytest.mark.parametrize("dt", [0.0025, 0.02])
def test_the_rest_state_does_not_depend_on_the_time_step(dt):
    """The reach of a resting contact follows the time step (2 g dt^2)."""
    overlap, speed, height = _run(_bed(40, dt=dt), 5.0, dt)
    assert overlap < 0.02
    assert speed < G * DT
    assert 24.0 < height < 25.5  # step_hertz 24.7, here 24.8 to 25.2


@pytest.mark.parametrize("dt, deepest", [(0.01, 0.01), (0.02, 0.1)])
def test_sixty_nearly_elastic_layers(dt, deepest):
    """The larger step is at the limit: impact speed x dt is 0.15, and grains are 0.8 inside each
    other for a moment in the collapse."""
    overlap, speed, height = _run(_bed(60, dt=dt, restitution=0.9), 8.0, dt)
    assert overlap < deepest
    assert speed < G * DT
    assert 32.0 < height < 37.0


@pytest.mark.parametrize("weights", [-3.0, 4.0])
def test_a_bed_carried_by_an_external_force(weights):
    """Three weights more, down on the floor or (net) up against the lid."""
    overlap, speed, _ = _run(_bed(30, force=weights * G), 6.0)
    assert overlap < 0.02
    assert speed < G * DT


@pytest.mark.parametrize(
    "case",
    [{"friction": 0.0}, {"stabilization": "off"}, {"dt": 0.04}],
    ids=["frictionless", "no_stabilization", "large_step"],
)
def test_sixty_layers_in_hard_conditions(case):
    """Crushed (overlaps above 1 diameter) when the projection, cut off at 12 iterations, is
    over-relaxed. The large step leaves 0.13 after the collapse, which decays."""
    overlap, _, height = _run(_bed(60, **case), 6.0, case.get("dt", DT))
    assert overlap < 0.2
    assert height > 32.0


def _pair(gap, speed, gravity, restitution=0.5):
    """Two free spheres passing at the lateral distance 1 + gap, each at speed / 2."""
    s = dem.Simulation(2)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((-50.0,) * 3, (50.0,) * 3)
    s.set_periodic(False, False, False)
    s.set_gravity((0.0, 0.0, gravity))
    s.set_material_params(restitution, 0.0, 0.0)
    s.set_solver_iterations(12, 8)
    s.set_sleeping(False)
    s.set_dt(DT)
    s.set_positions(np.float32([[-1.0, 0.0, 0.0], [1.0, gap, 0.0]]))
    s.set_velocities(np.float32([[speed / 2, 0, 0], [-speed / 2, 0, 0]]))
    return s


@pytest.mark.parametrize("speed", [1.0, 10.0])
@pytest.mark.parametrize("gap", [1e-4, 1e-3, 2e-3])  # the reach is 2.05e-3 here
def test_no_force_on_a_passing_grain(gap, speed):
    s = _pair(1.0 + gap, speed, -G)
    s.step(round(4.0 / speed / DT))
    vel = np.asarray(s.get_velocities())
    assert np.abs(vel[:, 1]).max() == 0.0
    assert vel[0, 0] == speed / 2


@pytest.mark.parametrize("speed", [1.0, 10.0])
@pytest.mark.parametrize("restitution", [0.0, 0.5, 0.9])
def test_a_collision_under_gravity_is_the_one_without(speed, restitution):
    """Same impact step, same rebound, one bounce."""
    runs = []
    for gravity in (0.0, -G):
        s, v = _pair(0.0, speed, gravity, restitution), []
        for _ in range(150):
            s.step()
            v.append(np.asarray(s.get_velocities())[:, 0].copy())
        runs.append(np.array(v))
    free, fall = (r[:, 1] - r[:, 0] for r in runs)
    np.testing.assert_allclose(fall, free, atol=2e-6 * speed)
    assert fall[-1] == pytest.approx(restitution * speed, abs=1e-4 * speed)


def _gas_energy(side, packing, restitution, model):
    """side^3 frictionless spheres in a box, random speeds, a gravity that only turns the
    stored-impulse solve on: the kinetic energy at the start and after every 50 of 400 steps."""
    count = side**3
    width = (count * np.pi / 6 / packing) ** (1 / 3)
    centers = (np.arange(side) + 0.5) * width / side
    pos = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), -1).reshape(
        -1, 3
    )
    vel = np.random.default_rng(1).normal(0.0, 1.0, pos.shape)
    vel -= vel.mean(0)
    s = dem.Simulation(count)
    s.initialize_shape("sphere", radius=R)
    s.set_domain((0.0,) * 3, (width,) * 3)
    s.set_periodic(False, False, False)
    for axis in range(3):
        normal = np.eye(3)[axis]
        s.add_plane((0.0,) * 3, tuple(map(float, normal)))
        s.add_plane((float(width),) * 3, tuple(map(float, -normal)))
    s.set_gravity((0.0, 0.0, -0.01))
    s.set_material_params(restitution, 0.0, 0.0)
    s.set_restitution_model(model)
    s.set_solver_iterations(12, 8)
    s.set_sleeping(False)
    s.set_dt(DT)
    s.set_positions(pos.astype(np.float32))
    s.set_velocities(vel.astype(np.float32))
    energy = [np.sum(vel**2)]
    for _ in range(8):
        s.step(50)
        energy.append(np.sum(np.asarray(s.get_velocities(), dtype=float) ** 2))
    return np.array(energy) / energy[0]


@pytest.mark.parametrize("restitution", [0.9, 1.0])
def test_a_dense_gas_gains_no_energy(restitution):
    """Resisting a pair that is pushed back too early, below e times the speed it separated with,
    multiplied the energy by 6 (e = 0.9) and 10^4 (e = 1)."""
    assert _gas_energy(8, 0.55, restitution, "newton").max() <= 1.0 + 1e-3


def test_a_dense_gas_loses_no_more_than_its_restitution():
    """Without gravity 0.055 of the energy is left after 50 steps and 0.025 after 100; with the
    contact law under gravity 0.048 and 0.017."""
    energy = _gas_energy(8, 0.5, 0.9, "newton")
    assert 0.04 < energy[1] < 0.07
    assert 0.012 < energy[2] < 0.035


def test_a_dense_gas_with_the_poisson_model_gains_no_energy():
    """A pair that has opened must not release its restitution bank: that multiplied the energy
    by 2 10^4."""
    assert _gas_energy(6, 0.5, 0.9, "poisson").max() <= 1.0 + 1e-3


@pytest.mark.parametrize("layers, restitution", [(20, 0.9), (40, 0.5)])
def test_a_bed_with_the_poisson_model_rests(layers, restitution):
    """The same release blew the first bed apart (speed 7) and kept the second one moving (0.5)."""
    bed = _bed(layers, restitution=restitution, model="poisson")
    overlap, speed, height = _run(bed, 6.0)
    assert overlap < 0.01
    assert speed < G * DT
    assert 0.55 * layers < height < 0.65 * layers
