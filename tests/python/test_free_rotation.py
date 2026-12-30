"""A free body whose principal moments of inertia differ: Euler's top.

Its angular momentum and its energy are constant and its angular velocity follows Jacobi's elliptic
functions. `step_hertz` once kept the angular velocity instead: 14 % of the angular momentum in 0.8
turn. `step` had an explicit gyroscopic term, which gave the body energy: it blew up within 100 turns.
"""
import numpy as np
import pytest

from peclet import dem

ENGINES = ["step_hertz", "step"]
MOMENTS = [(1.0, 2.0, 3.0), (1.0, 1.0, 10.0)]
SPIN = np.array([0.6, 0.0, 0.8])  # body frame, turns per time unit times 2 pi


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _rotate(q, v):
    """v (n, 3) turned by the unit quaternions q (n, 4), x y z w."""
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)


class Top:
    """Four copies of one free body, each from another orientation."""

    def __init__(self, moments, engine="step_hertz", shape="box", size=1.0):
        q = np.random.default_rng(3).normal(size=(4, 4))
        q /= np.linalg.norm(q, axis=1)[:, None]
        self.I = np.array(moments)
        self.unit = size**2  # of the moments
        s = dem.Simulation(4)
        s.initialize_shape(shape, radius=0.1)
        s.set_domain((-10.0,) * 3, (10.0,) * 3)
        s.set_periodic(False, False, False)
        s.set_positions(_f32([[3.0 * k - 4.5, 0.0, 0.0] for k in range(4)]))
        s.set_quaternions(_f32(q))
        s.set_inv_inertia(_f32(np.tile(1.0 / (self.I * self.unit), (4, 1))))
        s.set_angular_velocities(_f32(2.0 * np.pi * _rotate(q, np.tile(SPIN, (4, 1)))))
        s.set_solver_iterations(1, 1)
        self.s, self.advance = s, getattr(s, engine)
        self.L0, self.E0 = self.invariants()

    def spin(self):
        """Angular velocity in the body frame, and the orientations."""
        q = np.array(self.s.get_quaternions(), np.float64)
        q /= np.linalg.norm(q, axis=1)[:, None]
        w = np.array(self.s.get_angular_velocities(), np.float64)
        return _rotate(q * (-1.0, -1.0, -1.0, 1.0), w), q

    def invariants(self):
        w, q = self.spin()
        return _rotate(q, self.I * w), 0.5 * (self.I * w**2).sum(axis=1)

    def errors(self):
        """Relative errors of the angular momentum (as a vector) and of the energy, largest of four."""
        L, E = self.invariants()
        off = np.linalg.norm(L - self.L0, axis=1) / np.linalg.norm(self.L0, axis=1)
        return off.max(), np.abs(E / self.E0 - 1.0).max()


def _jacobi(tau, m):
    """sn, cn, dn of the parameter m = k^2, by the arithmetic-geometric mean."""
    a, c = [1.0], [np.sqrt(m)]
    b = np.sqrt(1.0 - m)
    while c[-1] > 1e-15:
        a0 = a[-1]
        a.append(0.5 * (a0 + b))
        c.append(0.5 * (a0 - b))
        b = np.sqrt(a0 * b)
    phi = 2.0 ** (len(a) - 1) * a[-1] * tau
    for an, cn in zip(a[:0:-1], c[:0:-1]):
        phi = 0.5 * (phi + np.arcsin(cn / an * np.sin(phi)))
    return np.sin(phi), np.cos(phi), np.sqrt(1.0 - m * np.sin(phi) ** 2)


def _euler(I, w0, t):
    """Angular velocity in the body frame at time t for I1 <= I2 < I3 and w0 = (w1, 0, w3)."""
    I1, I2, I3 = I
    T, L2 = (I * w0**2).sum(), ((I * w0) ** 2).sum()
    low, high = T * I3 - L2, L2 - T * I1
    sn, cn, dn = _jacobi(t * np.sqrt((I3 - I2) * high / (I1 * I2 * I3)),
                         (I2 - I1) * low / ((I3 - I2) * high))
    return np.array([np.sqrt(low / (I1 * (I3 - I1))) * cn, np.sqrt(low / (I2 * (I3 - I2))) * sn,
                     np.sqrt(high / (I3 * (I3 - I1))) * dn])


def _turn(top, turns, per_turn, record=False):
    """The largest errors on the way, looked at after every step (`record`) or 40 times."""
    top.s.set_dt(1.0 / per_turn)
    calls = round(turns * per_turn) if record else 40
    worst = np.zeros(2)
    for _ in range(calls):
        top.advance(round(turns * per_turn) // calls)
        worst = np.maximum(worst, top.errors())
    return worst


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("moments,per_turn", [(MOMENTS[0], 200), (MOMENTS[1], 1000)])
def test_the_angular_velocity_is_euler_s(moments, per_turn, engine):
    """After two turns, at a time step and at half of it."""
    off = []
    for n in (per_turn, 2 * per_turn):
        top = Top(moments, engine)
        _turn(top, 2, n)
        want = _euler(top.I, 2.0 * np.pi * SPIN, 2.0)
        off.append(np.linalg.norm(top.spin()[0] - want, axis=1).max() / (2.0 * np.pi))
    print(f"{moments}: angular velocity after 2 turns off by {off[0]:.1e}, {off[1]:.1e}")
    assert off[1] < 2.0e-3 and off[0] > 3.5 * off[1]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("moments,per_turn,energy", [
    ((1.0, 2.0, 3.0), 100, 1.0e-4), ((1.0, 2.0, 3.0), 1000, 1.0e-4),
    ((1.0, 1.0, 10.0), 100, 5.0e-3), ((1.0, 1.0, 10.0), 1000, 1.0e-4)])  # its axis precesses fast
def test_a_hundred_turns(moments, per_turn, energy, engine):
    turns = 10 if (engine, per_turn) == ("step", 1000) else 100  # the slow one
    dL, dE = _turn(Top(moments, engine), turns, per_turn)
    print(f"{moments}, {per_turn} steps per turn: angular momentum {dL:.1e}, energy {dE:.1e}")
    assert dL < 1.0e-4 and dE < energy


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("moments,coarse", [(MOMENTS[0], 20), (MOMENTS[1], 120)])
def test_the_method_is_of_second_order(moments, coarse, engine):
    """Half the time step, a quarter of the energy error."""
    e = [_turn(Top(moments, engine), 4, n, record=True)[1] for n in (coarse, 2 * coarse, 4 * coarse)]
    print(f"{moments}: energy error {e[0]:.2e}, {e[1]:.2e}, {e[2]:.2e}")
    assert 3.5 < e[0] / e[1] < 4.5 and 3.5 < e[1] / e[2] < 4.5


@pytest.mark.parametrize("engine", ENGINES)
def test_moments_differ_in_any_unit(engine):
    """A grain of a tenth of a millimetre in SI units, and one without a point shell."""
    assert _turn(Top((1.0, 2.0, 3.0), engine, size=1.0e-7), 1, 200)[0] < 1.0e-5
    assert _turn(Top((1.0, 2.0, 3.0), engine, shape="sphere"), 1, 200)[0] < 1.0e-5
