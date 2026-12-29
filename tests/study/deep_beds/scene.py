"""Spheres of diameter 1 and mass 1 under gravity 10: one scene for the impulse and the Hertz engine."""

import argparse

import numpy as np
from peclet import dem
from scipy.spatial import cKDTree

G = 10.0


def arguments(**defaults):
    """key=value arguments of a driver, with the types of the defaults."""
    parser = argparse.ArgumentParser(epilog=f"keys and defaults: {defaults}")
    parser.add_argument("pairs", nargs="*", metavar="key=value")
    given = dict(p.split("=", 1) for p in parser.parse_args().pairs)
    unknown = set(given) - set(defaults)
    if unknown:
        parser.error(f"unknown keys {sorted(unknown)}")
    values = {k: type(v)(given.get(k, v)) for k, v in defaults.items()}
    return argparse.Namespace(**values)


def lattice(nx, ny, nz, seed, pitch=1.05):
    """nx x ny x nz grain centers, `pitch` apart, moved by up to 0.02, first one near 0.55."""
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    pos = 0.55 + pitch * np.stack([i, j, k], -1).reshape(-1, 3)
    return pos + np.random.default_rng(seed).uniform(-0.02, 0.02, pos.shape)


class Scene:
    """Grains at rest at `pos` inside `void` (signed distance, positive where grains may be).
    `hertz` > 0: step_hertz with that stiffness and dt 1e-4, else the impulse engine with `dt`.
    The walls have the friction of the grains, and their restitution unless `wall_e` is given."""

    def __init__(
        self,
        pos,
        void,
        domain,
        resolution,
        dt,
        e,
        mu,
        hertz=0.0,
        model="newton",
        wall_e=None,
    ):
        n = len(pos)
        self.hertz, self.dt = hertz, 1e-4 if hertz else dt
        s = self.sim = dem.Simulation(n)
        s.initialize_shape("sphere", radius=0.5)
        s.set_domain(*domain)
        s.set_periodic(False, False, False)
        wall = dem.build_wall_sdf(void, domain, resolution=resolution)
        self.wall = wall.add_to(
            s, restitution=e if wall_e is None else wall_e, friction=mu
        )
        s.set_gravity((0.0, 0.0, -G))
        s.set_material_params(e, 0.0, mu)
        s.set_restitution_model(model)
        s.set_solver_iterations(12, 8)
        s.set_sleeping(False)
        s.set_dt(self.dt)
        s.set_positions(pos.astype(np.float32))
        s.set_velocities(np.zeros((n, 3), np.float32))
        s.set_scales(np.ones(n, np.float32))
        s.set_inv_mass(np.ones(n, np.float32))
        s.set_inv_inertia(np.full((n, 3), 10.0, np.float32))
        if hertz:
            s.set_hertz_material(0, hertz, 0.3)

    def advance(self, time):
        steps = round(time / self.dt)
        (self.sim.step_hertz if self.hertz else self.sim.step)(steps)

    def positions(self):
        return np.array(self.sim.get_positions(), dtype=float)[:, :3]

    def velocities(self):
        return np.array(self.sim.get_velocities(), dtype=float)[:, :3]

    def deepest(self):
        """Largest overlap of two grains."""
        pos = self.positions()
        i, j = cKDTree(pos).query_pairs(1.0, output_type="ndarray").T
        return 1.0 - np.linalg.norm(pos[i] - pos[j], axis=1).min() if len(i) else 0.0


def report(name, args, **values):
    keys = " ".join(f"{k}={v}" for k, v in vars(args).items())
    print(
        name, keys, "|", " ".join(f"{k} {v:.4g}" for k, v in values.items()), flush=True
    )
