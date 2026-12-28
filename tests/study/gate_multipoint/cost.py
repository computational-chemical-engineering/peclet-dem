"""G7: time per step of 4000 cubes, from a loose lattice falling to a settled bed.

    python cost.py fill MODE FILE        # settle the bed, write the state
    python cost.py time MODE FILE TAG    # 1000 steps from that state after 200 unmeasured ones
"""
import json
import sys
import time

import grains as G
import numpy as np

what, mode, path = sys.argv[1:4]
N, W = 4000, 20.0
if what == "fill":
    pos, quat = G.loose_lattice("cube", N, W, 0)
    s = G.make_sim("cube", (W, W, float(pos[:, 2].max()) + 5), pos, quat, mode=mode)
    s.step(20000)
    p, q, v, o = G.state(s)
    np.savez(path, pos=p, quat=q, vel=v, omega=o)
    print("fill", mode, "ke", G.kinetic_energy("cube", q, v, o), "z", p[:, 2].mean())
else:
    f = np.load(path)
    s = G.make_sim("cube", (W, W, 60.0), f["pos"], f["quat"], f["vel"], f["omega"], mode=mode)
    s.step(200)
    s.get_positions()
    t = time.perf_counter()
    s.step(1000)
    p, q, v, o = G.state(s)
    t = time.perf_counter() - t
    print(json.dumps(dict(mode=mode, tag=sys.argv[4], ms=t, ke=G.kinetic_energy("cube", q, v, o),
                          z=float(p[:, 2].mean()))), flush=True)
