"""G4: n grains dropped from a loose lattice into a box; one JSON line per run.

    python bed.py SHAPE MODE SEED OUTDIR TAG [--sleeping]

The start state depends on SHAPE and SEED only. Written to OUTDIR/bed_SHAPE_MODE_SEED[_sleep]_TAG:
.npz (the final state, the start state of impact.py) and .json (the read-outs).
"""
import json
import sys
import time

import grains as G
import numpy as np

N, T_END, T_TAIL, EVERY = 400, 60.0, 12.0, 50
WIDTH = {"sphere": 10.0, "cube": 10.0, "cylinder": 10.0, "trilobe": 12.0}
REST = 1e-3  # at rest: kinetic energy per grain below this for the rest of the run (m g d)


def main():
    shape, mode, seed, out, tag = sys.argv[1:6]
    sleeping = "--sleeping" in sys.argv
    w = WIDTH[shape]
    pos, quat = G.loose_lattice(shape, N, w, int(seed))
    box = (w, w, float(pos[:, 2].max()) + 5.0)
    s = G.make_sim(shape, box, pos, quat, mode=mode, sleeping=sleeping)
    t0, rows = time.time(), []
    for k in range(int(round(T_END / G.DT / EVERY))):
        s.step(EVERY)
        p, q, v, o = G.state(s)
        rows.append(((k + 1) * EVERY * G.DT, p[:, 2].mean(), G.kinetic_energy(shape, q, v, o)))
    rows = np.array(rows)
    tail = rows[rows[:, 0] > T_END - T_TAIL]
    moving = np.nonzero(rows[:, 2] > REST)[0]
    last = moving[-1] + 1 if len(moving) else 0
    pair, wall = G.overlaps(shape, p, q, box)
    name = f"{out}/bed_{shape}_{mode}_{seed}{'_sleep' if sleeping else ''}_{tag}"
    r = dict(shape=shape, mode=mode, seed=int(seed), sleeping=sleeping, tag=tag,
             height=float(tail[:, 1].mean()), ke=float(tail[:, 2].mean()),
             ke_max=float(tail[:, 2].max()), overlap_max=float(pair.max()),
             overlap_mean=float(pair.mean()), touching=len(pair), wall_overlap=float(wall.max()),
             t_rest=float(rows[last, 0]) if last < len(rows) else None,
             z_min=float(p[:, 2].min()), seconds=time.time() - t0)
    np.savez(name + ".npz", pos=p, quat=q, vel=v, omega=o, box=box, rows=rows)
    json.dump(r, open(name + ".json", "w"))
    print(json.dumps(r))


main()
