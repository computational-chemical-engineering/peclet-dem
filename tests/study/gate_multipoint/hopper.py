"""G6: cylinders or cubes leave a box through a square opening of 5 d in its floor.

    python hopper.py fill SEED OUTDIR [SHAPE]    # fill the box (closed floor); default cylinder
    python hopper.py run SEED FILL.npz OUTDIR TAG [MODE]  # open the floor; default onesided

rate: grains per unit time through the plane z = -1 between 20 % and 60 % of the grains out.
"""
import json
import sys

import grains as G
import numpy as np

N, W, HOLE, LEDGE = 1500, 13.0, 5.0, 1.0


def floor_with_hole(s):
    """A plate -LEDGE <= z <= 0 with a square hole of side HOLE under the middle of the box."""
    from peclet import geom

    b, at = geom.SceneBuilder(), [0.5 * W, 0.5 * W, -0.5 * LEDGE]
    plate = b.add_leaf("box", [W, W, 0.5 * LEDGE], translation=at)
    hole = b.add_leaf("box", [0.5 * HOLE, 0.5 * HOLE, LEDGE], translation=at)
    root = b.add_difference(plate, hole)
    ni, nr = b.encode()[:2]
    s.add_analytic_wall(ni, nr, root, False, G.E, G.MU)


def main():
    seed = int(sys.argv[2])
    if sys.argv[1] == "fill":
        shape = sys.argv[4] if len(sys.argv) > 4 else "cylinder"
        pos, quat = G.loose_lattice(shape, N, W, seed)
        s = G.make_sim(shape, (W, W, float(pos[:, 2].max()) + 5), pos, quat)
        s.step(int(round(45.0 / G.DT)))
        p, q, v, o = G.state(s)
        np.savez(f"{sys.argv[3]}/fill_{seed}.npz", pos=p, quat=q, vel=v, omega=o,
                 shape=shape)
        print("fill", seed, "ke", G.kinetic_energy(shape, q, v, o), "z", p[:, 2].mean())
        return
    f, out, tag = np.load(sys.argv[3]), sys.argv[4], sys.argv[5]
    mode = sys.argv[6] if len(sys.argv) > 6 else "onesided"
    s = G.make_sim(str(f["shape"]), (W, W, 60.0), f["pos"], f["quat"], f["vel"], f["omega"],
                   mode=mode, floor=False)
    floor_with_hole(s)
    rows, k = [], 0
    while k * G.DT < 400.0:
        s.step(20)
        k += 20
        rows.append((k * G.DT, int((np.asarray(s.get_positions())[:, 2] < -LEDGE).sum())))
        if rows[-1][1] > 0.65 * N:
            break
    rows = np.array(rows)
    sel = (rows[:, 1] >= 0.2 * N) & (rows[:, 1] <= 0.6 * N)
    rate = float(np.polyfit(rows[sel, 0], rows[sel, 1], 1)[0]) if sel.sum() > 5 else 0.0
    np.save(f"{out}/hopper_{seed}_{tag}.npy", rows)
    r = dict(seed=seed, tag=tag, rate=rate, out=int(rows[-1, 1]), t=float(rows[-1, 0]))
    json.dump(r, open(f"{out}/hopper_{seed}_{tag}.json", "w"))
    print(json.dumps(r))


main()
