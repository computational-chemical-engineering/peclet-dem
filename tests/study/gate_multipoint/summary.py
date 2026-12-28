"""Markdown tables of the runs in DIR: python summary.py beds|impact|depth|hopper DIR

depth: the penetration depth of all impacts, old against new, as paired differences.
"""
import glob
import json
import sys

import numpy as np

kind, d = sys.argv[1:3]
runs = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/*.json"))]


def pm(rows, key, fmt):
    x = [r[key] for r in rows if r[key] is not None]
    if not x:
        return "never"
    miss = "" if len(x) == len(rows) else f" ({len(x)}/{len(rows)})"
    return f"{np.mean(x):{fmt}} ± {np.std(x, ddof=1) if len(x) > 1 else 0:{fmt}}{miss}"


def group(keys):
    out = {}
    for r in runs:
        out.setdefault(tuple(r[k] for k in keys), {}).setdefault(r["tag"], []).append(r)
    return out


if kind == "beds":
    cols = [("height", ".4f"), ("ke", ".2e"), ("overlap_max", ".4f"), ("overlap_mean", ".5f"),
            ("wall_overlap", ".4f"), ("t_rest", ".1f")]
    print("| bed | code | " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * (len(cols) + 2))
    for key, g in group(("shape", "mode", "sleeping")).items():
        for tag in ("old", "new"):
            print(f"| {key[0]}, {key[1]}{', sleeping' if key[2] else ''} (n={len(g.get(tag, []))}) | {tag} | "
                  + " | ".join(pm(g.get(tag, []), c, f) for c, f in cols) + " |")
        a, b = ({r["seed"]: r for r in g.get(t, [])} for t in ("old", "new"))
        both = sorted(set(a) & set(b))
        if both:  # paired difference new - old over the seeds, in units of its standard error
            cells = []
            for c, _ in cols:
                x = np.array([b[i][c] - a[i][c] for i in both
                              if a[i][c] is not None and b[i][c] is not None])
                if len(x) < 2:
                    cells.append("-")
                    continue
                se = x.std(ddof=1) / np.sqrt(len(x))
                cells.append(f"{x.mean():+.2e} ({x.mean() / se if se else 0:+.1f} s.e.)")
            print("| | new - old | " + " | ".join(cells) + " |")
elif kind == "impact":
    cols = [("depth", ".3f"), ("depth_end", ".3f"), ("rebound", ".3f"), ("defect_stop", ".1e"),
            ("defect_window", ".1e"), ("points_per_pair", ".2f"), ("slow_lost", ".3f"),
            ("flagged", ".4f")]
    print("| bed | speed | code | " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * (len(cols) + 3))
    for key, g in group(("shape", "mode", "speed")).items():
        for tag in ("old", "new"):
            print(f"| {key[0]}, {key[1]} | {key[2]} | {tag} | "
                  + " | ".join(pm(g.get(tag, []), c, f) for c, f in cols) + " |")
        a, b = ({r["seed"]: r for r in g.get(t, [])} for t in ("old", "new"))
        print("| | | depth new/old per seed | "
              + ", ".join(f"{b[i]['depth'] / a[i]['depth']:.3f}" for i in sorted(set(a) & set(b)))
              + " |" + " |" * (len(cols) - 1))
elif kind == "depth":
    print("| speed, mode | bed | impacts | old | new | new/old | defect until stopped: old, new |\n|"
          + "---|" * 7)
    by = group(("speed", "mode", "shape"))
    for sp, mode in (("fast", "onesided"), ("slow", "onesided"), ("fast", "multilevel"),
                     ("slow", "multilevel")):
        for shapes in (("cube",), ("cylinder",), ("trilobe",), ("cube", "cylinder", "trilobe")):
            a, b = ({(r["shape"], r["seed"]): r for sh in shapes for r in by[sp, mode, sh][t]}
                    for t in ("old", "new"))
            x, y = (np.array([q[k]["depth"] for k in sorted(a)]) for q in (a, b))
            se = (y - x).std(ddof=1) / len(x)**0.5 / x.mean()
            dfc = ["{:.0e}".format(np.median(v)) if v else "-" for v in
                   ([r["defect_stop"] for r in q.values() if r["defect_stop"]] for q in (a, b))]
            print(f"| {sp}, {mode} | {shapes[0] if len(shapes) == 1 else 'all three'} | {len(x)} | "
                  f"{x.mean():.3f} | {y.mean():.3f} | {y.mean() / x.mean():.3f} ± {se:.3f} | "
                  f"{dfc[0]}, {dfc[1]} |")
else:
    for (seed,), g in group(("seed",)).items():
        o, n = g["old"][0]["rate"], g["new"][0]["rate"]
        print(f"| {seed} | {o:.3f} | {n:.3f} | {100 * (n / o - 1):+.1f} % |")
