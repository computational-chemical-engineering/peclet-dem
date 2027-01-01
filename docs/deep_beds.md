# Deep beds: which contacts the velocity solve takes (2026-12)

## The fault

A bed of more than about 30 layers fell through itself under gravity: 60 layers of spheres ended at 31
diameters instead of 41, with grains 0.97 d inside each other. Released 1.1.0; 1.0.x: weaker.

The gravity solve took only pairs that overlap at the **predicted** positions. The overlap projection
leaves a loaded pair at a gap between 0 and its own error. Whether it is predicted to overlap in the next
substep is then chance, and a pair that is not loses its stored impulse: what it carried falls. The
projection of 1.1.0 converges better and opens more pairs. More iterations made it worse.

## The law

With gravity on, per pair and substep (`src/contact_reach.hpp`, `src/open_contacts.hpp`):

1. The pair is **closed** when its gap at the start *or* at the predicted end of the substep is at
   most s = v_rest dt + 1e-4 R. v_rest is twice the speed that the forces on its two grains (gravity,
   external force) give a free grain in one substep, never less than 2 g dt.
2. A closed pair predicted to overlap keeps its law: restitution, or none below 2 g dt.
3. One that is not, but still carries an impulse, may not approach. It is held as long as it is closed.
4. One that carries none may close its gap and no more (approach <= gap / dt), or approach at e times
   the speed it had separated with, if that is more. It is not a persistent contact.
5. The overlap projection runs at omega 1 (1.5 without gravity).

Why s: a pair slower than v_rest rests, and it opens by v_rest dt at most in *one* substep (over several
the gap can add up, see the limits); 1e-4 R is the stop tolerance of the projection. A plain margin s on
the predicted gap (without "at the start") is not enough: 60 layers were still crushed at dt 0.0025, at dt
0.04 and without friction. Why e in rule 4: Moreau's law for a separating pair; without it a dense cluster
with e = 1 gained 5 % energy in one step. Why omega 1: cut off at the iteration limit, omega 1.5 leaves
alternating gaps and overlaps, which open loaded pairs; 60 layers without friction, at dt 0.04 or without
stabilization, and 40 layers on a ceiling under net 10 weights were still crushed. Price: a loop that may
converge needs about three times the iterations. Without gravity the solver is bit-identical.

**`'poisson'`:** a pair not predicted to overlap does not release its restitution bank (20 layers, e 0.9,
blew apart with that release).

## Results

d 1, g 10, dt 0.01, 12 + 8 iterations, box, friction 0.3, e 0.5, sleeping off, 3 starts (scatter in
brackets). z95: height below which 95 % of the centers lie; phi: packing fraction in the middle.
Hertz: `step_hertz`, E 5e6, dt 1e-4, calls of 100 steps.

| layers | | Hertz | now | 1.0.0 | 1.1.0 |
|---|---|---|---|---|---|
| 10 | z95 | 6.84(6) | 7.20(7) | 6.69(1) | 6.50(3) |
| 20 | z95 | 13.67(7) | 14.11(5) | 12.98(5) | 12.76(1) |
| 40 | z95 | 27.25(3) | 27.60(8) | 25.53(1) | 23.7(11) |
| 60 | z95 | 40.77(6) | 41.23(6) | 38.00(4) | 31.38(2) |
| 60 | phi | 0.594(1) | 0.593(1) | 0.641(2) | 0.583(8) |
| 10 / 60 | deepest overlap | 0.003 / 0.015 | 0.0000 | 0.004 / 0.023 | 0.018 / 0.99 |
| 10 / 60 | mean speed at the end | 0.002 / 0.008 | below 0.001 | 0.10 / 0.12 | 0.35 / 3.8 |

The new beds are 0.3 to 0.45 d higher than Hertz; rigid contacts take more energy out of the collapse. dt
0.02, 0.005, 0.0025: 41.04(4), 41.24(7), 41.43(4); 100 layers: 68.16(13). With sleeping on (the default) a
column of 96 000 grains (40 wide, 60 layers) keeps an overlap of 0.011 to 0.013 d on a GPU (2 runs). Time
per step of these 96 000 grains against the version before: 5 to 9 % more in the first two time units, half
from the fifth on; 20 layers: equal, then 30 to 45 % less.

Dense flow (`tests/study/deep_beds/`): grains per time through a hopper opening of 6 d; drums of radius 10,
one third full, 0.2 rad per time: angle of the center of mass / mean speed (24 ribs: only gravity turns).

| | Hertz | now | 1.0.0 | 1.0.0, dt 0.0025 | 1.1.0 |
|---|---|---|---|---|---|
| hopper (3 starts) | 115.5(10) | 114.6(14) | 131.8(55) | 118.3(24) | 130.2(29) |
| smooth drum (3 starts) | 39.2 / 0.993 | 40.6 / 0.979 | 41.8 / 1.034 | 43.2 / 0.978 | 40.2 / 1.140 |
| ribbed drum (2 starts) | 42.3 / 0.916 | 42.8 / 0.890 | | | |

## Range and limits

- **A bed can still move for a moment (open).** Over several substeps the gap of a loaded pair can add up
  to s; the pair then loses its impulse, and the bed sinks 0.02 to 0.07 d within 0.2 to 0.7 time units. 60
  layers, mean speed above 0.03 after t = 5: 18 of 32 runs 6 wide, 4 of 6 runs 12 wide, on a GPU 3 of 10,
  Hertz 0 of 7. It fades; the overlap stays 0.0000 (100 layers, 25 time units, 3 starts). Likely repair: a
  pair that carries an impulse leaves at a wider reach than it enters.
- **Time step:** dt < 0.07 sqrt(d / a), d the smallest grain, a the largest g + F / m, *and* impact speed x
  dt < 0.15 d. Beyond the first bound loaded grains keep gaps of up to s (then 1 % of d). Beyond the second
  one grains pass into each other in a collapse: 60 layers, e 0.9, dt 0.02: 0.5 to 0.9 d for a moment,
  below 0.01 d at the end (7 starts); at dt 0.01 0.1 to 0.2 d and 0.0000 (6 starts).
- **Nearly elastic dense flow under gravity loses energy.** e 1, no friction, packing 0.5, in 3 time units:
  -69 % at g 10, -11 % at g 0.01 (1.1.0: +1 % and 0), 3 starts each; no difference at e 0.9. Cause: rule 4
  in rows of grains with tiny gaps.
- **`'poisson'`** creates energy, without bound at high restitution, in a dense, moving packing; a settled
  or a falling bed did not gain. 216 grains, g 0.01, cubic starts (0.58 is over their limit 0.524), kinetic
  energy against the start: e 0.98 at packing 0.5 x17 after 400 steps, x3.7e4 after 1000 (2 of 3 starts;
  1.1.0 none); e 0.8 x2e4 at 0.523 (2 of 2; 1.1.0 none) and 0.58 (6 of 6; 1.1.0 at most x15, 5 of 6); e 0.5
  at 0.53 x9 to x18 for a moment (1.1.0 none). 1.1.0: without bound from e 0.9 at 0.58. A step warns.
- **External force without gravity:** no impulse is stored; 20 layers under one weight are crushed, before
  and now (1 start). g = 0.001 plus the same force holds them (3 starts).
- A strong external force can keep a bed bouncing as one block (rule 2 knows gravity only): 20 layers, 12
  wide, pressed on a ceiling with net 3 weights move at 0.65 to 0.73, with net 1 weight at 0.24 to 0.31 (2
  starts each; 6 wide they rest). Before: 6.1 at net 3 weights, grains 1.1 to 1.3 d inside each other.
- **Grains of very different weight.** With friction and sleeping on no bed blew up or lost a grain up to a
  mass ratio of 94 (radius ratio 4.5) and up to 20 % of the grains 70 times heavier (4 starts each). The
  first blow-up comes at a radius ratio of 5 (mass ratio 125), in 1 bed of 4 to 5 at dt 0.005, at 17 times
  the speed of free fall; with 20 % of the grains 100 times heavier 1 or 2 of 720 grains leave the box in
  some beds (**open**: the one-sided pass can push a heavy grain against a light one below it that still
  rises, and the next warm start throws the light one). Sleeping off: at most 2.0 times, but from about 30
  times heavier on the beds do not come to rest (mean speed 0.01 to 0.25). 1.1.0 is worse in all of this.
- **Without friction** beds of different weights do not come to rest, from a mass ratio of 3 on, sleeping on
  or off (mean speed 0.04 to 0.51; equal grains 0.005); at 30 times heavier up to 1.6 times the speed of
  free fall, one grain out. A friction of 0.05 is enough. 1.1.0 does the same.
- **Cubes of two sizes** (ratio 3) can fall asleep while they overlap: 0.08 to 0.09 of the large one in 2 beds
  of 4; with `set_sleeping(False)` at most 0.005 (1.1.0: 0.20 to 0.24).
- **Sleeping** can freeze a free stack that should fall: 10 x 10 x 4 grains without walls, 399 of 400
  asleep and standing (1 start); with `set_sleeping(False)` it falls.
- At friction 0 a deep bed holds but does not rest (speed 0.3 to 0.5, 3 starts).
- Tight packings at tiny gravity relax slower (packing 0.62, g 1e-6, 200 steps: overlap 0.010, not 0.0014).
- Under a ball with the weight of 10 layers grains overlap by up to 0.23 d and move on (3 starts). One
  grain with 1000 weights on 20 layers sinks in by 0.8 d at dt 0.01, 0.02 d at 0.0025, as before. 320 cubes
  rest in a box, but with overlaps of 0.2 d (3 starts): another fault.
- A chute at 26 degrees, close to the angle of repose, flows in 2 of 4 starts (before: 3 of 4).
