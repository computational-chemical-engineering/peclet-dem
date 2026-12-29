# Deep beds: which contacts the velocity solve takes (2026-12)

## The fault

A bed of more than about 30 layers fell through itself under gravity: 60 layers of spheres ended at
31 diameters instead of 41, with grains 0.97 d inside each other. Released 1.1.0; 1.0.x: weaker.

The gravity solve took only pairs that overlap at the **predicted** positions. The overlap projection
leaves a loaded pair at a gap between 0 and its own error. Whether it is predicted to overlap in the
next substep is then chance: the relative speed of the two grains decides. A pair that is not loses
its stored impulse, and what it carried falls. The accumulated projection of 1.1.0 converges better,
so it opens more pairs. More iterations made the fault worse; a smaller time step did not cure it.

## The law

With gravity on, per pair and substep (`src/contact_reach.hpp`, `src/open_contacts.hpp`):

1. The pair is **closed** when its gap at the start *or* at the predicted end of the substep is at
   most s = v_rest dt + 1e-4 R. v_rest is twice the speed that the forces on its two grains (gravity,
   external force) give a free grain in one substep, never less than 2 g dt.
2. A closed pair predicted to overlap keeps its law: restitution, or none below 2 g dt.
3. One that is not, but still carries an impulse, may not approach. It stays at rest inside s.
4. One that carries none may close its gap and no more (approach <= gap / dt), or approach at e times
   the speed it had separated with, if that is more. It is not a persistent contact.
5. The overlap projection runs at omega 1 (1.5 without gravity).

Why s: a pair slower than v_rest rests, and it opens by v_rest dt at most in one substep; 1e-4 R is
the stop tolerance of the projection. A plain margin s on the predicted gap (without "at the start")
is not enough: 60 layers were still crushed at dt 0.0025, at dt 0.04 and without friction. Why e in
rule 4: Moreau's law for a separating pair; without it a dense cluster with e = 1 gained 5 % energy
in one step. Why omega 1: cut off at the iteration limit, omega 1.5 leaves alternating gaps and
overlaps, which open loaded pairs; 60 layers without friction, at dt 0.04 or without stabilization,
and 40 layers pressed on a ceiling with net 10 weights were still crushed. Its price: a loop that may
converge needs about three times the iterations. Without gravity the solver is bit-identical.

**`'poisson'`:** a pair not predicted to overlap does not release its restitution bank. With that
release 20 layers (e 0.9) blew apart and a dense gas gained a factor 2e4 in energy.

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
| 10 / 60 | mean speed | 0.002 / 0.008 | 0.000 | 0.10 / 0.12 | 0.35 / 3.8 |

The new beds are 0.35 to 0.45 d higher than Hertz at every depth; rigid contacts take more energy out
of the collapse. dt 0.02, 0.005, 0.0025: 41.04(4), 41.24(7), 41.43(4); 100 layers: 68.16(13); at rest.

Dense flow (`tests/study/deep_beds/`): grains per time through a hopper opening of 6 d; drums of radius
10, one third full, 0.2 rad per time: angle of the center of mass / mean speed relative to the drum. The
ribbed one (24 ribs) rests while gravity turns: a sampled wall cannot move.

| | Hertz | now | 1.0.0 | 1.0.0, dt 0.0025 | 1.1.0 |
|---|---|---|---|---|---|
| hopper (3 starts) | 115.5(6) | 114.6(14) | 131.8(31) | 118.3(14) | 130.2(17) |
| smooth drum (3 starts) | 39.2 / 0.993 | 40.6 / 0.979 | 41.8 / 1.034 | 43.2 / 0.978 | 40.2 / 1.140 |
| ribbed drum (2 starts) | 42.3 / 0.916 | 42.8 / 0.890 | | | |

## Range and limits

- **Time step:** dt < 0.07 sqrt(d / a), d the smallest grain, a the largest g + F / m, *and* impact
  speed x dt < 0.15 d. Beyond the first bound loaded grains keep gaps of up to s (then 1 % of d).
  Beyond the second one grains pass into each other in a collapse: 60 layers, e 0.9, dt 0.02: 0.5 to
  0.9 d for a moment, below 0.01 d at the end (7 starts); at dt 0.01 0.1 to 0.2 d and 0.0000 (6 starts).
- **Nearly elastic dense flow under gravity loses energy.** e 1, no friction, packing 0.5, in 3 time
  units: -69 % at g 10, -11 % at g 0.01 (1.1.0: +1 % and 0), 3 starts each; no difference at e 0.9.
  Cause: rule 4 in rows of grains with tiny gaps. Impacts of two grains are as before.
- **`'poisson'`** creates energy without bound in a dense, nearly elastic, moving packing: e 1 at
  packing 0.5, e 0.9 at 0.58 (2 starts each). So did 1.1.0, but not at packing 0.5 and g 0.01, where
  now e 0.98 gains too (up to x17, 1.1.0: none). A step warns above e 0.8.
- **External force without gravity:** no impulse is stored; 20 layers under one weight are crushed,
  before and now (1 start). g = 0.001 plus the same force holds them (3 starts).
- A strong external force can keep a bed bouncing (rule 2 knows gravity only): 20 layers pressed on a
  ceiling with net 3 weights move at 0.4 to 0.9 as one block (12 wide, 2 starts; 6 wide they rest).
- **Sleeping** can freeze a free stack that should fall: 10 x 10 x 4 grains without walls, 399 of 400
  asleep and standing (1 start); with `set_sleeping(False)` it falls.
- At friction 0 a deep bed holds but does not rest (speed 0.3 to 0.5, 3 starts). 320 cubes rest in a
  box 9 wide and nearly in one 4.5 wide, but with overlaps of 0.2 d (3 starts each): another fault.
- Tight packings at tiny gravity relax slower at omega 1 (packing 0.62, g 1e-6, 200 steps: overlap
  0.010, before 0.0014); a cubic lattice packed over its limit (0.55, e 0.9) stays locked (1 start).
- Under a ball with the weight of 10 layers grains overlap by up to 0.23 d and move on (3 starts).
