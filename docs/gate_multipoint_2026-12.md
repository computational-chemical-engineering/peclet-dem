# Ballistic gate of the stabilization passes for contacts with several points (2026-12)

## The fault

`computeVn0` stores the pair's pre-solve normal speed as `vn0 = v . Nsum`, summed over the
manifold's points: |Nsum| (about n for n parallel points) times the physical speed. Two gates
compared it with a speed, 8 g dt:

- `computeSideFlags` (`src/solver_velocity.hpp`): the `'onesided'` pass, the default, holds the
  lower grain of a slow contact and leaves a ballistic one symmetric;
- `mldetail::eligible` (`src/solver_multilevel.hpp`): the `'multilevel'` pass aggregates only over
  slow contacts.

A face contact of n points therefore counted as ballistic at 1/n of the intended speed. Every other
use of `vn0` (resting threshold, quasi-static residual, Poisson bank, friction carry) already scales
its threshold by |Nsum|. The fix does the same: `|vn0| > 8 g dt |Nsum|`. No third unscaled
comparison was found in the sleeping, restitution, multilevel-residual, copy and distributed code.

Points with different normals: |Nsum| is the scale of the speed along their mean normal. All walls
that a body touches form ONE manifold, so a sphere in an edge of the box has two normals at 90
degrees, |Nsum| = 1.41, and one in a corner three, |Nsum| = 1.73. The `'multilevel'` gate applies to
wall manifolds too. For a sphere that moves along the mean normal the old limit was too low and the
new one is right. A sphere that approaches only ONE of the two walls had the right limit before; the
new one is 1.41 times that. In a corner it is 1.22 times that, because the limit on the slip speed,
8 g dt as well, is reached first. The largest speed over the points would be exact in both cases, but
the manifold keeps only the sum. The one-sided gate skips walls.

`tests/kokkos/test_ballistic_gate.cpp` pins both decisions for n = 1, 2, 4, 8 parallel points and a
two-point fan (|Nsum| = 1.73) at 0.99 and 1.01 of the threshold speed, and the multilevel decision for
a wall edge and a wall corner, along the mean normal and towards one wall, at 0.99 and 1.01 of the
limits above. The old code decides 20 of these 50 cases differently. 18 of them were wrong, all for
|Nsum| > 1 and below the limit; in the other two (towards one wall) its lower limit was the exact one.

## Measurements: set-up

Drivers: `tests/study/gate_multipoint/`. Units: grain size d, gravity g and grain mass 1; for
d = 3 mm the time step 0.003 is 52 microseconds and the threshold 8 g dt = 0.024 is 4.1 mm/s.
Friction 0.4, normal restitution 0.2, 12 position and 8 velocity iterations (the stacking examples'
values), sleeping off, planes as walls, one thread. Grains: cube (edge d), cylinder (diameter and
height d), trilobe (circumscribed diameter d, length 2 d). Overlaps are measured on the final state
with the study's own surface points against exact signed distances, both ways round; the solver's
one-way shell detection does not see all of them.

"Old" is the commit before the fix, "new" the fix. ± is the standard deviation over the seeds. All runs
but the kernel test, the state hashes and the test battery were made before the refined contact point
got its convergence stop; that code acts only without gravity, and every bed here has gravity.

## Results

**G1, kernel test.** Passes on host (OpenMP) and CUDA; 20 of 50 decisions differ on the old code.

**G2, spheres.** The nine state hashes of `tests/regression/state_hash.py` are identical. Three beds
(400 spheres poured, a grain at 5 m/s into that bed, a crushing column of 8 x 8 x 40), state hashed
every 500 steps, one thread:

| boundaries | `'onesided'` | `'multilevel'` |
|---|---|---|
| periodic sides, floor | identical, 3 of 3 | identical, 3 of 3 |
| planes on all sides | identical, 3 of 3 | **differ, 3 of 3** |

The difference has one cause: the wall manifolds of spheres in an edge or a corner ("The fault"). In
the three beds 604, 135 and 408 of 73793, 20743 and 89586 such manifolds change side. A build that
keeps the old comparison for wall manifolds only reproduces all three old hashes. So the sphere results
with `'multilevel'` and more than one wall change. For a sphere that approaches one of the walls the
change is not a correction: its limit was right and is now 1.41 (edge) or 1.22 (corner) times that.

For a one-point contact |Nsum| is not exactly 1.0f in 30 to 60 % of the cases (unit vectors to
round-off, about 1e-7). A decision can flip only if the speed lies within that relative distance of
the threshold: 0 flips in 85 million one-point contacts (12 beds).

**G3, test battery.** Host (OpenMP), with MPI: 309 of 309 tests pass, none skipped (17 on one process, 292 at 1 to 8
ranks). CUDA, one process: 16 of 17, the kernel test among them. The 17th is the Python battery, with one failure
in 245 tests: in the sphere bed of `test_pour_collapse_relaxes` one grain rested too deep in the floor. The gate is not
the cause: on the host 30 such pours are bit-identical with the old gate and the new one. The old code leaves grains 0.07
to 0.16 d too deep there as well, and none with sleeping off (one run). CUDA with several ranks was not run.

**G4, settled beds.** 400 grains, 60 time units (1.05 s for d = 3 mm), 5 seeds, the same start state for
old and new. Height: centre of mass. Kinetic energy per grain in m g d, mean over the last 12 time
units. Overlaps in d. Rest: energy below 1e-3 until the end (number of runs that get there).

| bed | code | height | ke | overlap_max | overlap_mean | wall_overlap | t_rest |
|---|---|---|---|---|---|---|---|
| cube, multilevel (n=5) | old | 3.4560 ± 0.0658 | 7.41e-02 ± 2.90e-02 | 0.1934 ± 0.0122 | 0.03708 ± 0.00199 | 0.0030 ± 0.0026 | never |
| cube, multilevel (n=5) | new | 3.6781 ± 0.2360 | 6.78e-02 ± 6.08e-02 | 0.1934 ± 0.0072 | 0.03840 ± 0.00219 | 0.0058 ± 0.0053 | 55.1 ± 6.4 (2/5) |
| | new - old | +2.22e-01 (+1.9 s.e.) | -6.35e-03 (-0.2 s.e.) | -3.06e-05 (-0.0 s.e.) | +1.31e-03 (+0.8 s.e.) | +2.86e-03 (+1.0 s.e.) | - |
| cube, onesided (n=5) | old | 3.3127 ± 0.0889 | 6.98e-02 ± 2.47e-02 | 0.1925 ± 0.0104 | 0.03360 ± 0.00180 | 0.0056 ± 0.0047 | 59.2 ± 0.0 (1/5) |
| cube, onesided (n=5) | new | 3.3729 ± 0.0603 | 9.94e-02 ± 2.15e-02 | 0.1875 ± 0.0075 | 0.03572 ± 0.00142 | 0.0046 ± 0.0043 | never |
| | new - old | +6.01e-02 (+1.2 s.e.) | +2.96e-02 (+2.0 s.e.) | -4.96e-03 (-0.8 s.e.) | +2.12e-03 (+1.9 s.e.) | -9.83e-04 (-0.3 s.e.) | - |
| cylinder, multilevel (n=5) | old | 3.2058 ± 0.0396 | 1.88e-04 ± 6.72e-05 | 0.1380 ± 0.0043 | 0.03074 ± 0.00125 | 0.0145 ± 0.0000 | 41.6 ± 21.3 |
| cylinder, multilevel (n=5) | new | 3.1852 ± 0.0302 | 1.19e-04 ± 4.92e-05 | 0.1404 ± 0.0042 | 0.03029 ± 0.00064 | 0.0145 ± 0.0000 | 39.4 ± 9.3 |
| | new - old | -2.06e-02 (-0.9 s.e.) | -6.94e-05 (-2.4 s.e.) | +2.39e-03 (+0.8 s.e.) | -4.46e-04 (-0.6 s.e.) | -5.22e-06 (-0.5 s.e.) | -2.28e+00 (-0.2 s.e.) |
| cylinder, onesided (n=5) | old | 2.8479 ± 0.0533 | 1.66e-03 ± 8.68e-04 | 0.1405 ± 0.0051 | 0.02959 ± 0.00047 | 0.0146 ± 0.0001 | 59.2 ± 0.4 (2/5) |
| cylinder, onesided (n=5) | new | 2.8185 ± 0.0422 | 2.36e-03 ± 1.67e-03 | 0.1388 ± 0.0072 | 0.02912 ± 0.00138 | 0.0150 ± 0.0009 | 59.1 ± 0.6 (2/5) |
| | new - old | -2.94e-02 (-0.8 s.e.) | +7.08e-04 (+0.7 s.e.) | -1.69e-03 (-0.5 s.e.) | -4.70e-04 (-0.6 s.e.) | +3.60e-04 (+0.9 s.e.) | - |
| trilobe, multilevel (n=5) | old | 3.2965 ± 0.0283 | 2.36e-04 ± 1.77e-04 | 0.1525 ± 0.0068 | 0.03550 ± 0.00115 | 0.0267 ± 0.0000 | 38.9 ± 15.8 |
| trilobe, multilevel (n=5) | new | 3.2993 ± 0.0315 | 3.51e-04 ± 2.63e-04 | 0.1572 ± 0.0023 | 0.03590 ± 0.00067 | 0.0266 ± 0.0001 | 44.1 ± 18.6 |
| | new - old | +2.80e-03 (+0.4 s.e.) | +1.15e-04 (+0.7 s.e.) | +4.72e-03 (+1.9 s.e.) | +3.97e-04 (+1.7 s.e.) | -9.69e-05 (-1.4 s.e.) | +5.22e+00 (+0.4 s.e.) |
| trilobe, onesided (n=5) | old | 3.0002 ± 0.0553 | 2.25e-02 ± 5.53e-03 | 0.1529 ± 0.0067 | 0.03536 ± 0.00103 | 0.0271 ± 0.0005 | never |
| trilobe, onesided (n=5) | new | 2.9743 ± 0.0432 | 2.35e-02 ± 1.05e-02 | 0.1519 ± 0.0056 | 0.03524 ± 0.00118 | 0.0267 ± 0.0000 | never |
| | new - old | -2.59e-02 (-2.1 s.e.) | +9.44e-04 (+0.2 s.e.) | -1.01e-03 (-0.5 s.e.) | -1.12e-04 (-0.4 s.e.) | -3.61e-04 (-1.5 s.e.) | - |

Five seeds could not see much. The table gives the true difference that this comparison finds with 80 %
probability at the 5 % level (paired, in % of the old value):

| bed | height | ke | overlap_max | overlap_mean |
|---|---|---|---|---|
| cube, multilevel | 13 | 150 | 7.4 | 17 |
| cube, onesided | 5.5 | 79 | 13 | 13 |
| cylinder, multilevel | 2.8 | 59 | 8.4 | 9.1 |
| cylinder, onesided | 4.8 | 223 | 8.3 | 9.5 |
| trilobe, multilevel | 0.8 | 256 | 6.1 | 2.4 |
| trilobe, onesided | 1.5 | 63 | 4.9 | 3.2 |

*Cylinders and trilobes.* No difference is seen above these sizes. The gate hardly acts on them (1.1 to
1.2 points per pair; the share of contacts that the one-sided pass holds goes from 0.523 to 0.525 for
cylinders, from 0.33 to 0.38 for cubes), so they say little about the fix.

*Cubes, more seeds.* An independent repeat ran 12 more seeds with `'onesided'` and 8 with `'multilevel'`, with
the quantities and limits written down before the runs. All seeds together, new against old, 95 % interval
(two-sample test):

| cube bed | seeds | height | ke | overlap_max | overlap_mean |
|---|---|---|---|---|---|
| onesided | 17 | **+1.9 % (+0.6 to +3.2)** | **+58 % (+16 to +99)** | -1.9 % (-6.3 to +2.6) | +1.9 % (-1.8 to +5.6) |
| onesided, the 12 new seeds | 12 | +2.0 % (+0.5 to +3.5) | +65 % (+4 to +127) | -1.6 % (-7.3 to +4.1) | +0.2 % (-4.2 to +4.5) |
| multilevel | 13 | +3.9 % (+0.8 to +7.1) | -12 % (-64 to +41) | -4.4 % (-8.6 to -0.2) | -0.0 % (-4.2 to +4.1) |
| multilevel, the 8 new seeds | 8 | +2.4 % (-0.9 to +5.7) | -14 % (-87 to +60) | -6.9 % (-11.1 to -2.6) | -2.2 % (-7.0 to +2.6) |

So in the default mode cubes move more and stand higher after the fix; the mean overlap does not change.
The same beds without a stabilization pass, where the gate plays no role, have 0.102 ± 0.075 m g d per
grain (8 seeds), as after the fix (0.098 ± 0.038, the same seeds) and not as before it (0.042 ± 0.027):
the low energy of the old code came from holding contacts that move faster than the limit. For `'multilevel'` the
new seeds alone do not confirm the greater height.

Most cube beds do not come to rest (3 of the first 20 do), with the old code or the new one: 0.07 to 0.10 m g d per grain at 400
cubes and about 5 at 4000 (G7). A few short runs of the old code (30 time units) with e = 0, with
40/50 iterations or with the stabilization off lower it but do not remove it. This is not the
fault treated here, and its cause was not looked for. It limits what G4 can say about cubes: the bed
of old and new is a slowly compacting, moving one. The deep pair overlaps (0.14 to 0.20 d, mean 0.03
to 0.04 d) are not in the solver's own `max_overlap`, which stayed near 0.02 to 0.05 d in a cube bed: the
one-way shell detection does not see them.

**G5, impact on a settled bed.** One more grain of the bed's shape hits the bed that the old code
settled, at 5 m/s (29 in the units used) or at 20 times the threshold (0.48). Depth: how far its
centre goes below the position of first contact.

With 3 impacts per case, the number set before the runs, the mean depth of new against old is outside 10 % in 3 of 12
cases with non-spherical grains, in both directions (0.85, 0.88, 1.20). The spread between impacts is as
large as the mean, so 3 impacts cannot decide a 10 % limit; 12 more per case were run:

| speed, mode | bed | impacts | old | new | new/old | defect until stopped: old, new |
|---|---|---|---|---|---|---|
| fast, onesided | cube | 15 | 0.957 | 0.963 | 1.006 ± 0.070 | 3e-01, 4e-01 |
| fast, onesided | cylinder | 15 | 0.773 | 0.708 | 0.916 ± 0.050 | 5e-01, 4e-01 |
| fast, onesided | trilobe | 15 | 0.788 | 0.709 | 0.900 ± 0.076 | 4e-01, 3e-01 |
| fast, onesided | all three | 45 | 0.839 | 0.793 | 0.945 ± 0.039 | 4e-01, 4e-01 |
| slow, onesided | cube | 15 | 0.856 | 0.767 | 0.897 ± 0.071 | -, 5e+02 |
| slow, onesided | cylinder | 15 | 0.703 | 0.709 | 1.010 ± 0.059 | 2e+02, 3e+02 |
| slow, onesided | trilobe | 15 | 0.625 | 0.646 | 1.034 ± 0.056 | 5e+02, - |
| slow, onesided | all three | 45 | 0.728 | 0.708 | 0.972 ± 0.038 | 4e+02, 3e+02 |
| fast, multilevel | cube | 15 | 0.919 | 1.052 | 1.145 ± 0.077 | 4e-07, 6e-07 |
| fast, multilevel | cylinder | 15 | 0.630 | 0.636 | 1.010 ± 0.040 | 2e-07, 3e-07 |
| fast, multilevel | trilobe | 15 | 0.837 | 0.844 | 1.009 ± 0.044 | 3e-07, 2e-07 |
| fast, multilevel | all three | 45 | 0.795 | 0.844 | 1.061 ± 0.036 | 3e-07, 3e-07 |
| slow, multilevel | cube | 15 | 0.603 | 0.571 | 0.947 ± 0.070 | 1e-05, 3e-05 |
| slow, multilevel | cylinder | 15 | 0.410 | 0.401 | 0.976 ± 0.049 | 2e-05, 2e-05 |
| slow, multilevel | trilobe | 15 | 0.336 | 0.343 | 1.019 ± 0.055 | 1e-05, 1e-05 |
| slow, multilevel | all three | 45 | 0.450 | 0.438 | 0.974 ± 0.037 | 1e-05, 2e-05 |

All four pooled ratios lie within 10 % and within 1.7 standard errors of 1. Of the 12 single cases,
9 lie within 10 %; the others are 0.90, 0.90 and 1.15, each less than 2 standard errors from 1. The
pooled comparisons would have seen a change of 10 to 11 % (80 % probability). A single case says less: its
95 % intervals reach from -26 % to +31 %.
A sphere of the same mass in a bed of spheres (old code, 3 impacts) stops at 0.25 d (fast) and 0.36 d
(slow) with `'onesided'`, 0.18 d and 0.11 d with `'multilevel'`: the new code stops no shape earlier
than that.

*Momentum.* Change of the total momentum minus gravity and minus the impulses of the wall contacts,
in units of the impactor's momentum, limit 1e-3:

- `'multilevel'`: 1e-7 to 1e-5 until the grain stops (medians). Over the whole window of 6 time units
  it exceeds 1e-3 in 8 of 192 runs, all slow impacts on one of the three cube beds, 4 with the old
  code and 4 with the new, at most 5e-3. It grows evenly, about 1e-6 per step for 401 grains: round-off
  against a small reference momentum.
- `'onesided'`: 0.3 to 0.5 until a fast impactor stops, for the old code and the new; 0.19 for spheres
  with both. The pass holds the lower grain of a slow contact, so it removes momentum by design. The
  limit of 1e-3 cannot be met in this mode, and the fix does not change that.

**G6, discharge.** 1500 cylinders in a box of 13 d leave through a square opening of 5 d, `'onesided'`,
from the same filled box for old and new; grains per unit time between 20 % and 60 % out. Limit: 5 %.
"Off" is the old code without a stabilization pass, where the gate plays no role.

| seed | old | new | new/old - 1 | off |
|---|---|---|---|---|
| 0 | 8.96 | 8.26 | -7.8 % | 9.14 |
| 1 | 8.73 | 8.06 | -7.6 % | 8.66 |
| 2 | 8.73 | 9.67 | +10.8 % | 8.96 |
| 3 | 9.32 | 8.91 | -4.4 % | |
| 4 | 8.57 | 8.60 | +0.4 % | |
| 5 | 9.22 | 8.26 | -10.4 % | |

The first 3 seeds were set before the runs: mean change -1.6 %, within the limit, but every one of them
is outside 5 %. Three more were added for that reason: -3.3 ± 3.2 % (standard error) over 6 seeds.
No change is resolved: the 95 % interval is -11 to +5 %, and a true change below 11 % would probably be
missed. The rate of the
old code scatters less from seed to seed than that of the new one (0.30 against 0.59). Without the
pass the rate is 8.92 ± 0.24, the same as the old code within the scatter. Cylinders say little here, as
in G4. For cubes in the same box (3 other seeds, CUDA) the change is -2.8 % (-7 to +2).

**G7, cost.** 4000 cubes, CUDA (RTX 5080, a shared machine), 1000 steps, old and new in turn, 5 pairs,
ms per step: `'onesided'` 17.07 ± 0.66 old, 17.02 ± 0.57 new; `'multilevel'` 18.13 ± 0.77 old,
18.55 ± 0.25 new (paired difference 0.42 ± 0.25). No measurable change.

## Summary

- The fault is real: with 2.6 to 2.7 points per pair, 23 to 28 % of the slow contacts of a cube bed were called
  ballistic by the old gate; with 1.1 to 1.2 points per pair (cylinders, trilobes) 2 to 4 %.
- Cubes in the default mode move more (kinetic energy per grain +58 %, 95 % interval +16 to +99) and
  stand higher (+1.9 %, +0.6 to +3.2) after the fix, as they do without a stabilization pass; the mean
  overlap is unchanged. With `'multilevel'` the height is +3.9 % (+0.8 to +7.1), not confirmed by the new
  seeds alone.
- Nothing is seen for cylinders and trilobes, for impacts and for the discharge, within the sizes given
  above: 1 to 5 % in the height of a bed, 59 to 256 % in its energy, 11 % in the discharge, 10 to 11 % in
  the pooled depth of an impact.
- Results of non-spherical grains change in both modes, and those of spheres in `'multilevel'` mode when
  a sphere touches more than one wall: right along the mean normal, 1.41 or 1.22 times too high a limit
  for a sphere that approaches one of the walls.
