# Diagnosis: two defect reports from packings of shaped grains, and the multilevel stabilization (2026-12-22)

Diagnosis only; no source file changed. Code: dem `28739fa`, `host-openmp` prefix, 1-4 threads, no GPU.
Reports: from a packing study of shaped grains, 2026-11-20 and 2026-11-22, made with dem `2b0aebd` (v1.1.0). Its recorded
states are not public: the scripts that replay them (`rep.py` and those that import it) need `DEM_DIAG_REPLAY` set to that
data, everything else runs on its own.
Scripts: `docs/contact_evidence/diag_2026-12/`. The scratch patches used for the probes are in the appendix; none is
applied to a branch. A third question, on the multilevel stabilization, is section 3.

| report | verdict |
|---|---|
| 1. same seed, different packing | **Accepted behaviour, not a defect.** Bitwise reproducible at one thread; from a second thread on, the order of floating-point sums differs by 1 ulp and a colliding bed amplifies it. One nuance: in an over-compressed bed one step differs by the overlap itself, not by round-off. |
| 2. position projection diverges in periodic prism packings | **Real weakness of the overlap projection, not specific to prisms or periodicity.** When the linearised contacts cannot all be satisfied (an over-compressed bed), the over-relaxed projection leaves the deepest overlap *larger* than it found it: exactly `2/(2 - w)` = 4 times the optimum for one body between two walls at `w = 1.5`. Repeated every step this runs away. |

## 1. Seed non-reproducibility

**Reproduction** (`item1.py`; the study's growth protocol, 160 spheres 1200 steps, 60 boxes 1300 steps; sha256 over
positions, quaternions and both velocities at *every* step):

| comparison | spheres | boxes |
|---|---|---|
| 1 thread, twice | bitwise identical | bitwise identical |
| 1 vs 2 threads | first difference step 938, **1.5e-8**, 1 number | first step 549, v only, 7.5e-9 |
| 2 threads, twice | first difference step 940, 6e-8, 1 number | first step 636, w only, 3.7e-9 |
| growth (spheres) | 5e-7 after 5 steps, 5e-5 after 50, order 1 after 100 | 4e-6 after 300 |

The reported "centres differ by ~L" is this growth plus the periodic wrap of the coordinates.

**Refuted alternatives.**
- Uninitialised memory: valgrind memcheck on boxes and spheres (1 thread) reports 0 errors; filling fresh memory
  with three different patterns (`MALLOC_PERTURB_` 0/85/170, mmap off) gives the same bits.
- Unseeded random numbers: none in `src/` (the colouring priority is a hash of the edge index); the study's script seeds its
  own generator.
- Address order: ASLR was on for every one-thread pair, and they agree.
- A data race: the four order-dependent sources below, removed together, give **bitwise equal sphere runs at 1, 2, 4
  and 4 threads**.

**Mechanism.** `CLAUDE.md` names only the contact append. That is incomplete: sorting the contacts
(appendix, patch B) does *not* restore reproducibility. The sources, found by removing them one at a time:
1. contact append, `src/narrowphase.hpp:307, 364` (`atomic_fetch_add` on the count);
2. friction sums at `g = 0`, `src/solver_friction.hpp:253-280` (`atomic_add` of floats);
3. periodic ghost slots, `src/periodicity.hpp:81` (append order sets slot ids, so colours and sweep order);
4. the thermostat's energy sum, `src/integration.hpp:266`.
With all four removed boxes still differ at 4 threads (not at 2). Likely cause, not isolated: the manifold sums of
several contacts, `src/contact_preprocessing.hpp:850-870`.

**A nuance.** The acceptance (register, 2026-09-25) reads "on the level of roundoff errors". One
`relax()` from the same recorded trilobe state, 1 vs 2 threads: 1.2e-7 when the contacts can be satisfied, 7.5e-4 when
they just cannot, **1.9e-2** when the bed is over-compressed. There the last contact swept decides the answer
(report 2), so thread order is visible at the size of the overlap.

**Not tested:** the GPU (out of scope here). The same four sources exist there; "GPU only round-off" is likely.

**Proposed action.** No code change. Correct the sentence in `CLAUDE.md` (four sources, not one). Optional guard: a
ctest that runs a small periodic frictional bed twice at one thread and compares bits (seconds; no risk).
**Users:** identify a packing by its stored file and hash, use `OMP_NUM_THREADS=1` on a host build
when a seed must reproduce.

## 2. Divergence of the position projection

**Case.** 22 trilobes (three fused parallel cylinders, length 3 d; the "prisms"), cubic periodic box L = 5.77 d,
26 iterations, two-way shell detection, about 85 000 contact points; seeds 102-104 (and 108-110) ran away on the GPU. The study
recorded every step of seed 102, so its states can be loaded into today's code.

**Reproduction on `28739fa`, host, 1 thread** (`drive.py`; one run each):

| start | driven by | result |
|---|---|---|
| step 4300 | the study's protocol | runaway after 50 steps (GPU original: 46) |
| step 4330 | `step()` | runaway after 59 steps |
| step 4330 | `relax()` only: no velocities, no thermostat, no growth | runaway after 59 steps |
| step 4300, size x 0.97 | `relax()` only | overlap 0 within a few steps |

So the projection alone is sufficient, and the code-health rounds since `2b0aebd` did not change it.

**Smallest reproduction: one sphere between two planes that are 2a closer than its diameter** (`one.py`; no
periodicity, no copies, no edges). The best possible overlap is a. Measured / theory `2/(2 - w)`:

| w | overlap left / a | theory |
|---|---|---|
| 0.5 | 1.333 | 1.333 |
| 1.0 | 2.000 | 2 |
| 1.5 (shipped) | **4.000** | 4 |

The same at 26 and 200 iterations. Six spheres in a small periodic box, 3-10 % above their jamming size, never settle
either (`mini.py`: steady moves of 0.03-0.5 diameter per `relax()`).

**Mechanism.** The projection is projected over-relaxation on each contact's net push
(`src/solver_position.hpp:534`, `w` = `positionOmega` = 1.5 at `src/particles.hpp:380`). It has a fixed point only if
some displacement satisfies all linearised contacts. Otherwise the pushes grow without bound (their sum reaches
700-8700 lengths after 3000 iterations on 6-12 spheres), each contact in turn is over-satisfied at the expense of its
opponents, and the loop ends at the iteration cap (`src/solve_driver.hpp:574`) in the state left by the last colour.
That state is committed; nothing notices.

That bed is in this regime. Linear program over all contacts, "largest s such that every gap can be >= s"
(`scan.py`, lengths in d; `rot.py` for the rotation column):

| step | best s, translations | with rotations <= 0.05 rad | deepest overlap | sum of pushes |
|---|---|---|---|---|
| 3500 | **+0.0017** | - | 0.0001 | 5e-5 |
| 4000 | -0.0004 | +0.0004 | 0.0025 | 0.14 |
| 4200 (growth ends) | -0.0035 | +0.0006 | 0.016 | 0.69 |
| 4250 | -0.013 | -0.004 | 0.038 | 3.9 |
| 4300 | -0.023 | -0.014 | 0.049 | 7.5 |
| 4330 | -0.040 | -0.028 | 0.089 | 15 |
| 4350 | -0.32 | - | 0.43 | 305 |
| 4400 | -0.48 | - | 0.48 | 12 000 |

From step 4200 on the size is constant, yet the bed becomes steadily less satisfiable: the projection's own moves do
it. Past an overlap of about half a lobe the normals flip (30 of 87 pairs are then unsatisfiable on their own) and the
moves jump to 2 lengths per step.

**Hypotheses tested**

| hypothesis | experiment | outcome |
|---|---|---|
| copies / image fold unstable | satisfiable problems, up to 5 copies: dem vs an exact solver | **refuted**: agree to 4e-6 .. 4e-5 (the stop tolerance) |
| | unsatisfiable: a serial sweep without copies | **refuted**: it amplifies *more* (3-8 x) than dem with copies (2-3 x) |
| a pair touching through two images; wrong minimum image | count in the recorded states | **refuted**: 0 such pairs until step 4342, after the onset; no self contacts |
| too few iterations | 200 instead of 26; 3000 on spheres | **refuted**: same moves, same overlap |
| rotation / time step / thermostat | `relax()` only | **refuted** as a requirement |
| move larger than the detection margin | recorded moves | **refuted for the onset** (0.004-0.065 vs margin 0.173); true once it has run away |
| a single unsatisfiable pair (normals at edges) | per-pair linear program | **refuted for the onset** (0 pairs to step 4300, 1 at 4330); true later |
| over-relaxation 1.5 | w = 1 from 4330 `step`, 4330 `relax`, 4300 protocol | **contributes, not the sole cause**: no runaway in 100 steps (3 of 3), but overlap still rises to 0.32-0.48 |
| contacts unsatisfiable | linear program; shrinking by 3 % | **confirmed** |

*Proved:* the closed form; correctness on satisfiable problems; unsatisfiability before the runaway; relax-only
runaway. *Likely, single runs of a chaotic bed:* the ranking of the remedies below. *Likely:* over-compression comes
from the growth protocol, which backs off only the last growth increment and trusts `max_overlap <= 0.0022`
(the study's script), a last-iteration residual that `CLAUDE.md` warns about; the bed regrew 0.953 -> 0.965 between steps 3500
and 4200.

**Two registered decisions are touched; neither is reversed here.**
- R-B6 (`docs/contact_physics_followups.md`) accepts growing pushes because "tunnelling is an initial-condition
  error". A growth protocol also reaches this state from a clean start.
- R-B4 parks rotation in the position phase until "a non-tunnelled packing with translation-infeasible pairs". At steps
  4000-4200 the *bed* (no single pair) is unsatisfiable by translation and satisfiable with rotations <= 0.01 rad
  (linearised). The trigger is arguably met; that is a design decision.

**Proposed fix**, in this order:
1. **Detect and report** (inert). Expose that the loop ended at its cap with the residual not falling (iterations used
   and final residual are already computed). Risk: none for results.
2. **A small compliance on the accumulated push**, opt-in: replace `C / w` by `(C + e w L) / (w + e w)`. The problem then
   always has a unique bounded solution. Probe with e = 0.05: from step 4300 (protocol) and 4330 (`step`) no runaway,
   and the overlap stayed bounded (peak 0.13 and 0.17, end 0.10 and 0.09) where w = 1 and a displacement cap of
   0.03 d reached 0.25-0.46. Risk: it changes numerics, leaves about e x push of overlap per step in satisfiable beds,
   and needs a design decision on e, the stop tolerance and the MPI agreement gate. It stops the runaway; it cannot
   remove an overlap that has no solution.
3. Not recommended alone: w = 1 (reverses a user-accepted decision, slower, still degrades) and a displacement cap
   (hides the state, overlap still grows).

**Guard tests:** (a) one sphere between two planes: overlap left / a, today 4.000; (b) the six-sphere periodic cell 6 %
above its jamming size: committed overlap bounded over 300 `relax()`; (c) for item 1, the flag is false on a
satisfiable cell and true on (a). All run in seconds.

**Until then, users should:** gate growth on `compute_overlaps()`, not on `max_overlap`; when it stays above the
threshold for a few tens of steps, *shrink by 1-3 % and relax* instead of only undoing the last increment; stop the run
when the committed overlap exceeds about 0.02 d after jamming (a gate of 0.05 d, as the study used, is safe but late); check the final
scale as well as the overlap. The study's admitted beds passed such a gate and are not affected.

## 3. Multilevel stabilization: the coarse step, the stored impulses, and converged regions

Two claims from an independent check of the derivations: (a) after a coarse step the stored
impulses no longer explain the velocities, so the next warm start is poor; (b) a triggered pass also changes regions
that had already converged. Both were shown there by algebra and 1-D Python models only.

### 3.1 Criteria, written before any run (2026-12-22)

Units: speeds in g dt, `V*` = the same step's problem swept without a coarse step until no correction exceeds
1e-3 g dt. Fixed before the runs:

- **(a) Ledger.** Ledger defect `|V - V0 - M^-1 sum J^T lambda| / |V - V0|` after the pass: <= 1 % is
  "small". Next step, from the stored impulses and from zero: residual of the first sweep, and number of sweeps to
  dem's own main tolerance 0.04 g dt. "Poor warm start" is dropped if the stored start needs <= 1.1 x the sweeps of the
  zero start *and* its first-sweep residual is <= that of the zero start. Added: the largest speed after the
  configured number of sweeps (the evidence of the model is mixed between the two measures). Medians over all steps
  that follow a pass; control: steps that do not follow one.
- **(b) Converged regions, with two changes against the first proposal.** Kept: the pass must run in the step; in the converged region max |V - V*| <= 2 g dt.
  Changed: (i) fewer grains than 10^4 (a few thousand, as the coordinator allows); (ii) "extra kinetic energy loss <= 1 % of
  the region's" is used only where that energy exceeds 1/2 m (g dt)^2 per grain, because the energy of a bed at rest is
  itself solver noise. Added: a control with the same number of fine sweeps and no coarse step, because fine sweeps
  alone also move a region. The converged region is separated from the landing one by a wall, so that no contact
  path links them and any change there is due to the global trigger. "Converged": one more fine sweep changes no grain
  of the region by more than 0.04 g dt.
- **Does it matter for a settled bed?** After 100 further steps: yes if the kinetic energy per grain exceeds
  1/2 m (2 g dt)^2 (dem's resting threshold), or the mean height differs by more than 1e-3 d from the run with converged
  sweeps.
- dem has no default number of velocity sweeps (`velocityIterations` = 0); 16 is used, and 4 for comparison with the model.
- Not run: a silo discharge, np > 1, GPU, Poisson restitution.

### 3.2 Set-ups, and what changed after the criteria were written

All: unit spheres (bed: radii x 0.9-1.1), dt = 0.01, g = 10 (dem's statics battery), restitution 0, one thread, one
realization each. Instrumented scratch build (appendix, patch C). Just before a pass its ledger defect is
1e-7..1e-6, i.e. the measurement itself is exact to round-off.

- *Column*: 64 grains landing at 6 g dt. *Bed*: 1600 grains (A) in a 12 x 12 box, settled; 640 grains (B) behind a wall,
  released at 6 g dt. *Lines*: 160 copies of the four-grain counterexample of that check.
- **Change, made after the first runs.** With the overlap projection on (12 iterations) neither column nor bed comes to
  rest. Likely cause: the projection ends with gaps of about 1e-5 d, and the velocity solve ignores an open contact
  (`src/contact_preprocessing.hpp:690`), so grains fall for a step or more. The bed keeps a kinetic energy of 50-500
  (units 1/2 m (g dt)^2 per grain) with *any* stabilization mode, also with 5000 sweeps. "Converged region" and "settled
  bed" then have little meaning. So the bed was run twice: **persistent contacts** (projection off after settling, 1500
  sweeps to rest; the setting of the 1-D model) and **projection on**. The column is reported with persistent contacts
  only. The settled-bed energy criterion is unusable with the projection on; there the modes are compared instead.
- The lines were added because a bed at rest cannot show effect (b).

### 3.3 (a) Stored impulses after a pass

Medians over the steps that follow a pass; "first residual" = largest correction in the first sweep; "sweeps" = to
0.04 g dt; N = configured sweeps. The ratio is the median of the per-step ratios.

| case | passes | defect after | first residual, stored / zero | speed after N sweeps, stored / zero | sweeps, stored / zero | ratio |
|---|---|---|---|---|---|---|
| column, N = 4, multilevel | 3 | **5.4** | 48 / 1.7 | 8.7 / 8.1 | 4067 / 4129 | 0.98 |
| column, N = 16, multilevel | 1 | 3.8 | 60 / 1.8 | 8.0 / 8.0 | 4080 / 4136 | 0.99 |
| column, N = 4, onesided | 3 | 0.40 | 4.5 / 2.3 | 9.0 / 9.0 | 4340 / 4355 | 1.00 |
| bed, mu 0.3, N = 16, multilevel | 37 | 1.0 | 80 / 49 | 51 / 51 | 268 / 382 | **0.70** |
| bed, mu 0.3, N = 16, onesided | 37 | 0.29 | 82 / 49 | 50 / 50 | 267 / 382 | 0.70 |
| bed, mu 0, N = 16, multilevel | 53 | 1.1 | 84 / 56 | 72 / 72 | 229 / 438 | **0.53** |
| bed, mu 0.3, projection on, multilevel | 93 | 1.7 | 94 / 33 | 53 / 53 | 657 / 729 | 0.88 |
| bed, mu 0.3, projection on, onesided | 100 | 1.5 | 179 / 37 | 57 / 57 | 752 / 872 | 0.93 |

The speed after N sweeps is set by the grains still falling, so it hardly distinguishes the starts. Consistent impulses
(3 sweeps in the model) were not tested: they are not available in 3-D.

Switching the warm start off after every pass, 100 steps after the release, bed A:

| setting | with stored impulses | warm start off |
|---|---|---|
| persistent, mu 0.3, N = 16 | energy 5e-5, height change 0 | energy 7e-4, sinks 0.046 d |
| persistent, mu 0.3, N = 4 | energy 6e-5, height change -1e-4 d | energy **23**, sinks **0.18 d** |
| persistent, mu 0, N = 16 | energy 0.55, -0.004 d | energy 0.12, -0.033 d |
| projection on, mu 0.3, N = 16 | energy 60, +0.036 d | energy 46, +0.043 d (no clear difference) |

**Verdict (a): the bookkeeping claim is confirmed; "poor warm start" is only half true.** The stored impulses fail to
explain the velocities by 100-540 % of the velocity change (threshold 1 %), and the first sweep after a pass starts from
a residual 1.5-3 x (bed) or 30 x (column) that of a zero start. But in the median they need no more sweeps than a zero
start, and 12-47 % fewer in the beds; switching them off makes a bed with persistent contacts sink. By the pre-set
criterion the first-residual half fails, so the numbers must be reported rather than the remark dropped. The defect is
not special to `multilevel`: the default `onesided` pass leaves 29-150 % in the beds.
Not measured: the share of contacts at the friction limit with an incomplete ledger.

### 3.4 (b) Converged regions

Four-grain lines (one step; triggered by a distant landing column; the fine sweeps change them by exactly 0):

| outer speed v, g dt | after the pass, mean / min | lines changed | energy lost | same sweeps, no coarse step |
|---|---|---|---|---|
| 0.25 .. 2 | 0.5 v / 0 | 72 % | 50 % | no change |
| 3, 4, 6 | v / v | 0 | 0 | no change |

Bed A, converged grains only (one more fine sweep moves them <= 0.04 g dt), against `V*`; medians over the passes, speeds
in g dt; "control" = the same number of fine sweeps without the coarse step:

| setting | converged | max change, pass / control | max \|V - V*\|, pass / control / before | energy, before / pass / V* |
|---|---|---|---|---|
| at rest (persistent, mu 0.3), 37 passes | 100 % | **0.005** (worst 0.014) / 0.001 | 0.003 / 0.002 / 0.003 | 5.5e-5, unchanged |
| slowly moving (persistent, mu 0), 53 passes | 95 % | 5.1 (worst 9.1) / 0.75 | **4.9** / 1.5 / 1.9 | 0.41 / 0.24 / 0.37 |
| moving (projection on, mu 0.3), 92 passes | 82 % | 7.1 (worst 14.7) / 1.1 | **7.0** / 1.3 / 2.1 | 70 / 64 / 70 |

In the last row half of the converged grains change by more than 0.86 g dt and 10 % end more than 2 g dt from `V*`; the
control has none. In the last two rows A also contains grains that had not converged, so the pass there is not triggered
by B alone.

**Verdict (b): confirmed.** The counterexample occurs in dem as derived. A bed at rest is not affected (0.014 against
the limit of 2 g dt). A converged but *moving* region is: the change exceeds the 2 g dt criterion 2.5-3.5 times, and a
pass removes about 8 % (projection on) or 40 % (frictionless, nearly at rest) of the region's energy, against 1 % and 9 %
for converged sweeps. In every case measured it is extra damping, not extra energy.

**After 100 steps.** Persistent contacts, mu 0.3: all modes and the 5000-sweep reference agree (energy 5e-5 to 9e-5;
height within 1e-5 d at 16 sweeps; at 4 sweeps -1e-4 d multilevel, -3e-4 d onesided). Projection on: energy 60
multilevel, 145 onesided, 501 off, 223 reference; height +0.036, +0.001, -0.073, -0.014 d. These are single runs of a bed
that never rests, so only "multilevel damps most" should be read from them, and that only tentatively. **For a settled
bed neither effect matters; for slow flow (b) can.** A silo discharge is the test that is still needed.
With sleeping on (dem's default) and the projection on, bed A had energy 41 (multilevel), 55 (onesided), 31 (warm start
off): the same picture.

### 3.5 Corrected wording

1. `src/solver_multilevel.hpp:26-28`, replace "so the force-network ledger stays consistent for warm start + the friction
   cone's Coulomb bound" by: *"so a coarse impulse is recorded on the contact that carries it. The impulses that move the
   other members of an aggregate rigidly are recorded nowhere: after a pass the ledger does not reproduce the velocities
   (R-A4; measured defect of order 100 % in landing beds), and inside aggregates the Coulomb bound is in general too low.
   The next warm start is therefore only an initial guess."*
2. `src/solve_driver.hpp:1223-1225` (998-1000 in v1.1.0), replace "so the force-network ledger stays consistent for next
   substep's warm start and the friction cone's Coulomb bound" by: *"so crossing impulses enter the ledger; impulses
   internal to an aggregate do not (R-A4), and the next warm start is an initial guess, not a consistent state."*
3. `docs/solver_details.md:303`, replace "so the ledger stays consistent for the next warm start and the Coulomb bound"
   by: *"so crossing impulses are kept for the next warm start; impulses internal to an aggregate are not recorded, so
   after a pass the ledger under-counts internal loads (and the Coulomb bound with them)."*

(The Coulomb-bound part follows from the bookkeeping; it was not measured.) The same evidence contradicts
`docs/contact_solve_framework.md:300-301` ("the coarse cycle only accelerates: the fine sweep defines the fixed point") and
the comment "only compressed/quasi-static contacts aggregate" (`solver_multilevel.hpp:30-31`): `eligible()` does not test
for compression.

**Fix, if one is wanted** (a design decision; untested): let only contacts that carry an impulse aggregate, which removes
the opening pairs of the counterexample; it does not repair the ledger. Risk: aggregation starves on the first step of a
landing, when no impulse is stored yet. Guard test: `mlline.py` with v = 1 (outer speed kept).

## Appendix: scratch patches (never applied to a branch)

Patch A, projection probes (report 2):

```diff
--- a/src/solve_driver.hpp	2026-12-22 20:57:49.082627056 +0100
+++ b/src/solve_driver.hpp	2026-12-22 21:08:19.972128237 +0100
@@ -31,6 +31,8 @@
 #ifndef DEM_SOLVE_DRIVER_HPP
 #define DEM_SOLVE_DRIVER_HPP
 
+#include <cstdio>
+#include <cstdlib>
 #include <algorithm>
 #include <cstdlib>
 #include <Kokkos_Core.hpp>
@@ -667,6 +669,23 @@
     Kokkos::deep_copy(pc, 0.0f);
   }
 
+  // DIAG (scratch only)
+  if (const char* w = std::getenv("DIAG_OMEGA")) P.positionOmega = std::atof(w);
+  std::FILE* dgf = nullptr;
+  if (const char* d = std::getenv("DIAG_DUMP"); d && *d) dgf = std::fopen(d, "wb");
+  std::vector<float> dgSeed(3 * P.numReal);
+  for (int i = 0; i < P.numReal; ++i) for (int c = 0; c < 3; ++c) dgSeed[3*i+c] = P.posPred(i,c);
+  auto dgState = [&] {
+    if (dgf) for (int i = 0; i < P.numReal; ++i) { float t[3] = {P.posPred(i,0),P.posPred(i,1),P.posPred(i,2)}; std::fwrite(t,4,3,dgf);} };
+  if (dgf) {
+    int hd[4] = {P.numReal, P.numParticles, nc, P.positionIterations};
+    std::fwrite(hd,4,4,dgf);
+    for (int q=0;q<P.numParticles;++q){ int r=P.realIndices(q); std::fwrite(&r,4,1,dgf);}
+    for (int q=0;q<P.numParticles;++q){ float t[5]={P.posPred(q,0),P.posPred(q,1),P.posPred(q,2),P.invMass(q),invMassPos(q)}; std::fwrite(t,4,5,dgf);}
+    for (int c=0;c<nc;++c){ auto k=P.contacts(c); int ab[2]={k.bodyA,k.bodyB}; std::fwrite(ab,4,2,dgf);
+      float t[11]={k.normal.x,k.normal.y,k.normal.z,k.normal.w,k.rA.x,k.rA.y,k.rA.z,k.rB.x,k.rB.y,k.rB.z,k.dist}; std::fwrite(t,4,11,dgf);}
+    dgState();
+  }
   // One position iteration (async residual zero + colored overlap sweep), graph-captured on
   // the single-GPU path like the velocity loops.
   // WO-12: the accumulated, retractable projection (§13.5) at omega = P.positionOmega; the stop
@@ -679,6 +698,7 @@
                            nullptr, posOv, P.posResidual, P.positionOmega);
     if (posCopiesOn)
       foldCopies(space, pcs, P.posPred, {}, {}, {}, P.maxConsensus);
+    space.fence(); dgState();
   };
   // §12 S14: the position phase folds its consensus corrections (|dx| of a local fold or an M
   // sync, absolute like maxOverlap) into its stop vote, exactly as the velocity phase does.
@@ -692,6 +712,12 @@
                                     .posCopiesOn = posCopiesOn,
                                     .posCons = posCons};
   runOverlapProjection(P, nc, hooks, space, posCtx, emitPosIter, syncPos, inv);
+  if (const char* w = std::getenv("DIAG_CLAMP"); w && *w) {
+    const float lim = std::atof(w); float m = 0;
+    for (int i = 0; i < P.numReal; ++i) { float q = 0; for (int c = 0; c < 3; ++c) { float e = P.posPred(i,c)-dgSeed[3*i+c]; q += e*e; } m = std::max(m, std::sqrt(q)); }
+    if (m > lim) for (int i = 0; i < P.numReal; ++i) for (int c = 0; c < 3; ++c) P.posPred(i,c) = dgSeed[3*i+c] + (P.posPred(i,c)-dgSeed[3*i+c])*(lim/m);
+  }
+  if (dgf) { for (int k=0;k<nc;++k){float l=P.posLambdaContact(k); std::fwrite(&l,4,1,dgf);} std::fclose(dgf); }
   // Position-channel Coulomb-bound carry (PGS path): next substep's friction cone sees
   // mu * (velocity-impulse channel + this position-channel load). Without it a jostled bed's
   // bound under-counts the true normal force and stick leaks (measured: 99% sliding wall
--- a/src/solver_position.hpp	2026-12-22 20:57:49.082627056 +0100
+++ b/src/solver_position.hpp	2026-12-22 21:08:19.972128237 +0100
@@ -10,6 +10,7 @@
 #ifndef DEM_SOLVER_POSITION_HPP
 #define DEM_SOLVER_POSITION_HPP
 
+#include <cstdlib>
 #include <Kokkos_Core.hpp>
 #include <vector>
 
@@ -459,6 +460,7 @@
   // posResidual = the pre-WO-12 incremental projection at omega 1 (kernel unit tests only).
   Kokkos::View<float, CpMem> posResidual{};
   float omega = 1.0f;
+  float diagEps = 0.0f;
 
   /// One work item: every contact of position unit u, sequentially in ascending contact index
   /// (a pair's points are a serial Gauss-Seidel sweep inside one item; §4.3). A one-point unit is
@@ -531,7 +533,8 @@
       // G13 mutant 7: over-relaxed WITHOUT retraction (the pre-WO-12 defect: a permanent gap).
       const float lamNew = Kokkos::fmax(lam, lam - omega * C / wTotal);
 #else
-      const float lamNew = Kokkos::fmax(0.0f, lam - omega * C / wTotal);
+      const float eps = diagEps * wTotal;
+      const float lamNew = Kokkos::fmax(0.0f, lam - omega * (C + eps * lam) / (wTotal + eps));
 #endif
       dLambda = lamNew - lam;
       if (dLambda == 0.0f)
@@ -583,7 +586,7 @@
   const FusedSweepCtx* fused = sched.fused;
   CpExec space;
   const PositionContactSweep f{contacts,   invMass,      posPred, quatPred, quatStatic,  invInertia,
-                               maxOverlap, posLambdaAcc, units,   ov,       posResidual, omega};
+                               maxOverlap, posLambdaAcc, units,   ov,       posResidual, omega, std::getenv("DIAG_EPS") ? (float)std::atof(std::getenv("DIAG_EPS")) : 0.0f};
 #ifdef KOKKOS_ENABLE_CUDA
   if (loop) {
     // The device loop's stop residual: the position change under the accumulated projection
```

Patch B, sorted contacts (report 1):

```diff
--- a/src/step_solve.hpp	2026-12-22 20:57:49.082627056 +0100
+++ b/src/step_solve.hpp	2026-12-22 21:23:33.564109422 +0100
@@ -8,6 +8,9 @@
 #define DEM_STEP_SOLVE_HPP
 
 #include <algorithm>
+#include <cstdlib>
+#include <tuple>
+#include <algorithm>
 #include <cmath>
 #include <Kokkos_Core.hpp>
 
@@ -135,6 +138,12 @@
     growContactBuffers(P, 0, static_cast<long>(nc) + nc / 2 + 64);  // 1.5x + slack
     nc = detect();
   }
+  if (std::getenv("DIAG_SORT")) {  // scratch: canonical contact order (host backend)
+    ContactC* c = P.contacts.data();
+    std::sort(c, c + std::min(nc, P.maxContacts), [](const ContactC& x, const ContactC& y) {
+      auto k = [](const ContactC& q) { return std::make_tuple(q.bodyA, q.bodyB, q.normal.w, q.rA.x, q.rA.y, q.rA.z, q.rB.x, q.rB.y, q.rB.z); };
+      return k(x) < k(y); });
+  }
   return std::min(nc, P.maxContacts);
 }
 
```

Patch C, multilevel measurement (section 3):

```diff
--- a/src/solve_driver.hpp	2026-12-22 20:57:49.082627056 +0100
+++ b/src/solve_driver.hpp	2026-12-22 21:41:24.897473236 +0100
@@ -31,6 +31,9 @@
 #ifndef DEM_SOLVE_DRIVER_HPP
 #define DEM_SOLVE_DRIVER_HPP
 
+#include <cmath>
+#include <cstdio>
+#include <cstdlib>
 #include <algorithm>
 #include <cstdlib>
 #include <Kokkos_Core.hpp>
@@ -900,6 +903,60 @@
                               P.constraintCounts, /*averaged=*/false);
 }
 
+// ==== MLD: scratch instrumentation of the multilevel pass (host, single rank; never committed) ====
+struct MldState {
+  std::vector<float> v0, l0;   // pre-warm velocities (6 per body), stored impulses (4 per manifold)
+  bool prevPass = false, pass = false;
+  int levels = 0, iters = 0;
+  long step = 0;
+};
+inline MldState& mld() { static MldState m; return m; }
+inline const char* mldEnv(const char* n) { const char* e = std::getenv(n); return (e && *e) ? e : nullptr; }
+inline std::vector<float> mldGetV(Particles& P) {
+  std::vector<float> r(6 * P.numReal);
+  for (int i = 0; i < P.numReal; ++i) for (int c = 0; c < 3; ++c) { r[6*i+c] = P.velPred(i,c); r[6*i+3+c] = P.angVelPred(i,c); }
+  return r;
+}
+inline void mldSetV(Particles& P, const std::vector<float>& r) {
+  for (int i = 0; i < P.numReal; ++i) for (int c = 0; c < 3; ++c) { P.velPred(i,c) = r[6*i+c]; P.angVelPred(i,c) = r[6*i+3+c]; }
+}
+inline std::vector<float> mldGetL(Particles& P, int nm) {
+  std::vector<float> r(4 * nm);
+  for (int k = 0; k < nm; ++k) { r[4*k] = P.lambdaAcc(k); for (int c = 0; c < 3; ++c) r[4*k+1+c] = P.lambdaT(k,c); }
+  return r;
+}
+inline void mldSetL(Particles& P, int nm, const std::vector<float>& r, float f = 1.0f) {
+  for (int k = 0; k < nm; ++k) { P.lambdaAcc(k) = f*r[4*k]; for (int c = 0; c < 3; ++c) P.lambdaT(k,c) = f*r[4*k+1+c]; }
+}
+inline float mldMaxV(Particles& P) {
+  float m = 0;
+  for (int i = 0; i < P.numReal; ++i) m = std::max(m, P.velPred(i,0)*P.velPred(i,0)+P.velPred(i,1)*P.velPred(i,1)+P.velPred(i,2)*P.velPred(i,2));
+  return std::sqrt(m);
+}
+/// One main PGS sweep (exactly emitVelIter); returns its largest applied correction.
+inline float mldSweep(Particles& P, int nm, CpExec& space, const VelocitySolveContext& ctx) {
+  Kokkos::deep_copy(space, P.maxApproach, 0.0f);
+  solveVelocityPGS(makePGSManifoldSweep(
+                       P.manifolds, velocitySweepBodies(P, ctx.invMassVel, ctx.invInertiaVel, ctx.velOv),
+                       P.growthRate, P.restitutionNormal, 2.0f * P.dt * ctx.gMagP, P.maxApproach, {}, P.lambdaAcc,
+                       P.vn0, Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT,
+                       P.frictionDynamic, P.vt0, P.restitutionTangent,
+                       Kokkos::View<const float*, CpMem>(P.posImpulse), ctx.poissonViews),
+                   nm, ctx.velSched);
+  return readFloat(P.maxApproach);
+}
+/// |V - V0 - M^-1 sum J^T lambda| / |V - V0| over the linear velocities (mass-uniform beds), after the current solve.
+inline void mldDefect(Particles& P, int nm, double& rel, double& mx) {
+  const std::vector<float> v = mldGetV(P);
+  mldSetV(P, mld().v0);
+  warmStartApply(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.lambdaAcc, P.lambdaT, true);
+  const std::vector<float> w = mldGetV(P);
+  mldSetV(P, v);
+  double a = 0, b = 0; mx = 0;
+  for (int i = 0; i < P.numReal; ++i) { double q = 0; for (int c = 0; c < 3; ++c) { const double e = double(v[6*i+c])-w[6*i+c], d = double(v[6*i+c])-mld().v0[6*i+c]; q += e*e; b += d*d; } a += q; mx = std::max(mx, std::sqrt(q)); }
+  rel = b > 0 ? std::sqrt(a / b) : 0;
+}
+
 /// The main velocity phase (docs/contact_solve_framework.md §4.4, §4.5, §13.3): the warm-started
 /// PGS iterations (|g| > 0; fused device loop, CUDA-graph replay or host submission), the g = 0
 /// one-shot coloured GS with rank-level X, or mass-split Jacobi, each to its adaptive stop, and the
@@ -950,6 +1007,24 @@
     Kokkos::deep_copy(P.maxConsensus, 0.0f);
   Kokkos::Profiling::popRegion();
   Kokkos::Profiling::pushRegion("dem::solve::vel");
+  // MLD trials: the same step's main sweeps from the stored impulses and from zero, state restored.
+  if (const char* lg = mldEnv("MLD_LOG"); lg && usePGS) {
+    MldState& M = mld(); ++M.step;
+    const char* ev = mldEnv("MLD_EVERY"); const int every = ev ? std::atoi(ev) : 0;
+    if (M.prevPass || (every > 0 && M.step % every == 0)) {
+      const std::vector<float> sv = mldGetV(P), sl = mldGetL(P, nm);
+      const float gdt = P.dt * gMagP; const char* cp = mldEnv("MLD_CAP"); const int cap = cp ? std::atoi(cp) : 5000;
+      std::FILE* f = std::fopen(lg, "a"); std::fprintf(f, "NEXT %ld prevPass %d nm %d", M.step, int(M.prevPass), nm);
+      for (int arm = 0; arm < 2; ++arm) {
+        mldSetV(P, M.v0); mldSetL(P, nm, M.l0, arm == 0 ? 1.0f : 0.0f);
+        warmStartApply(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.lambdaAcc, P.lambdaT, true);
+        const float vs = mldMaxV(P); float r0 = -1, r = 0, vN = -1, rN = -1; int k = 0;
+        while (k < cap) { r = mldSweep(P, nm, space, ctx); if (k == 0) r0 = r; ++k; const bool c = r <= 0.04f * gdt; if (vN < 0 && (k == P.velocityIterations || c)) { vN = mldMaxV(P); rN = r; } if (c) break; }
+        std::fprintf(f, " | %s vstart %.4g r0 %.4g vN %.4g rN %.4g sweeps %d vconv %.4g", arm ? "zero" : "stored", vs/gdt, r0/gdt, vN/gdt, rN/gdt, k, mldMaxV(P)/gdt);
+      }
+      std::fprintf(f, "\n"); std::fclose(f); mldSetV(P, sv); mldSetL(P, nm, sl);
+    }
+  }
   for (int it = 0; !velLoopDone && it < P.velocityIterations; ++it) {
     ++P.splitStats.velItersUsed;
     if (legacyFriction)
@@ -1052,6 +1127,7 @@
       gOs.launch(space);
     else
       emitOsIter();
+    mld().iters = it + 1;
     const float osRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproach), velCons));
     if (stopsOn && osRes <= vRestS)
       break;
@@ -1317,6 +1393,7 @@
       gMl.launch(space);
     else
       emitMlIter();
+    mld().levels = H.numLevels; mld().iters = it + 1;
     const float mlRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproachQS), velCons));
     if (stopsOn && mlRes <= vRestS)
       break;
@@ -1453,7 +1530,12 @@
   if (usePGS) {
     const float vRestS = 2.0f * P.dt * gMagP;
     const int smode = P.stabilizationMode;
-    if (smode != 0 && hooks.allMax(readFloat(P.maxApproach)) > vRestS) {
+    const bool trig = smode != 0 && hooks.allMax(readFloat(P.maxApproach)) > vRestS;
+    const float trigRes = readFloat(P.maxApproach);
+    const char* lg = mldEnv("MLD_LOG"); const char* bf = mldEnv("MLD_B");
+    mld().prevPass = trig; mld().levels = 0; mld().iters = 0;
+    std::vector<float> vb, lb; if (trig && lg) { vb = mldGetV(P); lb = mldGetL(P, nm); }
+    if (trig) {
       if (smode == 1) {  // ONE-SIDED grounded pass (default): held-lower-side impulses
         stabilizeOneSided(P, nm, hooks, space, ctx, vRestS);
       } else if (smode == 2) {
@@ -1466,6 +1548,24 @@
       if constexpr (Hooks::distributed)
         syncVelocityPhase(P, hooks, ctx);  // final refresh of the stabilization phase
     }
+    if (trig && lg) {
+      const float gdt = P.dt * gMagP; double d1, m1, d0, m0;
+      mldDefect(P, nm, d1, m1);
+      const std::vector<float> va = mldGetV(P), la = mldGetL(P, nm); const float vm = mldMaxV(P);
+      mldSetV(P, vb); mldSetL(P, nm, lb); mldDefect(P, nm, d0, m0); const float vm0 = mldMaxV(P);
+      std::FILE* f = std::fopen(lg, "a");
+      std::fprintf(f, "PASS %ld mode %d res %.4g levels %d iters %d defect_before %.3g after %.3g maxdefect %.4g vmax_before %.4g after %.4g\n", mld().step, smode, trigRes/gdt, mld().levels, mld().iters, d0, d1, m1/gdt, vm0/gdt, vm/gdt); std::fclose(f);
+      if (bf) {
+        auto put = [&](std::FILE* g, const std::vector<float>& x) { std::fwrite(x.data(), 4, x.size(), g); };
+        std::FILE* g = std::fopen(bf, "ab"); int hd[4] = {int(mld().step), P.numReal, mld().iters, mld().levels}; std::fwrite(hd, 4, 4, g);
+        put(g, vb); put(g, va);
+        mldSetV(P, vb); mldSetL(P, nm, lb); mldSweep(P, nm, space, ctx); put(g, mldGetV(P));  // probe: one fine sweep from the state before the pass
+        mldSetV(P, vb); mldSetL(P, nm, lb); for (int k = 0; k < mld().iters; ++k) mldSweep(P, nm, space, ctx); put(g, mldGetV(P));  // control
+        mldSetV(P, vb); mldSetL(P, nm, lb); int k = 0; for (; k < 20000; ++k) if (mldSweep(P, nm, space, ctx) <= 1e-3f * gdt) break; put(g, mldGetV(P));  // V*
+        std::fwrite(&k, 4, 1, g); std::fclose(g);
+      }
+      mldSetV(P, va); mldSetL(P, nm, la);
+    }
   }
 }
 
@@ -1598,6 +1698,8 @@
     }
     computeVn0(P.manifolds, nm, P.bodyPred(), P.realIndices, P.growthRate, P.vn0, P.vt0,
                /*dedupTwins*/ !Hooks::distributed);
+    mld().v0 = mldGetV(P); mld().l0 = mldGetL(P, nm);
+    if (const char* z = mldEnv("MLD_ZERO"); z && (*z == 'A' || mld().prevPass)) mldSetL(P, nm, mld().l0, 0.0f);
     warmStartApply(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.lambdaAcc,
                    P.lambdaT, /*dedupTwins*/ !Hooks::distributed);
     // The warm impulses just moved every owned AND ghost body: the opening (§13.3 step 5)
```
