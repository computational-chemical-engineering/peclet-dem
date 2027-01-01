# Impulsive engine: one refined contact point per manifold (design + work order)

Branch `impulse-point` (worktree `suite/dem-impulse-point`, from dem main bf8bdc4). Date 2026-12-18.
Requested by peclet-papers for paper G3; diagnosis in
`~/Codes/peclet-papers/work/G3/checks/dem_diag/DIAG.md` (read it first; 70 lines).

## 1. Defect

In the `g = 0` one-shot restitution solve, `reduceContactsToManifolds`
(`src/contact_preprocessing.hpp`, the block that forms `normal_sum`, `torque_armA_sum`, `rA_mid`)
turns the active shell points of a pair into one constraint, and `solveVelocityColoredGS`
(`src/solver_velocity.hpp`, `lambda = (-restitution * vn - vn) / wTotal`) applies one impulse. For a
planar target this is exactly ONE point contact at the centroid `r_eff` of the 2–8 shell points that
crossed first. `e` is imposed exactly there (1.6e-7), but `r_eff` is off the true contact point by up
to the shell spacing, so the lever arm and hence the contact-point restitution are wrong:
ellipsoid (1, 0.6, 0.45) on a wall at 30°, target 0.5: |e − 0.5| = 0.089 / 0.023 / 0.0005 for
568 / 2104 / 7456 shell points. Spheres and head-on impacts are exact. Line numbers in DIAG.md are
for f23e623; the code is textually the same on bf8bdc4 but moved (view-struct refactors).

## 2. Decisions (taken by the orchestrating session; NOT open to the implementer)

- **D1 — refine.** The contact point is refined; a shell-density requirement is not the answer.
- **D2 — SDF-based, no shell adjacency.** The contact point of body A against target B is the
  deepest point of A's surface in B:
  `x_c = argmin φ_B(x)  subject to  φ_A(x) = 0`,
  with `φ_B` the wall plane distance or B's SDF, both of which the narrowphase already evaluates on
  device. Normal `n_c = ∇φ_B(x_c)/|∇φ_B|` (wall: the wall normal). At the optimum
  `∇φ_A ∥ −∇φ_B`, i.e. the first-order contact condition (Feng's closest-point pair, eq. 48 of the
  paper cited in DIAG).
  Iteration, started from the current centroid `r_eff` (world point): (i) project onto `φ_A = 0`
  along `∇φ_A`; (ii) tangential step that reduces `P_t ∇φ_B` (P_t = projector onto A's tangent
  plane), with a step length from a secant estimate of the tangential curvature (first step: a
  length scale of the order of the shell spacing or the SDF grid spacing, whichever the code has at
  hand); (iii) re-project. A fixed small iteration count (target ≤ 4 tangential steps; measure what
  the gate needs), no data-dependent loop bounds on device. Rejected: paraboloid fit over active
  vertices plus neighbours (needs shell adjacency, which dem does not carry, and 2–8 active points
  do not determine a paraboloid).
- **Fallback, by construction.** Keep the refined point only if it is valid: finite, `|φ_A(x_c)|`
  below a tolerance, `φ_B(x_c) ≤` the smallest `φ_B` among the manifold's active shell points plus a
  tolerance (the refined point must be at least as deep as what the shell found), and within a
  bounded distance of `r_eff` (a small multiple of the active-set extent or shell spacing). Otherwise
  use `r_eff` exactly as today. Bodies without an SDF (analytic spheres) never enter the refinement:
  their path stays bitwise.
- **Impulse.** Unchanged formula at the new point: `a_A = r_c × n_c`,
  `wSolve = 1/m_A + a_A·I_A⁻¹a_A (+ B terms)`, `vn = (v_A + ω_A × r_c − v_B − ω_B × r_cB)·n_c`
  pre-solve, `λ = −(1+e) vn / wSolve`. Prefer to realise this by writing the manifold's
  `normal_sum` / `torque_arm*_sum` (and `num_points`-dependent factors) so that the existing solver
  kernel sees a one-point manifold at `(n_c, r_c)`; do not fork the solver kernel if that can be
  avoided. Check every consumer of those manifold fields before changing what they hold.
- **D3 — out of scope.** Manifolds with several separate patches (concave or irregular bodies) are
  not clustered here. The refinement converges to one local deepest point; the validity test above
  decides. Record as an open item in the note's §5; do not attempt clustering.
- **D4 — impulsive normal impulse only.** The `|g| > 0` PGS path, the position projection
  (`finalCommit` overlap removal keeps the per-point form) and friction are NOT changed in this
  package. Record as an open item. (Since 2027-01-01 the friction of the one-shot acts at the refined
  point too: it belongs to the normal impulse, `ImpulseFriction`.)
- **No public API, no env var.** The refinement is always on for SDF-shape manifolds in the one-shot
  path. If measurement shows it costs more than 2 % of a step on the perf case below, STOP and
  report; an opt-in switch is a public name and a user decision.

## 3. Standing rules (read `CLAUDE.md` of dem and of `suite/`)

- Device-first and MPI-distributable: the refinement runs in the device kernel, per manifold, on
  the rank that owns the manifold; no host path. A rank-shared body's one-shot fires on its holder
  rank only (existing `gate`); do not change the holding rules or the manifold order/colouring keys.
- Launchers take value structs (`BodyState`, `ContactShapes`, ...) and unpack them to by-value
  locals before each `KOKKOS_LAMBDA`; never capture a struct in a lambda. A new View captured in the
  solveVelocity kernels can raise code-health debt: `.codehealth/ratchet.sh origin/main` must pass.
- Identifiers name what a thing is, never where it runs. American spelling. clang-format.
- Git: this worktree only; stage named paths; commit at each step; NO push, no merge to main, no
  edits outside this worktree (peclet-papers is read-only for you).
- Jobs on TRS2: anything longer than a few minutes through
  `jobrun --cores N --expect SECONDS NAME CMD...` then `jobwait NAME`; set thread counts explicitly;
  `--gpu` for GPU runs; check `jobq` first. Test batteries: `OMP_NUM_THREADS=8 OMP_PROC_BIND=false`;
  MPI ctests in dem need `"-DMPIEXEC_PREFLAGS=--bind-to none"` (space form).
- Build: own build dirs in this worktree; `source ../.venv/bin/activate`; host (OpenMP) tree for
  the gates, CUDA tree (`../extern/install/nvidia-cuda`, `/usr/local/cuda/bin` on PATH) for the
  device check. The G3 harness used `build_g3_host` of the main dem checkout; mirror its configure.

## 4. Gates (numbers; judged by the orchestrator, a miss is reported as a miss)

- **G1 spheres bitwise.** Analytic-sphere cases: `state_hash` identical to bf8bdc4 (use the
  code-health gate's sphere cases or the repo's own hash tests); full host ctest passes with the
  same pass count as bf8bdc4, apart from tests whose reference legitimately moves (list each, with
  old and new number and why).
- **G2 T1 accuracy.** Harness `~/Codes/peclet-papers/work/G3/checks/dem/run_T1_imp_dtref.py` /
  `g3dem.py` (copy what you need into `tests/` or a scratch dir; do not write into peclet-papers).
  Ellipsoid (1, 0.6, 0.45), e = 0.5, θ = 10..80° in steps of 10°: |e_cn − 0.5| ≤ 0.005 at the
  2104-point shell, at dt = 1e-3/8 and 1e-3/32, and the two dt values agree to 1e-3. Report the
  568 and 7456 shells too (no threshold; expectation: error no longer set by shell spacing).
- **G3 head-on and SDF sphere.** Head-on ellipsoid and SDF-sphere rows of the harness change by
  ≤ 1e-6 in e.
- **G4 fallback.** A case where the refinement is rejected (construct one: e.g. a flat-faced SDF body
  landing face-down, where the deepest point is not unique) reproduces the bf8bdc4 result bitwise
  or to round-off, and the rejection is counted (a debug counter readable in a test is enough).
- **G5 MPI.** The existing dem MPI ctests pass at np 1, 2, 4 and the np-vs-serial equivalence tests
  keep their current tolerance.
- **G6 device.** The CUDA build compiles and the T1 θ = 30° row agrees with the host row to 1e-6.
- **G7 cost.** Time per step on an impulsive SDF-shape case of ≥ 10⁴ bodies (use an existing bench
  or example; say which), before and after, host and GPU: ≤ 2 % slower; quiet machine not required,
  but report `uptime` and repeat 3×.
- **G8 unit test.** A new test in `tests/kokkos/` for the refinement itself: ellipsoid SDF against a
  plane at several tilts, refined point within the SDF grid spacing of the analytic support point.

## 5. Deliverables

Commits on `impulse-point`; this note updated in place with a §6 "Results" table (gate, number,
pass/miss) and §5 open items (D3 patch clustering; D4 PGS path and friction; body–body curved
targets T2/T3 if not measured; of D4 the friction of the one-shot is closed since 2027-01-01, §5b). A draft register entry for `suite/docs/decisions/dem.md`
(decision, rejected alternative, why) as text in the report; do not edit the umbrella.
Report ≤ 30 lines: sha, the gate table, anything you had to stop on. If the design's premises fail
(the SDF minimisation does not reach 0.005, the manifold fields cannot represent a one-point
contact without forking the solver, a consumer of those fields breaks), STOP and report the
evidence instead of choosing another design.

## 5a. Implementation choices (engineer, 2026-12-18; each isolated, each reversible)

- **Grid SDF probe bodies only.** A manifold enters when its probe body (contact `bodyA`) is a
  `SHAPE_GRID_SDF` with a shell; analytic shapes (sphere, box, hollow cylinder) and composed
  `SHAPE_SCENE` bodies keep today's path bitwise. Targets: plane, wall SDF (grid or tree), any body SDF.
- **Gradient stencil = one grid spacing per axis** for grid SDFs inside the refinement (the narrow
  phase keeps its eps = 1e-4). Measured on the G3 ellipsoid (96^3 grid): support-point error
  <= 0.21 mm in 3 steps with the h stencil; up to 125 mm (secant diverges on the cell-wise constant
  slope) with eps = 1e-4. On a trilinear field the h stencil is exact for a quadratic.
- **At most 8 tangential steps, ended by a convergence stop** (probe of one grid spacing, then
  Barzilai-Borwein secant steps; stop at the first secant step below 0.01 grid spacings). Until
  2026-12-23 this was a fixed 4 steps. Four are enough when one curvature dominates; with two
  different principal curvatures 4 of 1001 ellipsoid impacts missed their restitution limit. A fixed
  8 without the stop is worse (149 of 1001): past convergence the secant is round-off, reads as flat,
  and the converged point is lost. With the stop, 0 of 1001. Status: stationary start (|P_t n_B| < 1e-4) keeps the centroid; a secant
  curvature below 0.01 / (bounding radius) counts as "deepest point not unique" (flat) and keeps it.
- **Validity bounds:** |phi_A(x_c)| <= h/4; phi_B(x_c) <= min active dist + h/4; |x_c - start| <=
  2 (active-set bbox diagonal + shell spacing estimate R_b sqrt(4 pi / N)). Before refining (review
  F1, §7): the active set's tangential extent (largest distance of an active shell point from the
  centroid, normal to the manifold normal) must not exceed 3 h_shell + 2 sqrt(2 R_b |minDist|),
  else the manifold keeps its centroid (status `kContactPointSpread`). Each rejection carries its
  branch (`Spread`, `OffSurface`, `Shallow`, `Far`, `Flat`, `Stationary`, `Invalid`).
- **Manifold rewrite:** num_points copies of `transformContact` of one synthetic contact at x_c
  (normal = target's normal at x_c, mid-point shift as for a detected contact); num_points and the
  wall-velocity / restitution / friction averages are kept. Wall velocity is still the patch
  average, not evaluated at x_c (moving walls: open item).
- **Not refined:** a manifold with contacts on several walls, a two-way (reverse) contact, or
  contacts whose probe body differs (pairKey merges all walls of a body).
- Diagnostics: `diagnostics.split_stats()` gains `contact_points_refined` / `contact_points_kept`
  (last g = 0 one-shot substep; device counters, read on demand). Three launches per substep (seed
  init with the counter reset, seed per contact, refine per manifold with one counter atomic).

## 5b. Open items

- D3: patch clustering for several separate contact patches (concave / irregular bodies).
- D4: the PGS path (|g| > 0), with its friction, and the position projection still use the per-point
  form. The friction of the `g = 0` one-shot acts at the refined point since 2027-01-01.
- Body-body curved targets (T2/T3, measured, dt = 1e-3/8, 0..90 deg): the refinement is accepted
  (diagnostics: refined 1, kept 0 per impact step) and max |e_cn1 - 0.5| falls 0.090 -> 0.039 (T2),
  0.080 -> 0.068 (T3s), 0.097 -> 0.042 (T3e), but not to the wall level. Cause not established;
  candidates: n_c = grad phi_B at A's deepest point differs from the closest-point pair's common
  normal under overlap (Feng eq. 48 is the pair, not A's point), two-step impact events, the
  harness's contact measure. Needs its own diagnosis before any change.
- SHAPE_SCENE probe bodies (analytic gradient, no grid spacing for the probe step).
- Moving walls: wall velocity at x_c instead of the patch average.

## 6. Results (host-serial harness tree, host-openmp test tree, RTX 5080 CUDA tree)

Updated in place after the review fixes (work order 2, heads 2592830 F1, 6473f28 F3, f43e791 F2).

| gate | measured | verdict |
|---|---|---|
| G1 spheres / battery | state_hash 9/9 cases identical to bf8bdc4 (incl. sdf_shape, mpi np1/np2) at f43e791; ctest 308/308 (bf8bdc4: 304; + contact_point, + python_mpi_contact_point_mpi_np{1,2,4}; the ring pytest runs inside python_tests); no reference moved | pass |
| G2 T1, 2104 shell | max \|e_cn1 - 0.5\| = 5.2e-4 (10..80 deg, dt/8 and dt/32; bf8bdc4 2.7e-2); max \|e(dt/8) - e(dt/32)\| = 3.8e-4; after F1 all 48 rows (3 shells x 8 angles x 2 dt) bitwise = before F1, every row still refined (counters: refined >= 1 in every row, the one kept substep of 2104/50 deg/dt8 is a second event, present before F1) | pass |
| G2 568 / 7456 shell | 3.5e-4 / 3.5e-4 (bf8bdc4 8.9e-2 / 1.2e-2): no longer set by the shell | (report) |
| G3 head-on ellipsoid | 400/1600/6400 shells, 0 and 90 deg: change 0 (bitwise e_cn1) | pass |
| G3 SDF sphere (restated, §7) | grid-SDF spheres at non-aligned orientation: bf8bdc4 0.468..0.4998 (centroid lever arm), now 0.500000 in every row: an intended behaviour change, not a regression | pass (restated) |
| G4 flat face | grid box face down and tilted 0.3 deg: trajectories bitwise = bf8bdc4; counted kept 1 / 2, refined 0 | pass |
| F1 ring | grid-SDF torus (R 0.5, r 0.15), 17 deg about z, tilted 0.01 deg, landing on a plane and on a wall SDF: before F1 refined 2 (vz 0.408, \|w\| 1.58, a rim point); now kept 2, bitwise = bf8bdc4 (vz 0.705435, \|w\| 1.02357) in serial, at OMP 1 and at OMP 8 (3 runs). Exactly flat ring: kept 1 before and after (the hole-centre start already failed), spin at round-off; bf8bdc4 itself varies run to run at 8 threads there (\|w\| 0 / 6e-8 / 1.2e-7) | pass |
| F1 B_irregular (newton_gs, 56 rows) | rock / bean, 0 / 30 deg, free / locked, e 0..1: e_E and E_target bitwise unchanged by F1 (rock refined 279 / kept 0, bean 171 / 0, same counters before); vs bf8bdc4 e_E moves by up to 0.20 (rock) / 0.21 (bean), e.g. bean 30 deg free e = 0.5: e_E 0.8117 -> 0.7233, E_target 0.455 -> 0.636 (the refinement of the previous package; e_cn not used, harness point cloud) | (report) |
| F2 unit test | `test_contact_point`, tolerance hMin/16 = 1.03 mm: plane 0.79 mm (45 cases); analytic sphere target 0.044 mm, both pair orders; GS sweep \|dP\| 6.1e-8, \|dL\| 4.2e-8 at impulse 1.64, e = 0.500000 at the refined point; wall-SDF target 0.31 mm, \|n + n_wall\| 1.4e-7; rejection branches extent / depth / shift / flat with counters (0, 1) and the manifold untouched, surface on `contactPointStatus` | pass |
| G5 MPI | MPI ctests np 1, 2, 4 pass in the battery (tolerances unchanged); new committed `python_mpi_contact_point_mpi_np{1,2,4}`: oblique grid-SDF pair across the rank split, step_mpi bitwise = serial (max diff 0, also at OMP 2, np 2), 1 refined manifold | pass |
| G6 device | T1 30 deg, 2104: CUDA - host = 8.9e-7 (dt/8), 6.5e-7 (dt/32) at f43e791 | pass (margin 1.1e-7) |
| G7 cost GPU (after F3) | 12000 grid-SDF ellipsoids, 2.07 M contacts/step, 175 refined manifolds/step, same start state. Quiet slot (§8): ref-first +2.45 %, new-first +1.92 % (0.9 ms/step); loaded machine: +2.7 % / +0.8 %. The earlier nsys kernel split (0.14 ms/step) MISSED the CUDA-graph-replayed kernels (nsys default `--cuda-graph-trace=graph`): the position loop, 12.5 ms/substep, was invisible to `cuda_gpu_kern_sum` | **miss** as measured (cause below: workload, not overhead) |
| G7 split (2026-12-19, nsys `--cuda-graph-trace=node`, one NVTX range per substep, 3 x 40 substeps per build from the G7 state) | GPU busy per substep: ref 38.84, `nowrite` 39.01, new 39.72 ms (`nowrite` = this head with the manifold write disabled: all three kernels run, result = ref). Fit over all substeps: busy = 2.518 ms x pos_iters + 0.143 ms x [new] + const. The refinement itself: 0.141 ms/substep (3 kernels, 0.34 %), no host stall (GPU idle `nowrite` - ref = -0.10 ms at equal iterations, no extra sync, memcpy, malloc or graph rebuild; graph launches = pos iterations in all builds). The rest: `solvePositionColoredGS` +0.72 ms/substep, because the new trajectory needs more overlap-projection iterations: 5.30 vs 5.01 per substep (+0.29 x 2.5 ms = 0.73 ms) | refinement 0.34 %; the remainder is position-projection work on a different trajectory |
| G7 like-for-like (12 independent start states, seeds 1-6, 8-13, 150 warm-up substeps by the ref build, 50 substeps each) | position iterations new - ref: +0.197 +- 0.097 and +0.150 +- 0.043 per substep (two campaigns; GPU runs are not bitwise reproducible); already in the FIRST substep from an identical state in 4 of 12 states (the refined impulse changes the predicted positions the projection starts from). New also ends with more contacts (+70 of 2.08 M), higher <v^2> (+0.1 %) and lower <w^2> (-1 %) in every state: consistent with the centroid lever arm's spurious spin and under-restitution gone. Expected cost: 0.14 + 0.16..0.20 x 2.5 = 0.54..0.64 ms = +1.3..1.5 % over states; +2.1 % on the single G7 state (+0.29 iterations): matches the quiet +1.9 / +2.45 %. Daytime wall-clock (load 24) is noise-dominated at 1 % | the single-state gate does not compare like with like; the cost is intrinsic to the changed result |
| G7 cost host | same case, OpenMP 8 threads, 3+3 reps balanced (before F3): 2194.8 vs 2201.8 ms/step (-0.3 %) | pass |
| G8 unit test | see F2 unit test | pass |

Code health: `.codehealth/ratchet.sh origin/main` PASS (K debt 0.0 -> 0.0) at f43e791.

## 7. Review fixes (work order 2, 2026-12-18; decisions by the orchestrator, not open)

Reviewer verdict on bf8bdc4..acc899c: land after fixes. Mechanism, conservation, MPI and the
CUDA/host difference were found sound. Three fixes before landing:

- **F1 multi-patch guard (D3 hole).** The validity test accepts a point on ONE patch of a
  multi-patch manifold (grid-SDF ring landing flat at g = 0: centroid in the hole, refinement ends
  on one rim point at a roundoff-chosen azimuth, full impulse there, spurious tilt spin; the old
  centroid was exact by symmetry). Add a rejection (counted as kept at the centroid): reject when
  the tangential extent of the active set (largest distance of an active shell point from the
  centroid, in the plane normal to n) exceeds `3 h_shell + 2 sqrt(2 R_b |minDist|)`. Gates: a new
  test with a grid-SDF ring flat on a wall at g = 0 is bitwise equal to bf8bdc4 and thread-count
  independent (1 vs 8 threads) with the refinement counted as rejected; all T1 rows (three shells,
  10..80 deg, dt/8 and dt/32) are still refined and G2 numbers unchanged to 1e-6; the B_irregular
  harness rows (rock, bean) reported before and after. If T1 active sets exceed the bound, STOP and
  report their measured extent in units of h_shell instead of changing the constant.
- **F2 tests that see the new code.** (a) Unit test: grid-SDF ellipsoid against an ANALYTIC sphere
  target, oracle = exact closest point of the ellipsoid surface to the sphere centre; refined point
  within 1 mm-equivalent (state the tolerance relative to grid spacing, tighter than `hMin`; tighten
  the existing plane tolerance likewise), then one `solveVelocityColoredGS` and check pair ΔP and ΔL
  at round-off and e at the refined point. (b) The wall-SDF target once. (c) One case per rejection
  branch (shift, depth, surface, flat, the new extent test) asserting the counter. (d) The oblique
  SDF-ellipsoid pair across the rank split as a committed MPI ctest (np 1, 2 bitwise to serial).
- **F3 cost.** Fold the count kernel into the refine kernel (one atomic), remove avoidable
  launches/deep_copy per substep, re-measure G7 on GPU with alternating order, >= 4+4 runs, same
  start state. Gate: <= 2 % in BOTH orderings; otherwise report the split (kernel vs launch) and stop.
- G3 (SDF sphere) is restated: grid-SDF spheres at non-aligned orientation were not exact before
  (0.468-0.4998, centroid lever arm) and are 0.5 now: an intended behaviour change. Update §6.
- Re-run G1 (state_hash 9/9, full host ctest count), G5 and G6 after the fixes; update §6 in place.

## 8. Landing state (rewritten in place; 2026-12-19 04:10 CET)

- Desk card `dem-impulse-point-land` signed A (2026-12-18T16:19Z), VERIFIED: land only after a
  quiet-machine GPU timing shows <= 2 %; otherwise do not land and come back.
- **G7 quiet timing, 2026-12-19 02:30Z, job `ip_g7q` (machine quiet, other jobs frozen, RTX 5080,
  12000 grid-SDF ellipsoids, 2.07M contacts/step, 4+4 runs per ordering, a222ffc vs bf8bdc4):**
  ref-first half: ref median 41.74, new 42.76 ms/step, **+2.45 %**; new-first half: ref 41.82,
  new 42.62, +1.92 %; all 8+8: +2.2 %. Run-to-run spread 0.5 ms. **MISS** (gate: <= 2 % in both).
  The cost is real, about 0.9 ms/step. **Cause found (2026-12-19, §6 "G7 split"):** 0.14 ms/step is
  the refinement's three kernels; the other ~0.75 ms is GPU kernel time in the CUDA-graph-replayed
  overlap projection (invisible to the earlier nsys summary), which runs +0.29 iterations/substep
  (2.5 ms each) on the new trajectory. Not an overhead (no readback, fence, allocation or broken
  graph/fused path): it follows from the changed result, so it cannot be removed without changing
  results. Over 12 independent start states: +0.15..0.20 iterations, expected +1.3..1.5 %.
- NOT landed. Open for the orchestrator: the gate (<= 2 % on one start state) measures the
  trajectory as much as the method; a like-for-like form is the 12-state mean or the cost at equal
  iteration counts (+0.34 %). Quiet-slot confirmation: the 12-state campaign (one summary line).
- After landing: write `executed` on the card; send the dem main sha to peclet-papers (re-runs T1)
  and peclet-health (baseline rescan if not done here); remove this worktree.
- 2026-12-19 10:40 CET: Desk card `dem-impulse-point-cost` signed A (09:31Z), VERIFIED by the landing
  session; it supersedes `dem-impulse-point-land`. Condition: the 12-start-state quiet GPU timing
  (slot 20 Dec 01:00Z, job `ip_g7s`) shows a mean cost <= 2 % per step; then merge + push dem main,
  baseline rescan (peclet-health offered to do it given the sha; `codehealth` is not on this PATH),
  umbrella: register entry + CHANGELOG entry (the changelog lives in the umbrella, dem has none) +
  dem pointer, pushed. Above 2 %: do not land, report to hub.
- **G7 on 12 start states, quiet machine, 2026-12-20 01:00Z, job `ip_g7s`** (50 substeps per state per
  build, alternating order, load average 2-3, other jobs frozen): wall +1.08 +- 0.31 % per substep
  (ref 42.59 ms); position iterations +0.173 +- 0.079 per substep at 2.552 ms each; at equal
  iterations +0.148 +- 0.021 ms = +0.35 %. **PASS** against the card's condition (mean <= 2 %).
  The single-state gate of section 4 (G7) stays a recorded miss (+2.45 % / +1.92 %).
- Landing under card `dem-impulse-point-cost` (A) follows this commit.
