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
  package. Record as an open item.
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
targets T2/T3 if not measured). A draft register entry for `suite/docs/decisions/dem.md`
(decision, rejected alternative, why) as text in the report; do not edit the umbrella.
Report ≤ 30 lines: sha, the gate table, anything you had to stop on. If the design's premises fail
(the SDF minimisation does not reach 0.005, the manifold fields cannot represent a one-point
contact without forking the solver, a consumer of those fields breaks), STOP and report the
evidence instead of choosing another design.
