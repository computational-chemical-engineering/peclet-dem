# dem playbook (overrides the cce-code-health seed by id)

Read the seed first (`plugins/cce-code-health/skills/refactor-loop/playbook-seed.md`, tool pin c5ee4df), then this file.
Read `CLAUDE.md` (settled decisions) before touching any solver file; a refactor never reverses one.
Gate: `PECLET_SUITE=<suite> codehealth gate`; bitwise = `state_hash` on the host/OpenMP build at ONE thread.

## Rules for new code

1. Pass `Kokkos::View`s by value and capture them by value in `KOKKOS_LAMBDA`; never capture `this` in a device
   lambda (copy members to locals first; it is illegal on CUDA only, so the host build will not catch it).
2. Never change the order of kernel launches, fences, or MPI calls; never change a colouring or the Gauss–Seidel
   sweep order. Any of these changes results, at more than one thread or on the GPU even when state_hash agrees.
3. Never introduce or reorder atomics or reductions in a refactor. state_hash runs at one thread, so it cannot see
   ordering changes that only show at more threads.
4. A moved kernel keeps its execution space and memory space (`CpMem`, the same policy); never move work to the host.
5. Name a thing by what it is, never by where it runs: no `Kokkos`/`Device` qualifiers in identifiers.
6. The MPI schedule never branches on rank-local state; every rank makes the same collective calls (CLAUDE.md).
7. Local order is never MPI arrival order (CLAUDE.md, reproducibility trap); keep the existing re-orderings.
8. No environment variable may change a result; algorithm choices are `Simulation` setters.
9. Keep `src/` header-only with `inline` free functions or private structs in the same header; do not add a `.cpp`.
10. Format with the suite venv's clang-format 18.1.8 (dem's CI format job blocks).

## Refactor recipes

| id | smell | when | when not | recipe |
|---|---|---|---|---|
| extract-kernel-phase | long function (`demSolveContacts`, 1160 lines, CCN 261) | a contiguous phase (colouring setup, position projection, velocity solve, restitution, rank-level M/X) reads and writes a nameable set of Views and scalars | the phase interleaves with another phase's launches, or shares many locals that the next phase mutates; the phase needs 10+ inputs (do `launch-params-struct` first) | move the phase verbatim into an `inline` free function (or a private member of the `Hooks` template) in the same header; same launches in the same order, same Views, same fences, same `if constexpr` branches; pass the needed Views by value and locals by reference; the caller becomes a readable sequence of phases |
| launch-params-struct | many parameters (launchers with 14–33 params, mostly Views) | the same group of 4+ Views/scalars travels together through several launchers and forms one concept (e.g. body state, manifold arrays, PGS accumulators) | the group is used by only one function, or a member would need a different memory space | a private aggregate struct holding the Views BY VALUE (trivially copyable, captured by value into device lambdas); default member values reproduce today's default arguments exactly |
| dedup-colouring | duplication (`colorManifolds*` vs `colorContactsIncremental*`) | two colouring routines differ only in the edge source / key | they differ in iteration order, tie-breaking or colour cap handling | one helper parameterized by the edge accessor; prove identical colourings by state_hash and `coloring_conflicts()`; keep the 64-colour cap and hub copies |
| functor-from-lambda | a kernel lambda carrying most of a launcher's CCN | the lambda body has its own branching and a name would explain it | the extraction only moves complexity (see seed: same complexity, new address) or nvcc rejects it | a named functor or `KOKKOS_INLINE_FUNCTION` with explicit by-value View members; build_cuda guards nvcc; the reviewer must agree it reads better |
| host-state-owner | `[&]` host lambdas closing over a long orchestration function's mutable locals (`demSolveContacts` S7 B1–B6) | the shared locals form named concepts (an invariant + its slots, a bank of Views, a sweep plan, mode predicates) | the lambda captures a local that a later phase mutates in place without the owner knowing | give each concept a small owning struct or free function in the same header; the lambdas become calls; same launches, fences and MPI calls in the same order |
| device-helper-extraction | a long `KOKKOS_FUNCTION`/device kernel body (`solveOne`, `hertzWallForces`, `solveVelocityColoredGS`) | a sub-computation with its own name, few inputs, and no register-resident accumulator crossing the seam | the seam cuts an FMA chain (friction/cone arithmetic in `solveOne`), or needs a success-flag out-param | `KOKKOS_INLINE_FUNCTION` free helper in the same header; gate EVERY step with G-sass (S0/S1) AND G-fma (host `-march=native -ffp-contract=fast`, base == head) AND G-branch scenarios proven by a counting build to reach the moved code; G-cuda + G-time only when SASS changes |
| dedup-device-predicate | the same device-side pair filter repeated in several kernels (`matchMlLevelGroups`) | the filter is a pure predicate over by-value Views | the copies differ in tie-break or side effects | a device functor with by-value View members (the file's `MlCoarseSweep` pattern), one instance per kernel |
| guard-clauses | (seed) | host-side setup code only | inside device code where it changes divergence or FP order | as seed |
| replace-temp-with-query | (seed) | host-side scalars only | device code, or anything in a solver inner loop (recomputing can change FP results under contraction) | as seed |
| split-flag-argument | (seed) | a private launcher whose flag selects two disjoint kernels | the flag is threaded from a `Simulation` setter through several levels | as seed |

Evidence from `codehealth stats` over dem-s1..s8 (38 records, 2026-11-15):
- extract-kernel-phase: 12 tries, 11 accepted, 1 gate-fail (build_host); mean drop 7.4, 32 % relocated. Hint: promote.
- launch-params-struct: 5/5 accepted, mean drop 14.2, 0 % relocated (S2; S8 hertzWallForces 24 -> 9 params, solveVelocityColoredGS 20 -> 8). Hint: promote.
  dem-s10 (WO-42, 2026-11-28/29, `runs/dem-s10.jsonl`): 19 tries, 18 accepted, 1 gate-fail (step 3, a
  default-budget G-fma miss, re-applied as step 5 under the 11-29 rule); mean drop 7.5, 0 % relocated. Params
  debt over the WO-42 targets 616 -> 458, debt 1260.7 -> 1100.8, brains 3 -> 3. One vocabulary, Views by value,
  accessors on Particles: `BodyState`/`BodyPred`/`BodyDelta`, `PairLedger`, `CarriedColors` (the incremental
  colourings' key-sorted ledger), `ColorScratch` (bodyWinner/bodyColorMask), `SleepState`; plus the existing
  `VelocitySweepBodies`, `PoissonBankViews`, `ShockPropagation`, `HertzBodies`/`HertzShapes`,
  `VelocityPhaseViews`, `GhostRange`, and `MlManifoldViews` (the coarse sweep's manifold side, next to
  `MlBodyViews`). Every step: bitwise state_hash and G-branch; SASS S0 only (a launcher with several kernels
  renames them all: they match as a multiset of identical bodies, unmatched 0). G-fma is judged at
  `--param=inline-unit-growth=400` on both sides (Desk dem-gfma-rule A): at GCC's default budget 7 of the 19
  tries flipped 2-4 of the 9 cases through TU-wide inlining in dem_bindings.cpp although no XPBD code changed;
  the raised budget gave 9/9 on every step.
  Segment 4 (2026-11-29, branch view-structs-2 off 766e6c1, profile cpp@2 / tool 0.4.1.dev51, steps 20-26):
  7 tries, 7 accepted: solveVelocity (the parked pair, cherry-picked), gatherWarmLambda + updateRestitutionBank
  (`PairLedger` prev/current), hertzShapePairForces (`HertzBodies`/`HertzShapes`), predictVelocity
  (`BodyState`/`BodyPred`/`BodyDelta`, 20 -> 8), generateGhosts (19 -> 10), generateSdf, colorMlLevelManifolds +
  buildContactHierarchy (`ColorScratch`). Every step: gate 13/13 bitwise, SASS S0 only, G-fma at the raised
  budget 9/9 and br-fma 17/17; default-budget G-fma 9/9 on all seven. state_hash does not reach generateSdf:
  a get_sdf_grid sha256 on a periodic sphere bed was compared base vs head on both host builds (identical).
  Under cpp@2: params debt over the WO-42 targets 352 -> 337, debt 1047.6 -> 1022.8, brains 3 -> 3.
  dem-s11 (WO-48, 2026-12-03, branch view-structs-3 off 883528f, `runs/dem-s11.jsonl`): one new struct
  `ContactShapes` {scale, shapeId, shapes, shell, globalScale} (narrowphase.hpp, `Particles::contactShapes()`)
  for detectWallSdf 18 -> 14, detectContacts 17 -> 13, detectBoundary 14 -> 10 params (test call sites one
  commit ahead). `HertzShapes` was not reused: it also holds quat (the detectors take the predicted pose
  separately) and the Hertz-only contactRadiusFrac/hasShapes, which no detector reads. 4 tries, 3 accepted,
  1 gate-fail (mpirun start: PRRTE session-dir collision, re-run passed). Every step: gate 13/13 bitwise,
  SASS 626 common / S0 627 / unmatched 0, G-fma at the raised budget 9/9 and br-fma 17/17, default-budget
  G-fma 9/9, K debt 32.1 -> 32.1. Debt 1022.75 -> 1019.75, brains 3 -> 3. generateSdf left alone: its
  scale/shapeId already come in `BodyState`, so only shapes + globalScale remain (no params gain).
  **When not (cpp@1 only, tool 0.4.0; fixed in cpp@2):** cpp@1 counted a `Kokkos::View` parameter 0 times as a
  capture and the same View unpacked to a local once, so unpacking a kernel with more than 12 true captures
  raised zone-K debt. cpp@2 counts the parameter; unpacking leaves K unchanged or lower (solveVelocity
  K 152.2 -> 151.7). Run the ratchet (it reads the working tree) before building a step. Still left, because
  the remaining parameters form no group of the vocabulary (a one-function bundle is the recipe's "when not"):
  solveVelocityColoredGS, hertzPairForces/hertzWallForces (force/torque), the detectors' pose
  (posPred/quatPred or pos/quat), markCopySeeds/foldCopies (x/w are the position or the velocity iterate), haloPack/UnpackGather,
  haloVelocityM* and haloPackOpeningIncrement (rows/nRows; owner seeds have no peak); also
  `__global__`/`__device__` kernel signatures and anything reachable from dem_bindings.cpp.
- host-state-owner: 6/6 accepted (S7 B1–B6), mean drop 10.5, 0 % relocated; demSolveContacts 87.7 -> 21.2, out of brain.
- device-helper-extraction: 3 tries, 2 accepted, 1 review-reject (G-sass: `hertzWallModuli` turned 4 IMAD.WIDE into IMAD.WIDE.U32); mean drop 2.3.
- device-split-solveone (S7 A1–A3, logged under that id): 3/3 landed, mean drop 13.8; the A2/A3/A4 seams that failed G-fma were not committed (see anti-patterns).
- dedup-colouring: 1/1, drop 24.6. dedup-device-predicate: 1/1, drop 14.0. split-flag-argument: 1/1, drop 53.1 (43 % relocated).
- restructure-split-file: 0/2 (gate-fail: new duplication smell, then no gain once a dedupe had cleared large_file). Do the dedupe first; split only if the size smell survives it.
- functor-from-lambda: no tries.
- S9 (WO-19, Frank: keep the unused shock-propagation path, refactor allowed): a value-type predicate (`ShockGate`:
  up/thr/riseThr + `lowerA`/`lowerB`) shared by both velocity solvers passed every gate bitwise (SASS 625 S0 + 2 S1);
  the brief's enum-returning `staticSide` changed the shock block's SASS in every variant tried (+8/+16 instr.), and
  capturing a struct in `solveVelocity`'s lambda changed fma state_hash (4/9). Unpack a struct into the old by-value
  locals before the lambda. Gain small (debt 1475.6 -> 1468.3, brains 7): the inline if/else skeleton stays.

## Anti-patterns (review rejects)

- **Reordering for tidiness**: any change to kernel launch order, fence placement, MPI call order, colouring or
  sweep order, or lambda capture semantics, even when state_hash agrees (it runs at one thread on the host only).
- **Touching atomics or reductions** (type, order, fusion, split): reject unless the step is explicitly an
  `optimize`-class step with a tolerance gate. That is never part of this refactor campaign.
- **Space migration**: a moved kernel that runs in another execution space or reads another memory space, or a
  `create_mirror_view`/`deep_copy` added or removed.
- **Settled-decision drift**: any change touching a bullet in dem `CLAUDE.md` "Settled decisions" (staged
  symmetric + one-sided contacts, `val − residual` wall sign, SoA Views, copies/mass split, ω_pos = 1.5, Moreau
  restitution, K = 64, the 8·g·dt slip gate, owner-exclusive contacts with reverse accumulation, ...).
- **Defaulted-argument drift**: a parameter struct whose defaults differ from the old default arguments.
- **Public surface change**: renaming or re-signing anything reachable from `src/dem_bindings.cpp`.
- **A phase helper with a parameter list as long as the phase** (seed c5ee4df): S1 step 3 moved a phase into a
  19-parameter helper and gained 0.9 (332.1 -> 331.2). Group the inputs first. The `[&]`-capturing lambdas passed
  into a helper (`voteInvariant`, `withConsensus`) carry caller locals the metric does not count; review checks them.
- **Debt by lambda shuffling**: cpp@0 counts lambda bodies in the enclosing function, so moving a kernel into a
  functor lowers "debt" without lowering complexity. Accept it only when the reviewer agrees the result reads better.
- **Splitting an FMA chain** (S7 A2–A4): on host builds with contraction (`-ffp-contract=fast`), GCC's
  multiply/add pairing depends on function seams, on COMBINATIONS of seams (A3: two seams that pass alone fail
  together), and even on dead locals (removing the unused `eMat` from `solveOne` changed the fma hashes). The
  `-ffp-contract=off` build stays bitwise, so state_hash alone does not see it; G-fma does. Gate per combination;
  expect friction/cone arithmetic to be unsplittable without accepting last-bit drift.
- **Success-flag out-params in device helpers** (`bool row(idx, Row&)`): raised `solveOne` registers 96 -> 128.
  Return the value, or keep the early-out inline.
- **Coverage commits are not refactor steps**: a new test that covers a dead path (S9 `test_shock_propagation`) is
  its own commit before the refactor; refactor-mode forbid (`tests/*`) rejects it and any later call-site update
  there, so gate those steps with a trial config that admits the test file and log them gate-fail (forbid only).
- **Moving uncovered device code**: a seam in a branch no G-branch scenario reaches (counting build = 0) is not
  proven by any gate. Cover it first, or leave it; dead paths (e.g. the shock-propagation block that the caller
  always passes empty) need a decision, not a refactor.

## User-facing round (WO-28, 2026-11-17; the pilot recipe for flow, amr, pnm, voro)
- **Where validation lives**: the binding TU only. A setter bound as `&Simulation::setX` becomes a lambda with
  the SAME parameter names, defaults and return type, which checks and then calls the member. Prove the
  surface unchanged by dumping every `__nb_signature__` before and after and diffing (identical here).
- **Helper pattern** (top of `src/dem_bindings.cpp`): `require(ok, who, name, rule, value)` throws
  `std::invalid_argument` -> ValueError `"<setter>: <param> must be <rule> (<dimension>), got <value>"`;
  thin wrappers `finite` / `positive` / `nonneg` / `restitution_coef` / `poisson_ratio` / `count` take double
  (float promotes exactly); `finite_each` / `positive_each` / `nonneg_each` template over `std::array<T, N>` and
  name the component (`gravity[2]`). Put every loop and compound condition in a named helper: lambdas inside
  NB_MODULE count toward ITS cyclomatic complexity (first cut: CCN 23 -> 33, debt 13 -> 23; helpers: 23, 13).
- **Ranges**: only what the docstring, the solver's use, or physics makes evident (sizes, dt, moduli > 0;
  frictions, skins, tau >= 0; restitution [0, 1]; Poisson (-1, 0.5]). Where a sign or a 0 might be a switch
  (the solver often treats `<= 0` as "keep" or "off"), finite only, and list the question for the user.
- **Probe beyond the audit**: it only probes -1 for names in `positive_tokens`. Try -1/0 on every int count:
  `Simulation(-1)` and `get_sdf_grid((-1, ..))` ABORTED the interpreter (mdspan precondition), unseen by it.
- **Tests**: one table-driven pytest file (`tests/python/test_input_validation.py`, 185 cases): each bad value
  -> ValueError naming the parameter; one valid value accepted, or shown to pass validation by reaching the
  C++ check behind it (RuntimeError) where the fixture is out of reach (analytic tree, MPI).
- **Stub**: `python -m nanobind.stubgen -m peclet.<pkg>._<ext> -o packaging/_<ext>.pyi` against an MPI host
  build; drop build-specific constant values (`execution_space`); stage with `configure_file` + `py.typed`,
  install in the SKBUILD block (amr pattern). amr/core/geom have no sync check: add `test_stub_sync.py`
  (ast names vs runtime, MPI-only names exempt on a non-MPI build). Regenerate AFTER the docstring step.
- **Units**: the audit regex wants a unit word; phrase as "(length units)", "(length/time^2 units)",
  "dimensionless", and say once in the class docstring that units are the caller's consistent set.
- **Doc references**: umbrella and sibling-repo files by their path relative to the citing doc
  (`../../docs/...`, `../../../core/...`; such paths are skipped, not broken); drop drifting line anchors
  into other repos for the function name; a file on a branch as `git show <sha>:<path>`. `build/` resolves only
  where a build/ dir exists on disk (check-ignore --no-index): write `<build>`.
- **Auditing a branch**: api_audit.py reads origin/main; run a scratch copy with the ref as a variable
  (`AUDIT_REF=HEAD`), the stub path set, and `--suite` a symlink farm whose `<pkg>` is the worktree.
- **Traps**: `state_hash.py --save` takes a DIRECTORY; NB_MODULE growth trips `large_file` (nloc > 1000;
  dem 812 -> 1063 here: helpers ~130, wrapped setters ~90, unit text ~30): decide up front where helpers go.
- **Wall clock (TRS2, OMP 1)**: build cold 97 s / incremental 65 s; clang-format 1 s; state_hash 5 s (4 MPI
  cases); ctest 304 tests 269 s (-j1); api audit 7 s; codehealth diff < 1 s; targeted pytest 0.4 s.
