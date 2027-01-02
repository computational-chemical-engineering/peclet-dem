# Solver implementation details

What `peclet.dem` actually computes, and where each piece lives. The engine is **header-only
Kokkos + ArborX** under `src/` (compiled as C++; the Kokkos launch compiler routes device code
through `nvcc`/`hipcc` — there are no `.cu` files, the CUDA sources were retired in 2026-06). The
Python module is `peclet.dem`; drive it from Python, there is no C++ main.

`peclet.dem` ships **two contact engines over the same particle SoA** (`src/particles.hpp`):

| engine | entry point | driver | contact model | time step |
|---|---|---|---|---|
| **impulse / XPBD** (default) | `Simulation.step(n)`, `relax(n)`, `step_mpi(n)` | `demSolveContacts` (`src/solve_driver.hpp`) | velocity-level impulses + a position-level non-penetration projection; contacts are hard constraints | set by the collision scale, not by a stiffness |
| **force-based** | `Simulation.step_hertz(substeps)`, `step_hertz_mpi(substeps)` | `demStepForce` + `HertzMindlinLaw` (`src/solve_driver_force.hpp`, `src/solver_hertz.hpp`) | explicit soft-sphere Hertz–Mindlin (Dosta 2024 / LIGGGHTS formulas) | Rayleigh-time limited |

Both engines run the **same sequence single-GPU and distributed**: the MPI form is the same driver
with a different `Hooks` policy (`SoloSolveHooks` vs `MpiSolveHooks` / `SoloForceHooks` vs
`MpiForceHooks`), so there are no drifting copies. See [mpi.md](mpi.md).

Everything below assumes `set_dt(dt)` has been called — every stepper raises otherwise, there is no
default time step.

---

## 1. The impulse step (`demStep`, `src/step_solve.hpp`)

```text
growth ramp                    updateGrowthScales           (growth_rate > 0)
predict                        predictVelocity              gravity + ext. force/torque
freeze sleepers                beginSleepStep, freezeAsleep (sleeping, |g| > 0, no ext. drive)
ghosts                         generateGhosts               periodic band = 2 R_max + margin
broad phase                    findCollisionsArborX / ...Verlet   ArborX BVH over real + ghost
narrow phase                   detectContacts / detectWallSdf
manifolds                      reduceContactsToManifolds    per-pair aggregate
wake / sleep masks             wakeDisturbed, ...           (sleeping)
SOLVE                          demSolveContacts                   §3-§6, shared with step_mpi
commit                         finalCommit                  wrap + write pos/quat
sleep detection                updateSleep                  (sleeping)
thermostat                     applyThermostat              (thermostat_tau > 0)
```

`relax(n)` runs the same pipeline at `dt = 0` and restores the stored `dt` afterwards — overlap
removal only, no gravity, no velocity update, and it is the one stepper that does **not** require
`set_dt`. It is what `step(0.0)` used to be before 1.0.0.

### Prediction — `src/integration.hpp` (`predictVelocity`)

From state $\mathbf{x}_n, \mathbf{v}_n$ and step $\Delta t$:

1. $\mathbf{v}_{pred} = \mathbf{v}_n + (\mathbf{g} + m^{-1}\mathbf{F}_{ext})\,\Delta t$
2. $\boldsymbol\omega_{pred} = \boldsymbol\omega_n + \mathbf{I}^{-1}\boldsymbol\tau_{ext}\,\Delta t$; the
   precession of a body with unequal moments comes with the orientation, after the solve (§9, `freeRotate`)
3. $\mathbf{x}_{pred} = \mathbf{x}_n + \mathbf{v}_{pred}\,\Delta t$, with
   $\mathbf{q}_{pred} = \mathbf{q}_n$ (the quaternion is integrated later, from the *solved*
   angular velocity)
4. all delta buffers (`deltaPos`, `deltaQuat`, `deltaVel`, `deltaAngVel`) and the per-body
   constraint counts are cleared

Gravity defaults to **zero** and there is no implicit floor — `set_gravity((0, 0, -9.81))` and
`add_plane(point, normal)` (or an SDF wall) are the caller's job.

### Periodic ghosts — `src/periodicity.hpp` (`generateGhosts`)

Real particles within `ghostBand = 2 * maxOwnedRadius(P) + margin` (twice the largest **effective**
radius, growth included — not `global_scale` — plus the narrow-phase margin) of a periodic face are
copied, shifted by the box period, carrying the full state including the **predicted** position;
`realIndices` maps each ghost back to its owner so impulses land on the real body. Ghosts are not
integrated, and a ghost's position correction is discarded at commit — which is why the band must
reach the FARTHER partner of every reported pair (`a + b < rA + rB + margin`): with both partners
imaged a wrap pair is two twin manifolds and each body carries half the overlap, exactly like a
pair inside the box. (Until 2026-09-10 the band was one radius: every wrap pair was still detected,
but one with `max(a, b) > R_max` was resolved one-sidedly.) In the distributed step this layer is a
cross-rank gather with the band `rcut + skin` instead.

---

## 2. Collision detection

**Broad phase** — `src/broadphase_arborx.hpp` (`findCollisionsArborX`). An `ArborX` bounding-volume
hierarchy over *every* particle (real + ghost) with half-width $r_i + \text{margin}$
($\text{margin} = 0.1\,r_{max}$); one intersection query per **real** particle emits the
overlapping candidate pairs $(i,j)$, $i<j$, into a buffer guarded by an atomic counter.
`findCollisionsGrow` (`src/solve_driver.hpp`) detects a buffer overflow, grows it 1.5× and re-runs,
so no candidate is silently dropped and the narrow phase can never read past the end.

`set_verlet_skin(f)` (default `0.0`, off; single-GPU, non-periodic only) caches the candidate list
built at $\text{margin} + f\,r_{max}$ and reuses it while nothing has moved more than half the
skin — a **superset** of the true candidates, so the narrow phase yields identical contacts (in a
different order). It composes with sleeping: a frozen bed never rebuilds.

**Narrow phase** — `src/narrowphase.hpp` (`detectContacts`, `detectBoundary`,
`detectWallSdf`). Candidate pairs and boundary planes/SDF walls are verified against the
shape's surface point-shell and its signed distance field: overlap
$d_{eff} = \mathrm{SDF}(\mathbf{x}) - r$, contact if $d_{eff} < \text{margin}$, normal from the SDF
gradient (central difference). Contacts are then reduced to per-pair **manifolds**
(`src/contact_preprocessing.hpp`, `reduceContactsToManifolds`) — aggregate normal, torque
arm, lever arm — which the velocity phase consumes; `contactSlot` keeps the contact→manifold map
the friction bound reads through.

**Two-way shell detection** — `set_shell_detection('one_way' | 'two_way')`, default `'one_way'`
(XPBD engine only: `step`, `step_mpi`, `relax`, `compute_overlaps`; the Hertz engine has its own
pair law and is untouched). The broad phase emits each pair once, $(i, j)$ with $i < j$, and the
one-way narrow phase tests only $i$'s probes — its shell points, or its centre and radius for a
sphere — against $j$'s SDF. A thin rim, wall or edge of $j$ pressed into a flat face of $i$ between
$i$'s shell points is then invisible: on tubes a penetration of 0.0235 went unseen while 0.001 was
reported (`docs/contact_physics_followups.md` F2), and a tube dropped rim-first onto a fixed box
(box shell spacing 0.5, tube wall 0.06) falls straight through it (`tests/python/test_shell_detection.py`).
On the ring gate scene `ring_collide` (27 tubes, 10 steps) the one-way run's committed overlap reads
$2.1\times10^{-5}$ by its own probe but $3.2\times10^{-2}$ — a sixth of the tube wall — measured
two-way; the two-way run holds it to $5.1\times10^{-4}$.
`'two_way'` adds $j$'s shell points against $i$'s SDF for shell–shell pairs, and makes a
sphere–shell pair use only the exact sphere probe whichever index the sphere has. A reverse contact
is emitted in the pair's canonical orientation (bodyA $= i$, normal $=$ outward normal of $j$, lever
arms to the two surface points), so manifolds, position units, the warm-start ledger and MPI contact
ownership see it as one more point of the same pair; sphere–sphere pairs and `step_hertz` are
bit-identical to `'one_way'`. Its normal is a surface normal of $i$ (body A), marked by
`normal.w = 1` (`normalOfA`), so the position phase delta-rotates it with A's predicted rotation;
a forward contact's normal rotates with B's.

*When to enable it:* thin-walled or non-convex shells (tubes, rings, hollow shapes); sharp edges
and corners against faces (boxes, polyhedra, composed scene shapes); large size ratios where the
smaller body's features are finer than the larger body's shell spacing. *Not needed* for spheres
(the sphere probe is exact) or for smooth convex bodies of similar size with dense shells, where
both directions see the same contact.

*Why the two directions are not merged:* where both directions see a contact (convex sides, flat
faces) the extra rows are redundant constraints of the same pair, and the accumulated position
projection has a unique fixed point. Measured on two tubes side by side and two boxes face to face
(overlap 0.02, one `relax`): the residual gap is $+9.8\times10^{-6}$ with both settings, and a
head-on impact at $e = 0.5$ returns $e_{eff} = 0.5000$ with both — no overshoot, no double
restitution, only twice the contact rows.

*Cost* (host OpenMP, 8 threads, `taskset` to 8 cores): the narrow phase of a shell pair does twice
the SDF evaluations, and the solve sees more contact rows.

| scene | narrow phase / step | ms / step | contacts |
|---|---|---|---|
| `ring_collide` (27 tubes, 210 steps, single rank) | 0.22 → 0.49 ms (×2.2) | 2.07 → 2.34 (×1.13) | per-body contact points 124 → 218 |
| 1000 rings (R 0.5, H 1, wall 0.1) poured into a box, state settled one-way | 61 → 116 ms (×1.9) | 161 → 253 (×1.57) | 3.3e5 → 5.0e5 (×1.52) |
| the same pour settled two-way | 69–80 → 161–173 ms (×2.2) | 197–203 → 379–384 (×1.89) | 3.6e5 → 6.0e5 (×1.68) |

The dense ring packing is the representative case: expect up to 2× the narrow phase and 1.6–1.9×
the step where shell–shell contacts dominate; spheres pay nothing.

**Detection is decoupled from the solve.** Both phases run **once** per substep, on the
**predicted** state. The solvers iterate on that fixed contact/manifold list: they do not detect new
contacts, but they *do* re-evaluate geometry (distance, normal, lever arms) against the updated
predicted state every iteration.

### Grid walls

The two solvers take the normal of a grid wall in different ways (d: grain diameter):

- `step`: the slope of the interpolated samples in the cell of the point (`wallGridGradient`; on a node plane
  the mean of both sides, outside the stored box the direction to the box). Exact on flat walls. On a curved wall
  it jumps from cell to cell: on a round wall of radius 10 d it is off by at most 1.1° for cells of 0.5 d, 2.6° for
  1 d and 3.0° for 2 d.
- `step_hertz`: the difference over one cell (`wallSdfGradient`), continuous: 0.01°, 0.04° and 0.11° there.

Where two walls of ONE grid meet, the normal is a mixture near the plane that has equal distance to both.
In `step` a sphere that rests on the floor near a side wall is pushed away from it while its center is
closer than 0.9 d to the wall (cells of 0.5 to 2 d; 0.7 d for 0.25 d), in `step_hertz` up to about half a cell
farther. Floor and side walls added as separate walls have no such mixture.

### Small grains in a large box

A coordinate is a single-precision number: at a distance X from the origin it is rounded in steps of
(0.6 to 1.2)·10⁻⁷ X. What that does depends on X/d, not on the unit of length. Put the origin inside the
box; measured, everything else equal (`tests/python/test_far_from_origin.py` holds the first two lines):

| | X = 100 d | 1000 d | 10 000 d |
|---|---|---|---|
| normal of a grid wall in `step` against that at the origin, 10 µm to 1 m | 0.01° | 0.01° | 0.01° |
| grains through a floor, `step`, 10 µm to 1 m | 0 | 0 | 0 |
| `step`, 160 spheres at rest, time step 2e-3 s for d = 1, g = 10: rms speed / √(g d) (at the origin up to 5e-3) | < 5e-3 | 1e-2 | 7e-2 |
| the same bed, deepest overlap / d | < 1e-4 | 1e-4 | 2e-3 |
| `step`, two spheres collide: change of the velocity after it, median | 1e-4 | 1e-3 | 2e-2 |
| `step_hertz`, the same with v Δt = 1e-4 d | 7e-3 | 7e-2 | wrong |
| `step_hertz`, a sphere on a grid wall, v Δt = 1e-4 d | 2e-3 | 2e-2 | does not move |

- `step`: the rounding of the positions is a motion of about 5e-8 X/Δt, so a bed far from the origin does not
  come fully to rest and does not fall asleep; a smaller time step makes it worse. Good up to about 1000 d.
- `step_hertz` moves a grain by v Δt per step, and that displacement is rounded too: at 10 roundings per step the
  error is about 1 %, at 1 to 2 it is 10 to 80 %, and a grain that moves less than half a rounding (v Δt < 3e-8 X
  to 6e-8 X) along an axis does not move along it at all. Example: beads with Δt = 1e-6 s at X = 1 m move 19 %
  too fast at 0.1 m/s and stand still below 0.03 to 0.06 m/s. Keep v Δt > 1e-6 X for the speeds that matter: a
  longer time step (softer grains) or a smaller box.

---

## 3. The shared solve driver (`demSolveContacts`, `src/solve_driver.hpp`)

Two gates decide which of two regimes the driver runs, and both are read off the *simulation*, not
an environment variable:

- `usePersist = |g| > 0` — with gravity off (growth packing, homogeneous cooling) the driver runs
  the original one-shot colored-GS path. Without friction it is bit-identical to its pre-PGS
  behaviour; with friction it is not (after 1.1.0 the friction belongs to the normal impulse, below).
- `usePGS = usePersist && velocity_solver == 'gauss_seidel'` (the default; the Jacobi A/B lives on
  `sim.diagnostics.set_velocity_solver`) — the full warm-started PGS statics path.

`set_solver_iterations(pos, vel)` caps both loops. **`velocityIterations` defaults to 0** — no
velocity solve, hence no restitution — while `positionIterations` defaults to 10.

**Every per-contact update is one of two forms** (`docs/contact_solve_framework.md` §0–§1): a
**projection-form** update whose target is fixed for the phase (PGS normal, cone, Poisson release,
the overlap projection, every stabilization mode, multilevel, the mass-split `'jacobi'`
diagnostic), or the **event-form** `g = 0` one-shot, whose target is the *current* iterate and
which is applied only while the pair is still approaching. A body touched from more than one place
during a substep — several ranks under MPI, or more than 32 contact edges in one colouring even at
np 1 — is represented by copies: a projection-form phase mass-splits them (`m/k`, `I/k`, mean
reconciliation, conservative at every iterate), while the one-shot instead holds each shared body
exclusively on one rank per sync interval, so the run stays a legal serial Gauss–Seidel order. See
[mpi.md](mpi.md#bodies-updated-in-several-places) for the distributed mechanics and the per-phase
policy table.

---

## 4. Velocity phase — contact dynamics

*Files: `src/solver_velocity.hpp`, `src/solver_friction.hpp`, `src/solver_multilevel.hpp`.*

The manifold graph is **graph-colored once** per substep (topology only, reused across sweeps) and
normal restitution runs as **colored Gauss–Seidel**: colour classes are body-disjoint, so a sweep is
a true sequential projection with no count-averaging softening. `set_incremental_coloring(True)`
(default, single-GPU PGS path) carries surviving pairs' colours across substeps and re-arbitrates
only the new manifolds, forcing a full recolour on the first substep and whenever the colour count
creeps past 1.3× the last full one. **This changes results** — the colouring fixes the sweep order.

Per manifold the sweep computes the relative normal velocity along the aggregate normal
$\mathbf{N}_{sum}$, including a **growth-separation** term
$\mathbf{v}_{growth} = (\mathbf{r}_A - \mathbf{r}_B)\dot g$ so inflating particles push apart;
separating contacts are skipped and periodic duplicates de-duplicated by the
$\text{realA} > \text{realB}$ guard. With effective inverse mass
$w = |\mathbf{N}_{sum}|^2 m^{-1} + \boldsymbol\tau^{T}\mathbf{I}_{world}^{-1}\boldsymbol\tau$ per
body and $w_{total} = w_A + w_B$, the impulse is $\lambda = (-e\,v_n - v_n)/w_{total}$, scattered
atomically as $\Delta\mathbf{v} = \lambda\,\mathbf{N}_{sum}m^{-1}$ and the matching angular delta
through $\mathbf{I}_{world}^{-1}$. Its target depends on the *current* iterate (event form): under
MPI a rank-shared body is held exclusively by one rank per sync interval (a `gate` per manifold,
`docs/contact_solve_framework.md` §1.4) rather than mass-split, so the distributed run stays a
legal serial Gauss–Seidel order and every firing is an exact, non-increasing-energy binary
collision — mass-averaging this update instead compounds restitution (measured 14–18 % kinetic
energy lost per substep on a dense cluster) and is rejected.

On top of that, with gravity on (the warm-started PGS statics path, projection form throughout —
mass-split M under MPI):

- **Persistent contacts.** A pair already in contact last substep is *loaded*, not impacting, so it
  gets $e = 0$ (the impulse still cancels the approach — pure inelastic support). A pile's static
  weight then travels through impulse chains and a settling column actually cools; material/wall
  restitution stays reserved for newly formed contacts. Pair keys are built from `realIndices`
  single-rank and from **global ids** under MPI, so the ledger survives halo rebuilds and ownership
  migration.
- **One row per pair.** On one rank a pair across a periodic side gives two manifolds, (A, image of B)
  and (B, image of A); `step` solves the one whose body A has the lower index. Only that one has a key in
  the ledger (`gatherWarmLambda`); the other one is stored under `~0`, which no search finds. Nothing else
  writes keys. Until January 2027 the other one got the key too, with impulse 0, and half of the loaded
  pairs across a side started each substep from zero (`test_pair_ledger`, `test_periodic_bed.py`): beds on
  slopes crept, and with sleeping off 30 layers sank by 0.9 to 1.3 diameters. 1.0.2 and 1.1.0 have the double
  key too, but there this repair alone brings no improvement: they lose loaded pairs everywhere (`deep_beds.md`).
- **Thin periodic boxes.** Do not use `step` in a box thinner than 2.05 times the largest grain diameter along a
  periodic side (for other shapes: the diameter of the sphere around them). `step` says so once in a `UserWarning`
  (`thinPeriodicSide`); the radius is the one of the last substep, so growing grains are followed. Two things go wrong:
  - *A contact across the side may not be solved at all* (older than the repair above). A grain gets one image per
    axis, across its nearer side, so below $r_A + r_B + 2.1\,R_{max}$ a pair can be seen only as the manifold that the
    solve leaves to its twin. The overlap correction holds the grain in place, but its velocity grows as in free fall. A
    grain pressed on a fixed one: lost at 14 of 160 places of the pair in a box of 1.52 diameters, 1 of 160 at 2.02 and
    at 2.04, none from 2.06 on. Gravity is not needed: an external force gives the same numbers, and an impact without
    either is lost at the same 14 places.
  - *A pair that touches directly and across the side shares one stored impulse* (below two diameters). In beds 1.2, 1.5
    and 1.9 diameters deep 42, 40 and 17 % of the contacts between grains belong to such pairs, and about half of their
    loaded ones start from the impulse of the other contact. Beds of eight layers still come to rest better than before
    the repair (median speed 0.005 to 0.011 instead of 0.016 to 0.047, depths 1.1 to 1.9, g = 10), but one of 244
    slid away as a whole, and at a depth of 1.05 none rests.
  - `step_mpi` takes all images and loses no contact (0 of 160 at the same places, one and two ranks), but it is no way
    out: its keys name the pair only, too, and its beds 1.1 to 1.7 diameters deep keep shaking (median speed 0.05 to 0.12,
    12 starts). It gives the message with the same limit, for the side given to `init_mpi`.
- **Closed pairs.** The solve takes a pair that touches at the start *or* at the predicted end of the
  substep, within $s = v_{rest}\,\Delta t + 10^{-4} R$; $v_{rest}$ is twice the speed that the forces on
  its bodies give in one substep, at least $2 g\,\Delta t$ (`src/contact_reach.hpp`). A pair not predicted
  to overlap is held if it carries an impulse and may close its gap if not (`src/open_contacts.hpp`).
  Without this the overlap projection opens loaded pairs, and deep beds fall through themselves. A loaded
  pair can still leave when its gap adds up to $s$ over several substeps; the bed then moves for a moment.
  Law, measurements and limits: `docs/deep_beds.md`.
- **Warm start.** Each manifold's converged push impulse from the previous substep is gathered by
  pair key and applied up front, re-establishing a static force network in roughly one sweep.
- **Restitution target (Moreau).** Each closed contact's separation-velocity target is
  $-e\,u^-$, with $u^-$ its pre-solve normal velocity, on **every** closed contact with
  $|u^-| \ge 2\,\Delta t\,|g|$ — approaching or already separating. For a uniform $e$ a
  converged substep then changes the kinetic energy by
  $-\tfrac12\frac{1-e}{1+e}\lambda^T W \lambda \le 0$ (zero at $e = 1$). Newton's target (0 for
  a pre-separating contact) created energy whenever such a contact ended up loaded: +13 % in one
  step of a dense $e = 1$ cluster. Decided 2026-09-26 (user; `docs/contact_physics_followups.md`
  §4, WO-C2; evidence `docs/contact_evidence/restitution_law_ab.md`).
- **Restitution model.** `set_restitution_model('newton')` (default) applies per-substep
  restitution with the Moreau target above. `'poisson'` keeps Newton's per-substep targets
  ($-e\,u^-$ on approaching contacts only), whose micro-reflections its bank accounts for, and is
  event-level: a per-pair compression budget is banked and released as a
  budget-capped separation-velocity target during unloading
  (`updateRestitutionBank`), with an orphan-transfer pass settling dead pairs' remaining
  budget onto their endpoint bodies. Only a pair predicted to overlap releases. In a dense, moving
  packing the mode can create energy, at high restitution without bound, and a step under gravity
  with $e > 0$ warns (`docs/deep_beds.md`). Read the instruments with
  `sim.diagnostics.rest_bank_stats()` / `rest_orphan_stats()`.
- **Resting threshold.** Below roughly the speed one substep of free fall gains
  ($2\,\Delta t\,|g|$) a contact is treated as RESTING and bounces with $e = 0$ — the dense-pile
  energy-bomb guard.
- **Friction.** In the PGS path the Coulomb cone is inside the sweep, bounded by
  $\mu\,($velocity-impulse channel $+$ position-channel load$)$; the position-channel carry
  (`commitPosImpulse`, end of the step) is what keeps stick from leaking in a jostled bed.
  Without gravity the one-shot fires one normal impulse $J_n$ per approaching pair (restitution
  included), and the friction belongs to that impulse (`ImpulseFriction`, `src/solver_friction.hpp`):
  $\mathbf J_t = -\min(1,\ \mu J_n / |K^{-1}\mathbf v_t|)\,K^{-1}\mathbf v_t$, in the same visit, at the
  same contact point, equal and opposite, with its torque. $\mathbf v_t$ is the sliding velocity of
  the contact point after the normal impulse and $K$ the $2\times2$ response of that velocity to a
  tangential impulse; $K^{-1}\mathbf v_t$ stops the sliding. For spheres this is the rigid-body result
  of an instantaneous impact. A pair that does not fire gets no friction, whatever its gap, and the
  friction never raises the energy. Walls: the same, relative to the surface velocity of the wall.
  For bodies that are not spheres the friction of a *sliding* contact does not point straight against
  the sliding, because $K^{-1}\mathbf v_t$ is not along $\mathbf v_t$. Its size is right ($\mu J_n$). The
  angle between the two, in random impacts on a plane: ellipsoid 2:1.4:1 median 5, largest 14 degrees;
  cube 3 and 22; ellipsoid 4:1:1 11 to 14 and 30; box 4:1:1 13 and 42. The cone solve under gravity
  gives a median of 3 degrees for the ellipsoid 4:1:1, so the two routes differ for long grains.
  A lasting contact that sticks is iterated until the sliding is the rounding of the velocity. The
  normal part is therefore taken out of $\mathbf v_t$ twice before it is normalised; taken out once, what is
  left points along the normal, and its sideways part is noise or 0/0. A held body (no mass)
  that turns about one axis moves its contact point along one line only, and $\mathbf K$ has no inverse:
  its friction points straight against the sliding, at most $\mu J_n$.
  The tangential restitution is not used without gravity; a step says so once in a `UserWarning` when
  there is a friction. Gates: `tests/kokkos/test_impulse_friction.cpp`, `tests/python/test_impulse_friction.py`,
  `tests/python/mpi/test_impulse_friction_mpi.py`. Up to 1.1.0 a separate pass took the bound from
  every listed pair in every iteration, touching or not, without the restitution: 0.64 to 5.9 times
  the right impulse in one collision, depending on the gap at the start of the step.
  The Jacobi A/B keeps that pass (`computePlaneLoad`, `accumulateNormalImpulse`,
  `countFrictionContacts`, `solveContactFriction`): one count-averaged sweep on settled state, a raw
  sync between ranks. It acts at the contact's midpoint and rotates the inverse inertia to the world
  frame ($R\,\mathbf{I}^{-1}\,R^T$). Its friction depends on the gap: a diagnostic, not a law.
  A frictional **wall** rubs even when the body-body material is frictionless; the default body-body
  material is frictionless.
- **Adaptive stop.** `maxApproach` records the largest *applied* correction; the loop ends when it
  falls below a tolerance well under the resting floor (meaningful increments are $\sim g\Delta t$,
  one chain link per sweep — stopping at the resting floor starves deep chains, measured: a
  113-layer pile plateaued at $v_z \approx -5$). `positionIterations`/`velocityIterations` are the
  caps. Distributed, the residual is `MPI_Allreduce(MAX)`-ed so every rank breaks together.
- **Colouring never falls back.** The graph coloring never forces a colour past 64: a vertex with
  more than 32 active edges is split into local mass-split copies (round-robin over its edges) and
  the phase is recoloured, which is guaranteed to place every edge (the palette lemma,
  `docs/contact_solve_framework.md` §1.6). A manifold the colouring still cannot place after that
  is an invariant violation and throws — the old count-averaged-Jacobi fallback for
  interpenetration degree > 62 is gone.

### Stabilization pass

The main sweeps are fully **momentum-conserving** (Guendelman staged solve, side flags zero), so
impact, discharge and shear see correct physics. Only if they leave an unconverged residual — a
collapsing column needs about one sweep per layer to carry its weight to the floor, which is
unaffordable — does the stabilization pass run, selected by `set_stabilization(mode)`. Every mode
is a projection-form update (mass-split M under MPI):

| mode | what runs |
|---|---|
| `'off'` | no pass — pure symmetric PGS: exact ballistic response, but a deep column mid-collapse cannot be arrested within the iteration budget |
| `'onesided'` | **default** — grounded held-lower-side impulses: arrests any collapse, at twice the main iteration budget, but is a momentum sink |
| `'multilevel'` | the GraphMG pass (see below): momentum-conserving transport acceleration |

The one-sided pass never pushes a sleeper (`computeSideFlags`): a pair whose upper grain sleeps stays
symmetric, a sleeping lower grain may be the held side. The impulse that stops a sleeper of the mass
`m / immovable_frac` against a held grain is that many times too large. The sleeper's motion is
discarded, but the impulse stays in the pair ledger, and the next warm start applies it to both grains:
an awake grain 37 times lighter got a kick of 2600 m/s in a bed where nothing fell faster than 6 m/s.

Two further **measurement** modes live on the developer tier, `sim.diagnostics.set_stabilization`:
`'escalate'` (plain symmetric colored sweeps up to 256 — provably correct, and the sweep count it
needs bounds what the other passes must deliver) and `'ordered'` (level-ordered symmetric sweeps
from a height-from-floor BFS; measured insufficient for deep columns, kept for A/B).

**Multilevel (GraphMG)** — `src/solver_multilevel.hpp`. Greedy pairwise aggregation over the
*quasi-static* contact graph builds super-bodies; fine manifolds crossing aggregate boundaries are
re-solved with the **aggregate** masses and inertias, so a supported chain's genuinely huge inertia
plays the role the held lower side faked and one coarse impulse drains a whole column — while every
impulse stays symmetric. The super-bodies are **rigid 6-DOF aggregates**
(`docs/contact_physics_followups.md` §2): the coarse state $(V_g, \Omega_g)$ is the mass/inertia
projection of the fine state onto rigid motions ($V_g = \sum \mu v / M_g$,
$\Omega_g = I_g^{-1} \sum [\mu\, d \times v + J \omega]$, with $d$ a member's offset from the
group's centre of mass and $I_g = \sum [J + \mu(|d|^2 \mathbb{1} - d d^T)]$, built in double once
per hierarchy); a crossing row carries the angular arms $T_A = \tau_A + d_A \times N$,
$T_B = \tau_B - d_B \times N$, so each coarse impulse is the fine manifold's own, applied at its
contact points; and the prolongation is the rigid motion $\delta v = \delta V + \delta\Omega \times d$,
$\delta\omega = \delta\Omega$. Linear and angular momentum are therefore exact (to float) and the
kinetic energy never rises in a coarse step. Translation-only aggregates (before 2026-09-26) are the
limit $I_g^{-1} \to 0$; they lost angular momentum $(X_A - X_B) \times J$ per crossing impulse
(`hub_ml` dLvel 3.0e-3). Named consequences: frictionless sphere spins couple to aggregate rotation
in this mode, and aggregation never crosses a periodic wrap (a periodic image never merges;
crossing manifolds may still wrap). Ballistic pairs
(pre-solve normal speed above $8 g\,\Delta t$) never aggregate, so an impactor keeps its fine-level
physics and its rebound; the same test keeps a pair symmetric in the `'onesided'` pass. The stored
`vn0` is $v \cdot \sum_k n_k$ over the manifold's points, so both tests read
$|v_{n0}| > 8 g\,\Delta t\,|\sum_k n_k|$: the decision does not depend on how many points a face
contact has. A sphere in an edge or a corner of walls has one manifold with two or three normals; if it
approaches only one of these walls, its limit is 1.41 or 1.22 times higher
(`docs/gate_multipoint_2026-12.md`). Coarse $\lambda$ shares the fine accumulator, so
crossing impulses are kept for the next warm start; impulses internal to an aggregate are not
recorded, so after a pass the ledger under-counts internal loads (and the Coulomb bound with them;
measured, `docs/diagnosis_2026-12.md` §3). Its stop criterion is the **quasi-static** residual
(fine corrections on contacts with $|v_{n0}| \le 4 v_{rest}\,|\sum_k n_k|$, plus every coarse
correction): the
full residual is dominated by ballistic contacts in flowing scenes, and gating on it burns the whole
extra budget every substep (an over-convergence brake on discharge, measured −7 %).

A mass-split hub's `s` copies are folded to one value before the coarse cycle and re-seeded after,
so between folds they move together; the coarse cycle must then treat them as **one** vertex
carrying their *combined* mass `a·m/k` (the true mass `m` at np 1, where `a = k = s`), never each
copy's own split mass `m/k` — else the coarse impulse under-counts the body's inertia by a factor
of `s` and momentum leaks at every cycle (`docs/contact_solve_framework.md` §13.2).

---

## 5. Re-integration

*File: `src/integration.hpp` (`applyVelocityAndPredictPosition`).*

The solved velocity is **persisted as the new state** and used to re-predict the position:

1. $\mathbf{v}_{n+1} = \mathbf{v}_{pred}^{solved}$ (into both `vel` and `velPred`)
2. $\mathbf{x}_{pred} = \mathbf{x}_n + \tfrac12(\mathbf{v}_n + \mathbf{v}_{n+1})\Delta t$
3. the quaternion is advanced from the *solved* angular velocity and renormalised; a body with unequal
   moments turns freely for $\Delta t$ (`freeRotate`, §9), which changes its angular velocity too

So the contact-resolved velocity does feed the position state.

---

## 6. Position phase — overlap removal

*File: `src/solver_position.hpp`.*

Pure geometric projection: no dissipation, no velocity impulses. A contact pair with more than one
contact point (rings, hollow cylinders) is coloured and swept as one **unit** — every point of the
pair, in original-index order, inside one colouring edge and one work item — instead of per point;
a single-point unit is today's exact edge and arithmetic, so spheres and analytic walls stay
bitwise, while a ring bed's colour count drops from 79–613 per-point edges to about 5–20 pairs
(`docs/contact_solve_framework.md` §4.3). Beyond that the **contact** graph (of units) is coloured
once, with the same incremental-colouring policy as the velocity phase, and
`solvePositionColoredGS` sweeps it as colored Gauss–Seidel. For a contact between $A$ and $B$
(or a static wall) the linearised non-penetration constraint on the surface points is

$$ C(\mathbf{x}) = (\mathbf{p}_A^{surf} - \mathbf{p}_B^{surf})\cdot\mathbf{n} \ge 0 $$

evaluated with the lever arms and normal delta-rotated from the static frame to the predicted one
(each with the rotation of the body whose surface it belongs to)
($C \ge 0$ ⇒ inactive, skipped). Contacts are rigid (compliance 0), so

$$ \Delta\lambda = \frac{-C(\mathbf{x}_{pred})}{\tilde w}, \qquad
   \tilde w = m_A^{-1} + m_B^{-1} $$

applied as $\Delta\mathbf{x} = \mathbf{n}\Delta\lambda\,m^{-1}$ — **translation only**: the phase
never rotates a body (overlap removal stays decoupled from the velocity update), so the diagonal
is the translational effective mass of the solve views ($m^{-1}$ is the mass-split $k\,m^{-1}$ of a
copy; a wall side contributes 0). Before WO-B1 (2026-09-26,
`docs/contact_physics_followups.md` §3.3) $\tilde w$ also carried a rotational term
$(\mathbf{r}\times\mathbf{n})^{T}\mathbf{I}^{-1}(\mathbf{r}\times\mathbf{n})$ for a rotation that was
never applied, built from a world-frame arm and body-frame inertia (not frame-indifferent), which
overstated the stop metric by $\tilde w/(m_A^{-1}+m_B^{-1})$ (~2.4, up to ~5.6, on tube rows). The
fixed point does not depend on $\tilde w$ — it is a per-row relaxation — so converged positions are
unchanged; finite-iteration results of non-spherical bodies and **spinning** spheres (whose
delta-rotated arm gives $|\mathbf{r}\times\mathbf{n}| \sim R\,\omega\,dt$) changed with it, while a
non-spinning sphere's term was below half an ulp and it stays bitwise.

The loop stops once the deepest penetration falls below `posTol = 1e-4 * base_radius *
global_scale` (~0.01 % of a radius), capped at `positionIterations`; distributed, that residual is
Allreduce-MAXed too. Selecting the Jacobi A/B (`set_velocity_solver('jacobi')`) runs the whole
phase through the older **Jacobi** form of the same projection (`solvePosition` +
`applyUpdates`), but this is now **mass-split**, not count-averaged: every contact is its own
copy, solved against `m/count`, and the true-mass deltas are summed with factor 1
(`docs/contact_solve_framework.md` §3.1). The colouring's own count-averaged fallback for
uncoloured leftovers is gone; a vertex above 32 active edges gets local mass-split copies and is
recoloured instead (above), and an edge still uncolourable after that throws.

**Accumulated, retractable projection (WO-12, 2026-09-26; USER decision).** Each contact keeps
its net position push $\Lambda \ge 0$ (`posLambdaContact`, zeroed per substep) and every sweep
projects it, $\Lambda' = \max(0,\ \Lambda - \omega_{pos} C / \tilde w)$, applying the change
$d = \Lambda' - \Lambda$ — which may be negative, so an overshoot is pulled back. This is projected
SOR on the accumulated multiplier (the velocity phase's PGS form, in positions): over-relaxation is
legitimate, $\omega_{pos} = 1.5$ on every contact (np 1 included) without gravity and 1 with it
(cut off at the iteration limit, 1.5 leaves alternating gaps and overlaps that open loaded pairs,
`docs/deep_beds.md`; the converged answer is the same), and the fixed point is the unique
least-displacement solution, so the converged positions agree across rank counts (measured:
$\max |x_{np N} - x_{np 1}| \le 4.7\times 10^{-5} R$ at np 2/4/8, gated at $10^{-4} R$; the
non-accumulated POCS it replaced differed by $10^{-2} R$). The stop is the position change
$\max |d|\,\tilde w$ below $10^{-4} R$ — the true relative position change of the pair —
(retractions included); `max_overlap` stays the largest
violation seen. At $\omega = 1.5$ dense clusters converge in 2.9× fewer iterations than
the old $\omega = 1$ projection (34 vs 97). The superseded form — applied only while $C < 0$, never retracted, hence
never over-relaxed ($\omega = 1.5$ on it left a permanent gap of $(\omega_{eff}-1)|C|$, §13.1) —
survives only as the kernel unit test's reference. The velocity phase's PGS
normal keeps its over-relaxation hook (its multiplier is accumulated and clamped, so an overshoot
there is legitimately retractable).

> `sim.max_overlap` is this loop's **last-iteration residual**, so it under-reports the committed
> overlap. Contacts between two sleepers or a sleeper and a wall are not in the loop; their overlap
> is added after it (`recordFrozenOverlap`). `sim.compute_overlaps()` re-runs broad + narrow phase on the committed state and is the
> honest measurement.

---

## 7. Commit, sleeping, thermostat

`finalCommit` (`src/integration.hpp`) wraps the resolved predicted position into the domain on
periodic axes and commits it with the integrated orientation. The velocity is **not** re-derived
from the position change — it was already set in §4/§5.

**Island sleeping** (`src/sleeping.hpp`, `set_sleeping(...)`, default **on**; requires gravity,
no external force/torque and no wall with a surface velocity). It is not part of the distributed step: under `step_mpi` nothing falls
asleep, and the first call says so once, on rank 0. A grounded real body whose motion stayed below
`threshold_scale ×` the resting floor for `consecutive` substeps is put to sleep (velocity zeroed,
integration skipped). A manifold with both endpoints asleep (a static wall counts as asleep) drops
out of the colouring, the sweeps and the multilevel hierarchy, so a fully settled bed collapses to
the broad/narrow-phase floor. A sleeper's inverse mass and inverse inertia are multiplied by
`immovable_frac` for the solve (0.01 by default, 0 = exactly immovable). The motion a sleeper gains
there is not kept: it stays where it fell
asleep, because its contacts with walls and other sleepers are not solved and would not push back.
Waking is then a physics decision — a fast approaching neighbour, and optionally a lost contact
(`wake_on_lost_contact`). The external forces and torques are read at the start of every substep
(`beginSleepStep`), whether they came through a setter or through `get_external_forces_view`: while
any body carries one, nothing sleeps, and the sleepers wake before the predictor. A substep without
sleeping (also `step_hertz`, `step_mpi`) wakes
every body, so none is left frozen where such a step moved it. All sleepers also wake when the caller
writes the position, orientation, velocity or spin of any body, asleep or awake (a setter or a
zero-copy view; found by comparing with the state the last substep left, `outsideChanges`), and when
it changes what they rest on: gravity, the domain and its periodicity, sizes and growth, masses,
inertias, shapes, friction, a new wall or plane, the position or the surface velocity of a wall.
Writing back the present state, gravity, domain, scales, inverse masses, material ids or growth
factor wakes nothing. While a wall has a surface velocity (`set_wall_velocity`) nothing sleeps, and a
bed with a wall that is moved in every step does not sleep either.

In a coupled run the drag is such a force: the bed stays awake as long as any grain carries a force
that is not exactly zero. After a run with gas it therefore does not sleep until
`clear_external_forces`.

One case stays approximate by design: a neighbour slower than `wake_scale ×` the resting floor
(`80 dt |g|` by default, 0.78 m/s at `dt` = 1 ms) does not wake a sleeper, which then stays where it
is, however heavy the neighbour. A faster one wakes the grain it meets and no other, so a hit
does not travel through touching sleepers: a row of five on a floor (friction 0.1), hit at its end at
2 m/s, stays where it is instead of sliding 0.45 grain diameters, for any `wake_scale`. Where slow
pushes, or a push through a row or a pile, matter, use `set_sleeping(False)`.

**Berendsen thermostat** (`applyThermostat`): with `thermostat_tau > 0` the linear and
angular velocities are rescaled at the end of the step (the packing-annealing protocol uses it). The
temperature is that of all bodies, on all ranks.

---

## 8. Execution policies — what changes results and what does not

| switch | tier | effect |
|---|---|---|
| `set_cuda_graphs(enabled)` | `diagnostics` | CUDA-graph capture + replay of each solver iteration loop; the step is host-submission-bound (measured ~3300 launches / ~11 ms per step at 25 k), replay collapses that into one. **Bit-identical**, inert off CUDA and on the distributed step. |
| `set_fused_sweeps('auto'\|'on'\|'off')` | `diagnostics` | a whole colour sweep — and where eligible the whole adaptive loop — as ONE kernel behind software grid barriers (`src/solver_fused.hpp`). `'auto'` uses it exactly where graph replay is unavailable. **Bit-identical**. |
| `set_velocity_solver('gauss_seidel'\|'jacobi')` | `diagnostics` | selects the colored-GS or the mass-split Jacobi diagnostic (velocity and position both; conservative, more dissipative than Gauss–Seidel at a fixed iteration count). **Changes results.** |
| `set_incremental_coloring(enabled)` | `Simulation` | warm-started colouring; **changes results** (sweep order), which is why it is public. |
| `set_verlet_skin(frac)` | `Simulation` | broadphase cache; identical contact *set*, different order ⇒ run-to-run scatter at float precision. |
| `set_shell_detection('one_way'\|'two_way')` | `Simulation` | narrow-phase probe directions (§2); `'two_way'` **changes results** for non-sphere bodies and costs up to 2× the narrow phase; spheres and `step_hertz` unaffected. |
| `set_sleeping(...)`, `set_stabilization(...)`, `set_restitution_model(...)` | `Simulation` | physics/algorithm choices; each documented above. |

No environment variable changes what `peclet.dem` computes (QUALITY_PLAN package E) — the single
remaining `getenv` in `src/` is `PECLET_DEM_HERTZ_PROFILE`, a timing print.

---

## 9. The force-based engine (Hertz–Mindlin)

*Files: `src/solve_driver_force.hpp` (driver), `src/solver_hertz.hpp` (force law).*

`step_hertz(substeps)` runs classical explicit soft-sphere DEM: **viscoelastic Hertz** normal force
with restitution-matched damping ($\beta_d = \ln e/\sqrt{\ln^2 e + \pi^2}$) plus a **no-slip Mindlin
tangential spring with history**, Coulomb-clamped — the LIGGGHTS
`gran model hertz tangential history` formulas, i.e. the Dosta et al. (2024) benchmark model.
Spheres and shapes with a point shell, non-periodic domains, grid-SDF walls. Set the material with
`set_hertz_material(mat, youngs, poisson)`. What the solver does not have it refuses: planes, walls
made with `add_analytic_wall`, external forces and torques, the thermostat, growth. The settings that
only steer the impulse solve (iterations, stabilization, sleeping, restitution model, tangential
restitution, coloring, `set_verlet_skin`) do nothing here.

The driver owns the engine-generic machinery — a cached **Verlet pair list** whose slots carry the
per-pair shear history $\boldsymbol\xi$ and, for bodies with a point shell, the stiffness of the
contact patch in the last step, which sets its damping (rebuilt when any particle moved skin/2, both carried
across a rebuild by pair key; the displacement is tested every 16 steps, counted across calls, so n
calls of one step give what one call of n steps gives), the wall candidate list, symplectic-Euler integration, displacement
tracking and profiling — while the force law is a **policy**: `HertzMindlinLaw` is the first, and
other explicit laws (linear spring-dashpot, cohesive/JKR, bonded) slot in beside it reusing the same
driver, halo choreography and tests.

Rotation is integrated as translation is: the torque of a step changes the angular velocity at the
orientation where it was evaluated, $L \leftarrow L + \tau\,\Delta t$, then the body turns freely for
$\Delta t$. For unequal principal moments (more than 1e-6 apart, relative) the angular velocity changes
during that turn. `freeRotate` (`src/free_rotation.hpp`) splits it into turns about the body axes
x, y, z, y, x (Dullweber, Leimkuhler, McLachlan 1997): second order, $L$ exact, energy error bounded.
What is left is the rounding of the state, kept in single precision: over 100 turns 1e-5 of $L$
(moments 1:2:3 and 1:1:10, 100 and 1000 steps per turn), over one impact at $t_c/500$ up to 6e-6.

**Choosing the time step.** $t_c$ is the duration of a contact.
- For conservation a step below about $t_c/1000$ does not help. The state is in single precision, so the
  error of the angular momentum then grows with the number of steps: up to 4e-5 in one impact at
  $t_c/2000$ and 5e-5 at $t_c/4000$.
- A flat contact, where many shell points touch at once, is damped too much in its first step, because the
  stiffness that sets the damping is that of the step before. A cube that lands flat loses 0.5 % of its
  impact speed there at $t_c/530$; the loss falls as $\Delta t^{1.2}$.

**The numbering counts for shapes.** The shell points (of a sphere: its center) of the body with the lower
global number are tested against the field of the other one. With a point shell on either side the two choices
are two approximations of one contact: in single collisions of boxes, tubes and spheres the speeds afterwards
differ by 1 to 7 %. So a run of shapes agrees bit for bit between numbers of ranks only when the bodies have the same global numbers. The
numbers are given at the first `step_mpi` / `step_hertz_mpi` after `init_mpi` (rank by rank, in the
order of each rank's arrays) and stay with the bodies: a `rebalance` before it changes them. `step`
depends on the order in the same way (§2, one-way).

History keys are global ids, so they survive halo rebuilds and
ownership migration; the migration pack carries each particle's slice.

---

## 10. Distributed form

`step_mpi` / `step_hertz_mpi` run the **same drivers** with the MPI hooks. Cross-rank Hertz pair
lists are **canonically oriented, lower global id first**: the Mindlin spring's tangential
displacement $\boldsymbol\xi$ is the displacement of `pairs(idx, 0)` relative to `pairs(idx, 1)`
and changes sign with the order, so the two owners of a cross-rank pair must agree on it, or a
gid-keyed history carry through migration hands one rank the wrong sign (measured: dP 9.1e-4 with
friction, starting at the first drift migration, before the fix). At np 1, gid equals slot and the
broad phase already emits lower-first, so this is byte-identical there. XPBD (`step_mpi`): every
contact is solved by exactly one rank (the only owner that sees it, else the lower-gid body's
owner), the colouring and sweeps stay rank-local over that rank's owned contacts and owned + ghost
bodies, the partner half of every impulse lands in the ghost slot, and at every sync (every
`sync_every` iterations plus once after every phase) each ghost's change is reverse-accumulated onto
its owner before the owners re-publish — so linear momentum and the centre of mass are conserved to
round-off (`docs/mpi_momentum_conservation.md`). Each adaptive-stop residual is
`MPI_Allreduce(MAX)`-ed so all ranks break together. That is processor-block Gauss–Seidel: the same
physics as single-rank, not bit-exact (a contact across a rank face sees its far body as of the
last reconciliation). The explicit Hertz–Mindlin engine evaluates each cross-rank pair on both
owners from bit-identical state, which is conservative as it stands. Full detail, validation and
the periodicity/capacity rules: [mpi.md](mpi.md); scaling and profiling:
[multi_gpu_testing.md](multi_gpu_testing.md).

---

## Further reading

- [archive/packing_investigation.md](archive/packing_investigation.md) — the (dated) investigation
  behind today's packing protocol and the design principle *the velocity phase owns all dissipation
  and the full resting normal impulse; the position phase only removes geometric overlap*.
- [archive/velocity_solver_algorithm.md](archive/velocity_solver_algorithm.md) — the pre-PGS
  summary of the velocity solve, superseded by §4.
