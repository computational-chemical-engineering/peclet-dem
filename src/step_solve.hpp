/// @file
/// @brief dem — the single-rank step drivers over the particle SoA: the XPBD substep (`demStep`),
/// its committed-state overlap probe (`computeOverlaps`), and the contact-buffer sizing the
/// narrow phase relies on (`growContactBuffers` / `narrowPhaseGrow`). Free functions; the
/// `Simulation` facade in sim.hpp calls them, the distributed drivers in step_solve_mpi.hpp share
/// the buffer sizing and the narrow phase.
#ifndef DEM_STEP_SOLVE_HPP
#define DEM_STEP_SOLVE_HPP

#include <algorithm>
#include <cmath>
#include <Kokkos_Core.hpp>
#include <utility>

#include "contact_preprocessing.hpp"
#include "integration.hpp"
#include "narrowphase.hpp"
#include "open_contacts.hpp"
#include "particles.hpp"
#include "periodicity.hpp"
#include "sleeping.hpp"      // island sleeping / freezing (single-GPU statics)
#include "solve_driver.hpp"  // demSolveContacts + SoloSolveHooks + readInt/readFloat

namespace peclet::dem {

/// Grow every maxContacts-sized collision buffer to match the CURRENT particle capacity.
///
/// Sized from `capacity`, not `numReal`: periodic ghost slots take part in the narrow phase, so a
/// buffer sized when capacity was smaller is an out-of-bounds write the moment the ghost band
/// grows it. That is exactly what happened -- `demStep` calls `ensureCapacity` every step (the
/// ghost headroom is `numReal + estGhosts + 4096`), so a Simulation constructed with a small
/// capacity had its contact buffers frozen at the construction size while the particle SoA grew
/// by an order of magnitude around them. Found via peclet-examples/pall-ring-packing, where it
/// showed up twice: boundary contacts silently dropped (scene-shape grains falling through an
/// add_plane floor) and heap corruption inside step() at ~2000 steps.
///
/// `nBodies` is the count the setup-time bound is taken over (`capacity`, exactly as the original
/// sizing did, so every existing run is byte-identical). `floorWant` is the per-step path: the
/// narrow phase knows the contact count it actually needs and asks for it directly. A
/// per-PARTICLE bound is not safe for a many-probe composed shape -- a pair can contribute up to
/// shellPoints contacts and a grain has several neighbours -- and sizing from the ghost capacity
/// is worse still, since calculateGhostCapacity's +4096 slots of slack alone ask for 13 million
/// contacts (several GB across the ~40 buffers) with a 1625-probe particle. See narrowPhaseGrow.
inline void growContactBuffers(Particles& P, long nBodies, long floorWant = 0) {
  // Two-way shell detection probes a shell pair from both sides: up to twice the contacts.
  const int perParticle = std::max(16, P.shellPoints) * (P.shellDetection == 1 ? 2 : 1);
  const long want = std::max(
      floorWant, nBodies * perParticle + nBodies * std::max(1, P.shellPoints) * P.numWalls);
  if (want > P.maxContacts) {
    P.maxContacts = static_cast<int>(want);
    // Reallocate EVERY maxContacts-sized view, not just contacts/manifolds: the solve writes all
    // of them up to the live contact/manifold count, so any view left at the old size is an
    // out-of-bounds write once the count grows past it (silent device corruption on GPU, heap
    // corruption on host backends). Warm-start history is cleared by the fresh zeroed views —
    // growth happens at setup (shape/wall registration), so nothing warm is lost mid-run.
    P.contacts = Kokkos::View<ContactC*, CpMem>("contacts", want);
    P.manifolds = Kokkos::View<ManifoldC*, CpMem>("manifolds", want);
    P.manifoldColor = Kokkos::View<int*, CpMem>("manifoldColor", want);
    P.pairKeys = Kokkos::View<unsigned long long*, CpMem>("pairKeys", want);
    P.prevPairKeys = Kokkos::View<unsigned long long*, CpMem>("prevPairKeys", want);
    P.manifoldPersistent = Kokkos::View<unsigned char*, CpMem>("manifoldPersistent", want);
    P.contactColor = Kokkos::View<int*, CpMem>("contactColor", want);
    P.unitStart = Kokkos::View<int*, CpMem>("unitStart", want + 1);
    P.unitContacts = Kokkos::View<int*, CpMem>("unitContacts", want);
    P.unitColor = Kokkos::View<int*, CpMem>("unitColor", want);
    P.lambdaAcc = Kokkos::View<float*, CpMem>("lambdaAcc", want);
    P.lambdaT = Kokkos::View<float* [3], CpMem>("lambdaT", want);
    P.posLambdaContact = Kokkos::View<float*, CpMem>("posLambdaContact", want);
    P.posImpulse = Kokkos::View<float*, CpMem>("posImpulse", want);
    P.prevPosImpulse = Kokkos::View<float*, CpMem>("prevPosImpulse", want);
    P.restBank = Kokkos::View<float*, CpMem>("restBank", want);
    P.prevRestBank = Kokkos::View<float*, CpMem>("prevRestBank", want);
    P.restRel = Kokkos::View<float*, CpMem>("restRel", want);
    P.restVPeak = Kokkos::View<float*, CpMem>("restVPeak", want);
    P.prevRestVPeak = Kokkos::View<float*, CpMem>("prevRestVPeak", want);
    P.prevMatched = Kokkos::View<unsigned char*, CpMem>("prevMatched", want);
    P.velPerm = Kokkos::View<int*, CpMem>("velPerm", want);
    P.commitPerm = Kokkos::View<int*, CpMem>("commitPerm", want);
    P.manifoldGap = Kokkos::View<float*, CpMem>("manifoldGap", want);
    P.allowedApproach = Kokkos::View<float*, CpMem>("allowedApproach", want);
    P.sideFlags = Kokkos::View<unsigned char*, CpMem>("sideFlags", want);
    P.prevLambdaT = Kokkos::View<float* [3], CpMem>("prevLambdaT", want);
    P.contactSlot = Kokkos::View<int*, CpMem>("contactSlot", want);
    P.prevLambda = Kokkos::View<float*, CpMem>("prevLambda", want);
    P.vn0 = Kokkos::View<float*, CpMem>("vn0", want);
    P.vt0 = Kokkos::View<float* [3], CpMem>("vt0", want);
    P.levelKey = Kokkos::View<int*, CpMem>("levelKey", want);
    P.levelPerm = Kokkos::View<int*, CpMem>("levelPerm", want);
    P.mlColorPacked = Kokkos::View<long long*, CpMem>("mlColorPacked", want);
    // Incremental-colouring ledgers + fused position permutation + sleeping masks are all
    // maxContacts-sized and the solve indexes them up to the live contact/manifold count too —
    // they MUST grow with the buffer or nc > extent is an out-of-bounds write (NaN / heap
    // corruption in dense multi-contact scenes such as the statics column/pour).
    P.prevManifoldColor = Kokkos::View<int*, CpMem>("prevManifoldColor", want);
    P.contactKeys = Kokkos::View<unsigned long long*, CpMem>("contactKeys", want);
    P.prevContactKeys = Kokkos::View<unsigned long long*, CpMem>("prevContactKeys", want);
    P.prevContactColor = Kokkos::View<int*, CpMem>("prevContactColor", want);
    P.posCommitPerm = Kokkos::View<int*, CpMem>("posCommitPerm", want);
    P.posPerm = Kokkos::View<int*, CpMem>("posPerm", want);
    P.manifoldSleep = Kokkos::View<unsigned char*, CpMem>("manifoldSleep", want);
    P.contactSleep = Kokkos::View<unsigned char*, CpMem>("contactSleep", want);
    P.posPrevContactCount = 0;  // the cleared position ledger must not be gathered against
    P.prevPairCount = 0;        // the cleared prevPairKeys must not be gathered against
  }
}

/// Narrow phase with an automatically-grown contact buffer.
///
/// The three detect kernels guard their contact WRITES at the buffer extent, but `P.contactCount`
/// is the RAW number of contacts found -- and every consumer downstream (manifold reduction, the
/// sleeping masks, the whole solve) uses that count as a loop bound over maxContacts-sized views.
/// When the raw count exceeds the buffer, those loops walk off the end: "corrupted double-linked
/// list" on a host backend, cudaErrorIllegalAddress on a device one. Exactly the failure mode
/// findCollisionsGrow already handles for the broad-phase pair buffer, and handled the same way --
/// detect the overflow, grow with headroom, re-run once so no contact is silently dropped, then
/// clamp defensively so the returned count is ALWAYS <= the extent.
///
/// This is what actually bounds the contact buffer. Sizing it from the particle count (capacity or
/// numParticles) was only ever a proxy: a pair can contribute up to shellPoints contacts and a
/// grain has several neighbours, so no per-particle bound is safe for a many-probe composed shape.
/// Found via peclet-examples/pall-ring-packing (48 rings x 1625 probes).
inline int narrowPhaseGrow(Particles& P, int np, float margin) {
  CpExec space;
  auto detect = [&]() {
    Kokkos::deep_copy(space, P.contactCount, 0);
    detectContacts(P.pairs, np, P.posPred, P.quatPred, P.contactShapes(), margin, P.contacts,
                   P.contactCount, P.maxOverlap, P.sdfGrid, P.materialId, P.pairMaterials,
                   /*twoWay=*/P.shellDetection == 1);
    detectBoundary(P.numReal, P.numPlanes, P.posPred, P.quatPred, P.contactShapes(), P.planes,
                   margin, P.contacts, P.contactCount, P.maxOverlap);
    if (P.numWalls > 0)
      detectWallSdf(P.numReal, P.numWalls, P.posPred, P.quatPred, P.contactShapes(), P.walls,
                    P.wallGrid, margin, P.contacts, P.contactCount, P.maxOverlap, P.materialId,
                    P.pairMaterials, /*wallIdBase=*/P.numPlanes);
    return readInt(P.contactCount);
  };
  int nc = detect();
  if (nc > P.maxContacts) {
    growContactBuffers(P, 0, static_cast<long>(nc) + nc / 2 + 64);  // 1.5x + slack
    nc = detect();
  }
  return std::min(nc, P.maxContacts);
}

/// Growth ramp (faithful to CUDA Simulation::step): factor *= exp(rate*dt), capped at 1, then
/// scale = targetScale * factor. (CUDA stores the unscaled target in d_target_scales.)
inline void rampGrowth(Particles& P) {
  if (P.growthFactor != -1.0f && P.growthRate != 0.0f) {
    const float before = P.growthFactor;
    P.growthFactor *= std::exp(P.growthRate * P.dt);
    if (P.growthFactor > 1.0f)
      P.growthFactor = 1.0f;
    P.wakeRequested = P.wakeRequested || P.growthFactor != before;  // sleepers would not separate
  }
  if (P.growthFactor > 0.0f)
    updateGrowthScales(P.numReal, P.scale, P.targetScale, P.growthFactor);
}

/// The contact solve of a substep with island sleeping. Wake any sleeper actually disturbed (fast
/// approaching neighbour, or a change in its contact set), then flag the frozen (both-asleep)
/// manifolds/contacts, which stay out of the solve, and give every sleeper a small effective
/// inverse mass and inertia by swapping P.invMass -> P.invMassEff and P.invInertia ->
/// P.invInertiaEff. It is a relief for an awake body wedged between sleepers, inside the solve
/// only: the sleepers are held again afterwards. The ledger still carries the frozen force network.
/// `vRest`: the resting floor, 2 dt |g|.
inline void solveWithSleepers(Particles& P, int nc, int nm, float vRest) {
  wakeDisturbed(P.manifolds, nm, P.realIndices, P.velPred, P.wakeScale * vRest, P.sleepState(),
                P.numReal);
  wakeContactChange(P.numReal, P.sleepState(), P.sleepWakeLostContact);
  computeManifoldSleep(P.manifolds, nm, P.realIndices, P.asleep, P.manifoldSleep);
  computeContactSleep(P.contacts, nc, P.realIndices, P.asleep, P.contactSleep);
  BodyInverses real{P.invMass, P.invInertia};
  buildSleeperInverses(P.numParticles, P.asleep, P.realIndices, real,
                       {P.invMassEff, P.invInertiaEff}, P.sleepImmovableFrac);
  P.invMass = P.invMassEff;
  P.invInertia = P.invInertiaEff;

  // The real inverses come back for the commit and the next step, also after an exception.
  const auto restoreInverses = [&] {
    // Hub copies may have grown the SoA inside the solve (ensureCapacity): keep the restored views
    // capacity-sized.
    if (static_cast<int>(real.mass.extent(0)) < P.capacity) {
      Kokkos::resize(real.mass, P.capacity);
      Kokkos::resize(real.inertia, P.capacity);
    }
    P.invMass = real.mass;
    P.invInertia = real.inertia;
  };
  try {
    demSolveContacts(P, nc, nm, P.numReal, P.realIndices, SoloSolveHooks{});
  } catch (...) {
    restoreInverses();
    throw;
  }
  restoreInverses();
  freezeAsleep(P.numReal, P.asleep, P.bodyState(), P.bodyPred());
  recordFrozenOverlap(P.contacts, nc, P.contactSleep, P.maxOverlap);
}

/// One full XPBD DEM substep over the particle SoA (mirrors simulation.cpp Simulation::step()).
inline void demStep(Particles& P) {
  CpExec space;

  rampGrowth(P);

  // ghost band + broadphase margin sized off the ACTUAL max grain radius (post-growth), so SI-unit
  // particles just work; identical to the old 0.1/1.0*globalScale when globalScale ~ the grain
  // size.
  const float maxRad = maxOwnedRadius(P);
  const float margin = 0.1f * maxRad;
  P.stepMaxRad = maxRad;

  dropHertzList(P);
  beginSleepStep(P);
  predictVelocity(P.numReal, P.bodyState(), P.bodyPred(), P.bodyDelta(), P.gravity, P.dt,
                  P.extForce, P.extTorque);

  // Island sleeping (single-GPU statics, gravity on, no external force or torque): freeze the
  // currently-asleep bodies so gravity/prediction do not move them; the wake pass + both-asleep
  // exclusion + effective-inverse-mass swap happen after the narrow phase (below). See
  // sleeping.hpp.
  const float gMag =
      std::sqrt(P.gravity.x * P.gravity.x + P.gravity.y * P.gravity.y + P.gravity.z * P.gravity.z);
  const bool sleepStep = P.sleepStep;
  const float sleepVRest = 2.0f * P.dt * gMag;
  if (sleepStep)
    freezeAsleep(P.numReal, P.asleep, P.bodyState(), P.bodyPred());

  {
    auto ri = P.realIndices;
    Kokkos::parallel_for(
        "self", Kokkos::RangePolicy<CpExec>(space, 0, P.numReal),
        KOKKOS_LAMBDA(int i) { ri(i) = i; });
  }
  Kokkos::deep_copy(space, P.topGhost, P.numReal);
  // Periodic ghost band: every partner of every pair the narrow phase can report gets an image.
  // A wrap pair with distances a, b to its two faces is reported iff a + b < rA + rB + margin,
  // so the FARTHER partner sits within 2 R_max + margin of its face. A band of one R_max (the old
  // choice -- enough to DETECT every pair from the near side) left every pair with
  // max(a, b) > R_max resolved one-sidedly. With both imaged the wrap pair is two twin manifolds,
  // exactly like a pair symmetric about the face always was, and the distributed step's halo band
  // (rcut + skin). In the position phase an image slot is a local mass-split COPY of its body
  // (docs/contact_solve_framework.md §WO-4 item 2): its corrections are folded onto the body every
  // iteration (demSolveContacts), so the body's CoM moves by exactly the corrections applied.
  const float ghostBand = 2.0f * maxRad + margin;
  // Size the SoA for the ghost boundary layer BEFORE emitting (CUDA did this in initialize() via
  // calculate_capacity). Without it a Simulation(numReal) leaves capacity==numReal, so every ghost
  // overflows P.capacity in generateGhosts and cross-boundary contacts are never detected.
  P.ensureCapacity(calculateGhostCapacity(P.numReal, P.domain, ghostBand));
  generateGhosts(P.numReal, P.capacity, P.domain, ghostBand, P.bodyState(), P.bodyPred(),
                 P.realIndices, P.topGhost, P.gid, P.materialId);
  P.numParticles = readInt(P.topGhost);
  if (P.numParticles > P.numReal) {
    // Each image's periodic shift at generation (the position-phase copy seed, §WO-4 item 2).
    growCopyView(P.imageShift, static_cast<std::size_t>(P.capacity), "peclet::dem::imageShift");
    auto sh = P.imageShift;
    auto pp = P.posPred;
    auto ri = P.realIndices;
    Kokkos::parallel_for(
        "peclet::dem::image_shift", Kokkos::RangePolicy<CpExec>(space, P.numReal, P.numParticles),
        KOKKOS_LAMBDA(int q) {
          const int i = ri(q);
          for (int c = 0; c < 3; ++c)
            sh(q, c) = pp(q, c) - pp(i, c);
        });
  }

  fillWorldRadii(P.scale, P.rad, P.globalScale, P.baseRadius, P.numParticles);
  // Collision detection runs on the PREDICTED state (speculative positions/orientations), matching
  // the CUDA solver — the position solve then corrects posPred against these contacts.
  // findCollisionsGrow fences + reads the pair count back to host and guarantees np ≤ P.pairs
  // extent (growing the buffer on overflow) so the narrowphase never reads P.pairs out of bounds.
  // Verlet-cached broadphase (opt-in, non-periodic only: periodic ghosts are regenerated per step
  // with unstable slot ids, which cached pairs would reference). Skips the ArborX rebuild while
  // nothing moved more than skin/2 — composes with sleeping (a frozen bed never rebuilds).
  const bool verletOK = P.verletSkinFrac > 0.0f && !P.domain.periodic_x && !P.domain.periodic_y &&
                        !P.domain.periodic_z && P.numParticles == P.numReal;
  const int np = verletOK ? findCollisionsVerlet(P, margin, maxRad) : findCollisionsGrow(P, margin);

  Kokkos::deep_copy(space, P.contactCount, 0);
  Kokkos::deep_copy(space, P.maxOverlap, 0.0f);
  P.contactReadoutOld = P.manifoldReadoutOld = false;
  const int nc = narrowPhaseGrow(P, np, margin);

  reduceContactsToManifolds(P.contacts, nc, P.manifolds, P.manifoldCount, P.contactSlot, -1,
                            nullptr, velocityContactReach(P), P.manifoldGap);
  const int nm = readInt(P.manifoldCount);

  // Full modern velocity + position solve (warm-started colored PGS, gravity statics /
  // stabilization, friction, colored-GS overlap projection) — shared with the distributed step.
  if (sleepStep)
    solveWithSleepers(P, nc, nm, sleepVRest);
  else
    demSolveContacts(P, nc, nm, P.numReal, P.realIndices, SoloSolveHooks{});
  finalCommit(P.numReal, P.bodyState(), P.bodyPred(), P.domain);

  // Sleep detection: a grounded body whose motion stayed below the resting floor for K substeps
  // goes to sleep (velocity zeroed). Runs on the committed velocities + the solve's grounded
  // levels.
  if (sleepStep)
    updateSleep(P.numReal, P.bodyState(), P.bodyPred(), P.rad, P.groundedLevel, P.sleepState(),
                SleepRule{.speed = P.sleepScale * sleepVRest, .substeps = P.sleepK});

  // Berendsen thermostat at the end of the step (CUDA Simulation::step), tau>0 enables.
  if (P.thermostatTau > 0.0f && P.dt > 0.0f) {
    applyThermostat(P.numReal, P.bodyState(),
                    Thermostat{P.thermostatKB, P.thermostatTau, P.thermostatTemp}, P.dt);
    if (sleepStep)
      recordBodies(P.numReal, P.bodyState(), P.bodyPred());  // it scales velocities
  }
}

/// Max pair interpenetration on the *committed* state (faithful to CUDA
/// Simulation::compute_overlaps): copy committed pos/quat into the predicted buffers, regenerate
/// the periodic ghosts from that state, then run the same broad/narrow phase as demStep and return
/// the recorded max overlap. No solve.
inline float computeOverlaps(Particles& P) {
  CpExec space;
  const float maxRad = maxOwnedRadius(P);
  const float margin = 0.1f * maxRad;
  P.numParticles = P.numReal;
  // The probe overwrites the predicted state, in which a write shows (outsideChanges).
  P.wakeRequested = P.wakeRequested || (P.mayHaveSleepers && (outsideChanges(P) & kMoved));
  Kokkos::deep_copy(P.posPred, P.pos);
  Kokkos::deep_copy(P.quatPred, P.quat);
  {
    auto ri = P.realIndices;
    Kokkos::parallel_for(
        "self", Kokkos::RangePolicy<CpExec>(space, 0, P.numReal),
        KOKKOS_LAMBDA(int i) { ri(i) = i; });
  }
  Kokkos::deep_copy(space, P.topGhost, P.numReal);
  const float ghostBand = 2.0f * maxRad + margin;  // the demStep band (see there)
  // Match demStep: ensure ghost-boundary-layer headroom so cross-boundary overlaps are counted (a
  // Simulation(numReal) otherwise has capacity==numReal and every ghost overflows). See demStep.
  P.ensureCapacity(calculateGhostCapacity(P.numReal, P.domain, ghostBand));
  generateGhosts(P.numReal, P.capacity, P.domain, ghostBand, P.bodyState(), P.bodyPred(),
                 P.realIndices, P.topGhost, P.gid, P.materialId);
  P.numParticles = readInt(P.topGhost);
  fillWorldRadii(P.scale, P.rad, P.globalScale, P.baseRadius, P.numParticles);
  // The steps may keep their pair list (set_verlet_skin, step_hertz). The probe must not touch it:
  // it searches into a buffer of its own then.
  const int keptPairs = P.impNumPairs;
  const bool listKept = keptPairs >= 0 || P.hertzNumPairs >= 0;
  if (listKept)
    std::swap(P.pairs, P.probePairs);
  const int np = findCollisionsGrow(P, margin);
  Kokkos::deep_copy(space, P.contactCount, 0);
  Kokkos::deep_copy(space, P.maxOverlap, 0.0f);
  P.contactReadoutOld = false;
  (void)narrowPhaseGrow(P, np, margin);
  if (listKept) {
    std::swap(P.pairs, P.probePairs);
    P.impNumPairs = keptPairs;
  }
  P.numParticles = P.numReal;
  float h;
  Kokkos::deep_copy(h, P.maxOverlap);
  return h;
}

}  // namespace peclet::dem

#endif  // DEM_STEP_SOLVE_HPP
