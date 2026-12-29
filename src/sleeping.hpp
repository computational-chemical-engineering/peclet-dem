/// @file
/// @brief dem — island sleeping / freezing for the single-GPU PGS statics path.
///
/// A settled granular bed is quasi-static: its contact network re-solves to the SAME frozen force
/// balance every substep, and the multilevel stabilization pass rebuilds its whole hierarchy
/// (~540 launches/substep at 25k) to re-arrest a pile that is not moving. Sleeping removes that
/// waste: a REAL body whose motion has stayed below the solver's own resting floor for K substeps
/// while grounded is put to sleep (velocity zeroed, integration skipped). A manifold whose BOTH
/// endpoints are asleep (a static wall counts as asleep) is excluded from the colouring, the
/// sweeps and the multilevel hierarchy — so a fully-settled bed collapses to the broad/narrow-phase
/// floor. A sleeping body is given a small effective inverse mass for the solve, so an awake–asleep
/// contact treats the sleeper as nearly immovable — the role the grounded one-sided pass fakes —
/// WITHOUT waking it, and it does not move while it sleeps: its both-asleep contacts are out of the
/// solve, so nothing would answer the motion it takes there. Waking is a
/// physics decision, not a solver-correctness one: a sleeper is woken only when actually disturbed
/// (a fast approaching neighbour or a change in its contact set).
///
/// Single-rank only, with gravity on, no external force or torque and no wall with a surface
/// velocity: the step reads the loads at its start (beginSleepStep, solve_driver.hpp), and one
/// loaded body wakes every sleeper before the predictor; so does a change of the bodies or of what
/// they rest on from outside. The distributed and the force-based steps have no sleeping and wake
/// every body too. Default ON (set_sleeping(False) disables).
#ifndef DEM_SLEEPING_HPP
#define DEM_SLEEPING_HPP

#include <Kokkos_Core.hpp>

#include "contact_preprocessing.hpp"  // ManifoldC, CpExec/CpMem
#include "dem_portable.hpp"

namespace peclet::dem {

/// Hold the sleepers where they are: predicted state = committed state, all velocities 0. Before
/// the solve (after predictVelocity), so that gravity does not move them; and after it, so that the
/// push of an awake neighbour does not either. A sleeper that kept that motion crept into the wall
/// or the sleepers behind it, whose contacts with it are not solved.
inline void freezeAsleep(int numReal, Kokkos::View<const unsigned char*, CpMem> asleep,
                         const BodyState& bodies, const BodyPred& pred) {
  const Kokkos::View<const float* [3], CpMem> pos = bodies.pos;
  const Kokkos::View<const float* [4], CpMem> quat = bodies.quat;
  const Kokkos::View<float* [3], CpMem> posPred = pred.posPred;
  const Kokkos::View<float* [4], CpMem> quatPred = pred.quatPred;
  const Kokkos::View<float* [3], CpMem> velPred = pred.velPred;
  const Kokkos::View<float* [3], CpMem> angVelPred = pred.angVelPred;
  const Kokkos::View<float* [3], CpMem> vel = bodies.vel, angVel = bodies.angVel;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::freeze_asleep", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) {
        if (!asleep(i))
          return;
        for (int c = 0; c < 3; ++c) {
          posPred(i, c) = pos(i, c);
          vel(i, c) = velPred(i, c) = 0.0f;
          angVel(i, c) = angVelPred(i, c) = 0.0f;
        }
        for (int c = 0; c < 4; ++c)
          quatPred(i, c) = quat(i, c);
      });
  space.fence();
}

/// Inverse mass and body-frame principal inverse inertia, per body slot.
struct BodyInverses {
  Kokkos::View<float*, CpMem> mass;
  Kokkos::View<float* [3], CpMem> inertia;
};

/// Effective inverse mass and inertia for the solve: `sleeperFrac` of its own for a sleeping body
/// (real, or a periodic ghost whose real is asleep), the real ones for everything else. Both, or a
/// sleeper would turn under friction as a free body and give its awake neighbours little hold.
/// Built over the full body-slot span (owned + ghosts); the driver's swap points every solve kernel
/// at them.
inline void buildSleeperInverses(int numBodies, Kokkos::View<const unsigned char*, CpMem> asleep,
                                 Kokkos::View<const int*, CpMem> realIdx, const BodyInverses& real,
                                 const BodyInverses& eff, float sleeperFrac) {
  const auto invMass = real.mass, invMassEff = eff.mass;
  const auto invInertia = real.inertia, invInertiaEff = eff.inertia;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::sleeper_inverses", Kokkos::RangePolicy<CpExec>(space, 0, numBodies),
      KOKKOS_LAMBDA(int i) {
        const bool held = asleep(realIdx(i)) != 0;
        invMassEff(i) = held ? sleeperFrac * invMass(i) : invMass(i);
        for (int c = 0; c < 3; ++c)
          invInertiaEff(i, c) = held ? sleeperFrac * invInertia(i, c) : invInertia(i, c);
      });
  space.fence();
}

/// Per-manifold "both endpoints asleep" flag (a static wall, bodyB < 0, counts as asleep). Such
/// manifolds are excluded from colouring / sweeps / the multilevel hierarchy but STILL carry their
/// frozen force network through the warm-start ledger (the caller never skips the ledger kernels).
inline void computeManifoldSleep(Kokkos::View<const ManifoldC*, CpMem> manifolds, int numManifolds,
                                 Kokkos::View<const int*, CpMem> realIdx,
                                 Kokkos::View<const unsigned char*, CpMem> asleep,
                                 Kokkos::View<unsigned char*, CpMem> manifoldSleep) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::manifold_sleep", Kokkos::RangePolicy<CpExec>(space, 0, numManifolds),
      KOKKOS_LAMBDA(int idx) {
        const ManifoldC m = manifolds(idx);
        unsigned char s = 0;
        if (m.num_points > 0) {
          const bool aA = asleep(realIdx(m.bodyA)) != 0;
          const bool aB = (m.bodyB < 0) ? true : (asleep(realIdx(m.bodyB)) != 0);
          s = (aA && aB) ? 1 : 0;
        }
        manifoldSleep(idx) = s;
      });
  space.fence();
}

/// Per-contact twin of computeManifoldSleep for the position colouring.
inline void computeContactSleep(Kokkos::View<const ContactC*, CpMem> contacts, int numContacts,
                                Kokkos::View<const int*, CpMem> realIdx,
                                Kokkos::View<const unsigned char*, CpMem> asleep,
                                Kokkos::View<unsigned char*, CpMem> contactSleep) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::contact_sleep", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        const ContactC c = contacts(idx);
        const bool aA = asleep(realIdx(c.bodyA)) != 0;
        const bool aB = (c.bodyB < 0) ? true : (asleep(realIdx(c.bodyB)) != 0);
        contactSleep(idx) = (aA && aB) ? 1 : 0;
      });
  space.fence();
}

/// The overlap of the contacts that stay out of the solve (contactSleep) into `maxOverlap`, which
/// the position loop has set from the contacts it solves. The narrow phase measured `dist` where
/// the sleepers are held.
inline void recordFrozenOverlap(Kokkos::View<const ContactC*, CpMem> contacts, int numContacts,
                                Kokkos::View<const unsigned char*, CpMem> contactSleep,
                                Kokkos::View<float, CpMem> maxOverlap) {
  Kokkos::parallel_for(
      "peclet::dem::frozen_overlap", Kokkos::RangePolicy<CpExec>(CpExec(), 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        if (contactSleep(idx) && -contacts(idx).dist > maxOverlap())
          Kokkos::atomic_max(&maxOverlap(), -contacts(idx).dist);
      });
}

/// Wake pass (before the solve): a sleeper is woken when actually disturbed. Over this substep's
/// manifolds, one pairing it with an AWAKE body whose speed exceeds wakeSpeed wakes it (rule
/// (a)). Also tallies each real body's live contact count into curCount for the caller's
/// contact-set-change wake rule (b). velPred is the post-predict / post-freeze velocity (awake
/// bodies carry their real speed, sleepers carry 0). Updates `sleep` (asleep, sleepCounter,
/// sleepCurCount).
inline void wakeDisturbed(Kokkos::View<const ManifoldC*, CpMem> manifolds, int numManifolds,
                          Kokkos::View<const int*, CpMem> realIdx,
                          Kokkos::View<const float* [3], CpMem> velPred, float wakeSpeed,
                          const SleepState& sleep, int numReal) {
  const Kokkos::View<unsigned char*, CpMem> asleep = sleep.asleep;
  const Kokkos::View<unsigned char*, CpMem> sleepCounter = sleep.sleepCounter;
  const Kokkos::View<int*, CpMem> curCount = sleep.sleepCurCount;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::wake_reset", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) { curCount(i) = 0; });
  const float wakeSpeed2 = wakeSpeed * wakeSpeed;
  Kokkos::parallel_for(
      "peclet::dem::wake_disturbed", Kokkos::RangePolicy<CpExec>(space, 0, numManifolds),
      KOKKOS_LAMBDA(int idx) {
        const ManifoldC m = manifolds(idx);
        if (m.num_points <= 0)
          return;
        const int ra = realIdx(m.bodyA);
        Kokkos::atomic_add(&curCount(ra), 1);
        if (m.bodyB < 0)
          return;  // a wall wakes nobody: while one has a velocity the step runs without sleeping
        const int rb = realIdx(m.bodyB);
        if (rb == ra)
          return;  // periodic self-pair
        Kokkos::atomic_add(&curCount(rb), 1);
        const bool sA = asleep(ra) != 0, sB = asleep(rb) != 0;
        if (sA == sB)
          return;  // both awake or both asleep: no cross-wake here
        // Exactly one asleep: wake it if the awake side moves faster than wakeSpeed.
        const int awake = sA ? rb : ra, sleeper = sA ? ra : rb;
        const float vx = velPred(awake, 0), vy = velPred(awake, 1), vz = velPred(awake, 2);
        if (vx * vx + vy * vy + vz * vz > wakeSpeed2) {
          asleep(sleeper) = 0;
          sleepCounter(sleeper) = 0;
        }
      });
  space.fence();
}

/// Contact-set-change wake rule (b): wake any still-asleep body whose live contact count differs
/// from the stored one (a support gained or lost), then refresh the store. Updates `sleep`.
inline void wakeContactChange(int numReal, const SleepState& sleep, bool wakeOnChange) {
  const Kokkos::View<const int*, CpMem> curCount = sleep.sleepCurCount;
  const Kokkos::View<int*, CpMem> prevCount = sleep.sleepPrevCount;
  const Kokkos::View<unsigned char*, CpMem> asleep = sleep.asleep;
  const Kokkos::View<unsigned char*, CpMem> sleepCounter = sleep.sleepCounter;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::wake_contact_change", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) {
        // Rule (b): a change in the live contact count. In a near-threshold settled bed contacts
        // FLICKER in and out every substep, so waking on any change stops the bed ever freezing;
        // waking only on a LOST contact (support removed), and only when enabled, is the robust
        // form. A gained contact is extra support and never a reason to wake.
        if (wakeOnChange && asleep(i) && curCount(i) < prevCount(i)) {
          asleep(i) = 0;
          sleepCounter(i) = 0;
        }
        prevCount(i) = curCount(i);
      });
  space.fence();
}

/// Keep the committed state of body i in its predicted slots, where the next substep compares it
/// (outsideChanges, solve_driver.hpp): a difference is a write from outside. The predictor
/// overwrites the slots of an awake body.
KOKKOS_INLINE_FUNCTION void recordBody(int i, const BodyState& bodies, const BodyPred& pred) {
  for (int c = 0; c < 3; ++c) {
    pred.posPred(i, c) = bodies.pos(i, c);
    pred.velPred(i, c) = bodies.vel(i, c);
    pred.angVelPred(i, c) = bodies.angVel(i, c);
  }
  for (int c = 0; c < 4; ++c)
    pred.quatPred(i, c) = bodies.quat(i, c);
}

/// recordBody for all of them: after a change of the committed state that follows updateSleep.
inline void recordBodies(int numReal, const BodyState& bodies, const BodyPred& pred) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::record_bodies", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) { recordBody(i, bodies, pred); });
  space.fence();
}

/// A body falls asleep after `substeps` consecutive substeps below `speed`.
struct SleepRule {
  float speed;
  int substeps;
};

/// Sleep detection (after the commit): an AWAKE, grounded body whose linear AND angular motion has
/// stayed below rule.speed for rule.substeps consecutive substeps is put to sleep (velocity + spin
/// zeroed). Any body at/above the threshold or ungrounded resets its counter. `vel` / `angVel` are
/// the committed velocities of this substep (`bodies`), zeroed in place for a body put to sleep.
/// Updates `sleep` (asleep, sleepCounter) and records every body in `pred` (recordBody).
inline void updateSleep(int numReal, const BodyState& bodies, const BodyPred& pred,
                        Kokkos::View<const float*, CpMem> rad,
                        Kokkos::View<const unsigned char*, CpMem> grounded, const SleepState& sleep,
                        const SleepRule& rule) {
  const Kokkos::View<const float* [3], CpMem> vel = bodies.vel;
  const Kokkos::View<const float* [3], CpMem> angVel = bodies.angVel;
  const Kokkos::View<unsigned char*, CpMem> asleep = sleep.asleep;
  const Kokkos::View<unsigned char*, CpMem> sleepCounter = sleep.sleepCounter;
  const Kokkos::View<float* [3], CpMem> velOut = bodies.vel;
  const Kokkos::View<float* [3], CpMem> angVelOut = bodies.angVel;
  CpExec space;
  const float s2 = rule.speed * rule.speed;
  const int K = rule.substeps;
  Kokkos::parallel_for(
      "peclet::dem::update_sleep", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) {
        if (asleep(i)) {  // stays asleep until an explicit wake
          recordBody(i, bodies, pred);
          return;
        }
        const float vx = vel(i, 0), vy = vel(i, 1), vz = vel(i, 2);
        const float wx = angVel(i, 0), wy = angVel(i, 1), wz = angVel(i, 2);
        const float r = rad(i);
        const bool lowLin = (vx * vx + vy * vy + vz * vz) < s2;
        const bool lowAng = (wx * wx + wy * wy + wz * wz) * r * r < s2;
        if (lowLin && lowAng && grounded(i) > 0) {
          int c = static_cast<int>(sleepCounter(i)) + 1;
          if (c >= K) {
            asleep(i) = 1;
            for (int k = 0; k < 3; ++k) {
              velOut(i, k) = 0.0f;
              angVelOut(i, k) = 0.0f;
            }
            c = K;  // saturate the counter
          }
          sleepCounter(i) = static_cast<unsigned char>(c > 255 ? 255 : c);
        } else {
          sleepCounter(i) = 0;
        }
        recordBody(i, bodies, pred);
      });
  space.fence();
}

}  // namespace peclet::dem

#endif  // DEM_SLEEPING_HPP
