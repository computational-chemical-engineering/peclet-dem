/// @file
/// @brief dem — portable (Kokkos) Coulomb friction outside the warm-started cone solve.
///
/// Friction lives in the velocity solve (all dissipation there; the position solve does pure
/// overlap removal). Under gravity the warm-started sweep carries its own cone (PGSManifoldSweep,
/// solver_velocity.hpp). Here are the two other paths:
///
///   ImpulseFriction — the g = 0 one-shot. The friction belongs to the normal impulse that fires:
///     J_t = -min(1, mu J_n / |K^-1 v_t|) K^-1 v_t
///     with v_t the sliding velocity of the contact point after the normal impulse J_n (restitution
///     included) and K the response of that velocity to a tangential impulse at the same point.
///
///   computePlaneLoad, accumulateNormalImpulse, countFrictionContacts, solveContactFriction — the
///     count-averaged pass of the Jacobi velocity solve (set_velocity_solver('jacobi'), a
///     diagnostic). Its bound is an estimate from the approach velocities of the iterations, also
///     of pairs that do not touch in this step and without the restitution, so its friction depends
///     on the gap at the start of the step. Do not use it where the friction matters.
#ifndef DEM_SOLVER_FRICTION_HPP
#define DEM_SOLVER_FRICTION_HPP

#include <Kokkos_Core.hpp>

#include "dem_portable.hpp"
#include "solver_position.hpp"  // ContactC, detail::computeW, CpExec/CpMem
#include "solver_velocity.hpp"  // detail::genInvMass (the world-frame inverse inertia)

namespace peclet::dem {

/// World-frame angular velocity change of an angular impulse `tau` on one end of a contact.
KOKKOS_INLINE_FUNCTION F3 spinChange(const ImpulseEnd& e, F3 tau) {
  const F3 invI = e.invInertia;
  if (invI.x == invI.y && invI.y == invI.z)  // spheres, walls: no principal frame
    return scale3(tau, invI.x);
  return angularDelta(tau, invI, e.quat);
}

/// Coulomb friction of the g = 0 one-shot (solveVelocityColoredGS): one tangential impulse for each
/// normal impulse J_n that fires, at the same contact point, in the same visit, equal and opposite.
/// It is the impulse that stops the sliding of the contact point, scaled down to mu J_n where that
/// is less. It therefore never raises the kinetic energy, for any shape: the energy is a parabola
/// in the impulse with its minimum at the stop, and the applied impulse lies between zero and that
/// minimum. A pair that does not fire gets none, whatever its gap. The swelling of growing grains
/// does not count as sliding, as in the cone solve.
struct ImpulseFriction {
  Kokkos::View<float* [3], CpMem> velPred, angVelPred;
  float frictionDynamic;  ///< the global coefficient, where the impulse brings none of its own

  KOKKOS_INLINE_FUNCTION F3 pointVelocity(const ImpulseEnd& e) const {
    return add3(ldF3(velPred, e.slot), cross3v(ldF3(angVelPred, e.slot), e.arm));
  }
  /// Velocity of the contact point along `s` per unit impulse along `t`: s . K t.
  KOKKOS_INLINE_FUNCTION static float response(const FiredImpulse& j, F3 s, F3 t) {
    return dot3(s, t) * (j.a.invMass + j.b.invMass) +
           dot3(cross3v(j.a.arm, s), spinChange(j.a, cross3v(j.a.arm, t))) +
           dot3(cross3v(j.b.arm, s), spinChange(j.b, cross3v(j.b.arm, t)));
  }
  /// The friction impulse on body a; zero where there is none.
  KOKKOS_INLINE_FUNCTION F3 impulse(const FiredImpulse& j) const {
    const float bound = (j.mu >= 0.0f ? j.mu : frictionDynamic) * j.magnitude;
    if (bound <= 0.0f)
      return F3{0, 0, 0};
    const F3 vB = j.b.slot >= 0 ? pointVelocity(j.b) : j.wallVel;
    const F3 v = sub3(pointVelocity(j.a), vB);
    // The normal part goes out twice: the first time leaves the rounding of v, and where the
    // contact point almost sticks that is most of vt, along n. Its direction would be noise.
    const F3 v1 = sub3(v, scale3(j.normal, dot3(v, j.normal)));
    const F3 vt = sub3(v1, scale3(j.normal, dot3(v1, j.normal)));
    const float speed = Kokkos::sqrt(dot3(vt, vt));
    if (speed <= 0.0f)
      return F3{0, 0, 0};
    // The 2 x 2 response in the tangent plane: t along the sliding, s across it. `tilt` is zero for
    // spheres; a body with unequal moments also starts to slide sideways.
    const F3 t = scale3(vt, 1.0f / speed), s = cross3v(j.normal, t);
    const float across = response(j, s, s), cross = response(j, s, t), direct = response(j, t, t);
    // across is 0 where t is rounding along n; the fallback below would catch the 0/0 as well
    float tilt = across > 0.0f ? cross / across : 0.0f;
    float left = direct - tilt * cross;  // response along t with the sideways motion stopped too
    // A held body (no mass on either side) that turns about one axis moves the contact point along
    // one line only: nothing is left, and the friction points straight against the sliding.
    const bool held = !(j.a.invMass + j.b.invMass > 0.0f);
    if (!(left > (held ? 1e-4f * direct : 0.0f))) {
      tilt = 0.0f;
      left = direct;
    }
    if (!(left > 0.0f))
      return F3{0, 0, 0};
    const float along = speed / left;
    const float stop = along * Kokkos::sqrt(1.0f + tilt * tilt);  // size of the full impulse
    return scale3(sub3(scale3(s, tilt), t), along * Kokkos::fmin(1.0f, bound / stop));
  }
  KOKKOS_INLINE_FUNCTION void operator()(const FiredImpulse& j) const {
    const F3 kick = impulse(j);
    if (kick.x == 0.0f && kick.y == 0.0f && kick.z == 0.0f)
      return;
    kickBody(velPred, angVelPred, j.a, kick, cross3v(j.a.arm, kick));
    if (j.b.slot >= 0)
      kickBody(velPred, angVelPred, j.b, scale3(kick, -1.0f), cross3v(kick, j.b.arm));
  }
};

using FrManifoldCounts = Kokkos::View<float* [2], CpMem>;  // per body: .x = plane load, .y = count

/// The single application point of a body-body contact: both lever arms moved to the contact
/// midpoint, rA - dist n / 2 and rB + dist n / 2, so x_A + rA = x_B + rB (the shift of
/// transformContact, contact_preprocessing.hpp). The narrow phase's two surface arms differ by
/// dist n, which made every legacy friction impulse also apply the couple dist n x J_t
/// (docs/contact_solve_framework.md §1.7, D2). Wall contacts keep their own arm.
KOKKOS_INLINE_FUNCTION void contactArmsMid(const ContactC& c, F3& rA, F3& rB) {
  const F4 shift{c.normal.x * c.dist * 0.5f, c.normal.y * c.dist * 0.5f, c.normal.z * c.dist * 0.5f,
                 0.0f};
  rA = F3{c.rA.x - shift.x, c.rA.y - shift.y, c.rA.z - shift.z};
  rB = F3{c.rB.x + shift.x, c.rB.y + shift.y, c.rB.z + shift.z};
}

/// Force-chain normal load, accumulated over the velocity iterations:
/// contacts(idx).friction_lambda_n += approach / w_n. Body-body AND wall (boundary) contacts —
/// a grain buried under the bed thus gets the WEIGHT TRANSMITTED FROM ABOVE pressing it into the
/// wall, not just its own one-shot gravity approach (computePlaneLoad). Without this a deep bed
/// slips against a moving wall instead of being dragged up (a rotating drum stays flat).
inline void accumulateNormalImpulse(Kokkos::View<ContactC*, CpMem> contacts, int numContacts,
                                    const BodyState& bodies, const BodyPred& pred,
                                    Kokkos::View<const int*, CpMem> realIdx, float growthRate,
                                    bool dedupTwins = true) {
  const Kokkos::View<const float*, CpMem> invMass = bodies.invMass;
  const Kokkos::View<const float* [3], CpMem> invInertia = bodies.invInertia;
  const Kokkos::View<const float* [3], CpMem> velPred = pred.velPred;
  const Kokkos::View<const float* [3], CpMem> angVelPred = pred.angVelPred;
  using detail::computeW;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::fric_accum", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        ContactC c = contacts(idx);
        if (c.bodyB < 0) {
          // Wall (boundary): accumulate the transmitted normal load on the owned grain (immovable
          // wall -> A term only), relative to the wall's surface velocity. Indexed like
          // computePlaneLoad (c.bodyA directly reads the ghost-augmented velPred slot).
          const int idA = c.bodyA;
          const float invMA = invMass(idA);
          if (invMA <= 0.0f)
            return;
          const F3 invIA = ldF3(invInertia, idA);
          const F3 rA{c.rA.x, c.rA.y, c.rA.z}, n{c.normal.x, c.normal.y, c.normal.z};
          const F3 vAc = add3(ldF3(velPred, idA), cross3v(ldF3(angVelPred, idA), rA));
          const F3 vWall{c.boundaryVel.x, c.boundaryVel.y, c.boundaryVel.z};
          const float approach = -dot3(sub3(vAc, vWall), n);
          if (approach <= 0.0f)
            return;
          const float w_n = computeW(rA, n, invMA, invIA);
          if (w_n > 0.0f)
            contacts(idx).friction_lambda_n += approach / w_n;
          return;
        }
        const int realA = realIdx(c.bodyA), realB = realIdx(c.bodyB);
        if (dedupTwins && realA > realB)
          return;  // periodic dedup (single rank; §4.2 item 2)
        const float invMA = invMass(realA), invMB = invMass(realB);
        const F3 invIA = ldF3(invInertia, realA), invIB = ldF3(invInertia, realB);
        F3 rA, rB;
        contactArmsMid(c, rA, rB);  // single application point
        const F3 n{c.normal.x, c.normal.y, c.normal.z};
        const F3 vAc = add3(ldF3(velPred, realA), cross3v(ldF3(angVelPred, realA), rA));
        const F3 vBc = add3(ldF3(velPred, realB), cross3v(ldF3(angVelPred, realB), rB));
        const F3 vrel = add3(sub3(vAc, vBc), scale3(sub3(rA, rB), growthRate));
        const float approach = -dot3(vrel, n);
        if (approach <= 0.0f)
          return;
        const float w_n = computeW(rA, n, invMA, invIA) + computeW(rB, n, invMB, invIB);
        if (w_n > 0.0f)
          contacts(idx).friction_lambda_n += approach / w_n;
      });
  space.fence();
}

/// Plane (idB<0) one-shot loads. Zeros planeFriction first (both columns), then sets the
/// per-contact friction_lambda_n and the per-body max plane load (.x).
inline void computePlaneLoad(Kokkos::View<ContactC*, CpMem> contacts, int numContacts,
                             const BodyState& bodies, const BodyPred& pred,
                             FrManifoldCounts planeFriction) {
  const Kokkos::View<const float*, CpMem> invMass = bodies.invMass;
  const Kokkos::View<const float* [3], CpMem> invInertia = bodies.invInertia;
  const Kokkos::View<const float* [3], CpMem> velPred = pred.velPred;
  const Kokkos::View<const float* [3], CpMem> angVelPred = pred.angVelPred;
  using detail::computeW;
  CpExec space;
  Kokkos::deep_copy(space, planeFriction, 0.0f);
  Kokkos::parallel_for(
      "peclet::dem::fric_plane_load", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        ContactC c = contacts(idx);
        if (c.bodyB >= 0)
          return;
        const int idA = c.bodyA;
        const float invMA = invMass(idA);
        if (invMA <= 0.0f)
          return;
        const F3 invIA = ldF3(invInertia, idA);
        const F3 rA{c.rA.x, c.rA.y, c.rA.z}, n{c.normal.x, c.normal.y, c.normal.z};
        const F3 vAc = add3(ldF3(velPred, idA), cross3v(ldF3(angVelPred, idA), rA));
        // Relative to the wall's surface velocity (0 for a static plane), so a wall pressing into a
        // grain along its normal (a vibrating tray) registers the normal load that bounds friction.
        const F3 vWall{c.boundaryVel.x, c.boundaryVel.y, c.boundaryVel.z};
        const float approach = -dot3(sub3(vAc, vWall), n);
        if (approach <= 0.0f)
          return;
        const float w_n = computeW(rA, n, invMA, invIA);
        contacts(idx).friction_lambda_n = (w_n > 0.0f) ? approach / w_n : 0.0f;
        Kokkos::atomic_max(&planeFriction(idA, 0), approach / invMA);
      });
  space.fence();
}

/// Per-body active-contact count into planeFriction(:,1).
inline void countFrictionContacts(Kokkos::View<const ContactC*, CpMem> contacts, int numContacts,
                                  Kokkos::View<const int*, CpMem> realIdx,
                                  FrManifoldCounts planeFriction) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::fric_count", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        const ContactC c = contacts(idx);
        if (c.friction_lambda_n <= 0.0f)
          return;
        Kokkos::atomic_add(&planeFriction(realIdx(c.bodyA), 1), 1.0f);
        if (c.bodyB >= 0)
          Kokkos::atomic_add(&planeFriction(realIdx(c.bodyB), 1), 1.0f);
      });
  space.fence();
}

/// One count-averaged Coulomb friction sweep (the Jacobi velocity solve only). Zeros the delta
/// arrays first, then accumulates the tangential impulse (clamped by mu*normal-load, divided by the
/// larger contact count) into them.
///
/// The torque r x t is a WORLD-frame vector and invInertia is the body-frame principal inverse
/// inertia, so both the effective mass and the angular velocity change go through the world
/// inverse inertia R diag(invI) R^T of the phase's frozen orientation `quat` (R from the unit
/// quaternion), exactly as every other velocity kernel does (detail::genInvMass, invRotateVector /
/// rotateVector; docs/contact_solve_framework.md §12 S15). Applying the body-frame diagonal to the
/// world torque directly broke angular momentum by up to 32 % of the applied torque on one
/// ring-ring impulse. Isotropic inverse inertia (spheres) has no principal frame: its branch keeps
/// the component-wise arithmetic verbatim, so sphere runs are byte-identical.
///
/// Reads `bodies` (invMass, invInertia, quat) and `pred` (velPred, angVelPred); clears and fills
/// `delta` (deltaVel, deltaAngVel).
inline void solveContactFriction(Kokkos::View<const ContactC*, CpMem> contacts, int numContacts,
                                 const BodyState& bodies, const BodyPred& pred,
                                 Kokkos::View<const int*, CpMem> realIdx,
                                 FrManifoldCounts planeFriction, float frictionDynamic,
                                 const BodyDelta& delta) {
  const Kokkos::View<const float*, CpMem> invMass = bodies.invMass;
  const Kokkos::View<const float* [3], CpMem> invInertia = bodies.invInertia;
  const Kokkos::View<const float* [4], CpMem> quat = bodies.quat;
  const Kokkos::View<const float* [3], CpMem> velPred = pred.velPred;
  const Kokkos::View<const float* [3], CpMem> angVelPred = pred.angVelPred;
  const Kokkos::View<float* [3], CpMem> deltaVel = delta.deltaVel;
  const Kokkos::View<float* [3], CpMem> deltaAngVel = delta.deltaAngVel;
  CpExec space;
  Kokkos::deep_copy(space, deltaVel, 0.0f);
  Kokkos::deep_copy(space, deltaAngVel, 0.0f);
  Kokkos::parallel_for(
      "peclet::dem::fric_solve", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int idx) {
        const ContactC c = contacts(idx);
        const float lambda_n = c.friction_lambda_n;
        if (lambda_n <= 0.0f)
          return;
        const int idA = c.bodyA, idB = c.bodyB;
        const int realA = realIdx(idA);
        const int realB = (idB >= 0) ? realIdx(idB) : -1;
        const float invMA = invMass(realA);
        const float invMB = (idB >= 0) ? invMass(realB) : 0.0f;
        const F3 invIA = ldF3(invInertia, realA);
        const F3 invIB = (idB >= 0) ? ldF3(invInertia, realB) : F3{0, 0, 0};
        F3 rA{c.rA.x, c.rA.y, c.rA.z}, rB{c.rB.x, c.rB.y, c.rB.z};
        if (idB >= 0)
          contactArmsMid(c, rA, rB);  // single application point; a wall keeps its arm
        const F3 n{c.normal.x, c.normal.y, c.normal.z};

        const F3 vAc = add3(ldF3(velPred, realA), cross3v(ldF3(angVelPred, realA), rA));
        F3 vBc{0, 0, 0};
        if (idB >= 0)
          vBc = add3(ldF3(velPred, realB), cross3v(ldF3(angVelPred, realB), rB));
        else
          vBc =
              F3{c.boundaryVel.x, c.boundaryVel.y, c.boundaryVel.z};  // moving wall drags the grain
        const F3 vrel = sub3(vAc, vBc);
        const float vn = dot3(vrel, n);
        const F3 vt = sub3(vrel, scale3(n, vn));
        const float vt_len = Kokkos::sqrt(dot3(vt, vt));
        if (vt_len < 1e-7f)
          return;
        const F3 t = scale3(vt, 1.0f / vt_len);

        const F3 rnA = cross3v(rA, t), rnB = cross3v(rB, t);
        // Isotropic inverse inertia at an end (spheres; a wall end is 0): no principal frame.
        const bool isoA = invIA.x == invIA.y && invIA.y == invIA.z;
        const bool isoB = invIB.x == invIB.y && invIB.y == invIB.z;
        F4 qA{0, 0, 0, 1}, qB{0, 0, 0, 1};
        if (!isoA)
          qA = F4{quat(realA, 0), quat(realA, 1), quat(realA, 2), quat(realA, 3)};
        if (!isoB)
          qB = F4{quat(realB, 0), quat(realB, 1), quat(realB, 2), quat(realB, 3)};
        const float w_t = (isoA && isoB)
                              ? invMA + invMB + rnA.x * rnA.x * invIA.x + rnA.y * rnA.y * invIA.y +
                                    rnA.z * rnA.z * invIA.z + rnB.x * rnB.x * invIB.x +
                                    rnB.y * rnB.y * invIB.y + rnB.z * rnB.z * invIB.z
                              : invMA + invMB + detail::genInvMass(rnA, invIA, qA) +
                                    detail::genInvMass(rnB, invIB, qB);
        if (w_t <= 0.0f)
          return;

        // friction_lambda_n now carries the accumulated force-chain load for BOTH body-body and
        // wall contacts (see accumulateNormalImpulse), so it is the Coulomb bound in both
        // cases.
        const float bound = lambda_n;
        const float nA = planeFriction(realA, 1);
        const float nB = (idB >= 0) ? planeFriction(realB, 1) : 0.0f;
        const float inv_n = 1.0f / Kokkos::fmax(Kokkos::fmax(nA, nB), 1.0f);
        float lt = -vt_len / w_t;
        // Per-wall AND per-pair friction (a < 0 sentinel keeps the global material — planes and
        // body-body contacts without a pair table).
        const float mu = (c.boundaryFriction >= 0.0f) ? c.boundaryFriction : frictionDynamic;
        const float maxf = mu * bound;
        if (lt < -maxf)
          lt = -maxf;
        lt *= inv_n;

        Kokkos::atomic_add(&deltaVel(realA, 0), t.x * lt * invMA);
        Kokkos::atomic_add(&deltaVel(realA, 1), t.y * lt * invMA);
        Kokkos::atomic_add(&deltaVel(realA, 2), t.z * lt * invMA);
        if (isoA) {
          Kokkos::atomic_add(&deltaAngVel(realA, 0), rnA.x * invIA.x * lt);
          Kokkos::atomic_add(&deltaAngVel(realA, 1), rnA.y * invIA.y * lt);
          Kokkos::atomic_add(&deltaAngVel(realA, 2), rnA.z * invIA.z * lt);
        } else {  // I_world^-1 (r x t) lt = R diag(invI) R^T (r x t) lt
          const F3 Jl = invRotateVector(qA, scale3(rnA, lt));
          const F3 dww = rotateVector(qA, F3{Jl.x * invIA.x, Jl.y * invIA.y, Jl.z * invIA.z});
          Kokkos::atomic_add(&deltaAngVel(realA, 0), dww.x);
          Kokkos::atomic_add(&deltaAngVel(realA, 1), dww.y);
          Kokkos::atomic_add(&deltaAngVel(realA, 2), dww.z);
        }
        if (idB >= 0) {
          Kokkos::atomic_add(&deltaVel(realB, 0), -t.x * lt * invMB);
          Kokkos::atomic_add(&deltaVel(realB, 1), -t.y * lt * invMB);
          Kokkos::atomic_add(&deltaVel(realB, 2), -t.z * lt * invMB);
          if (isoB) {
            Kokkos::atomic_add(&deltaAngVel(realB, 0), -rnB.x * invIB.x * lt);
            Kokkos::atomic_add(&deltaAngVel(realB, 1), -rnB.y * invIB.y * lt);
            Kokkos::atomic_add(&deltaAngVel(realB, 2), -rnB.z * invIB.z * lt);
          } else {
            const F3 Jl = invRotateVector(qB, scale3(rnB, -lt));
            const F3 dww = rotateVector(qB, F3{Jl.x * invIB.x, Jl.y * invIB.y, Jl.z * invIB.z});
            Kokkos::atomic_add(&deltaAngVel(realB, 0), dww.x);
            Kokkos::atomic_add(&deltaAngVel(realB, 1), dww.y);
            Kokkos::atomic_add(&deltaAngVel(realB, 2), dww.z);
          }
        }
      });
  space.fence();
}

}  // namespace peclet::dem

#endif  // DEM_SOLVER_FRICTION_HPP
