/// @file
/// @brief dem — which contacts take part in the gravity velocity solve.
///
/// The overlap projection leaves a loaded pair at a gap between zero and its own error. The
/// narrow phase sees that pair at the predicted positions, where the relative speeds of the
/// substep have opened it or closed it at random. A solve that takes only the pairs predicted to
/// overlap therefore loses loaded pairs, with the impulse they carried, and the bed above them
/// falls (docs/deep_beds.md). So a pair is CLOSED when it touches at the start of the substep or
/// at its predicted end, within a resting tolerance.
#ifndef DEM_CONTACT_REACH_HPP
#define DEM_CONTACT_REACH_HPP

#include <Kokkos_Core.hpp>

#include "dem_portable.hpp"

namespace peclet::dem {

/// The closed-pair test of one substep. The default (dt = 0) is "predicted to overlap":
/// the rule without gravity and of every kernel test.
struct ContactReach {
  using V3In = Kokkos::View<const float* [3], Kokkos::DefaultExecutionSpace::memory_space>;
  float gap = 0.0f;       // the gap a converged overlap projection may leave
  float dt = 0.0f;        // substep; 0 switches the gravity rule off
  float freeFall = 0.0f;  // speed gravity gives a free body in one substep
  V3In vel{}, velPred{};  // at the start of the substep; as the narrow phase moved the bodies
  V3In angVelPred{};

  /// The resting speed of a pair: twice the speed that one substep of the forces on its two
  /// bodies gains, and at least twice that of free fall. A slower pair rests.
  KOKKOS_INLINE_FUNCTION float restingSpeed(int bodyA, int bodyB) const {
    const float a = speedGain(bodyA);
    const float b = bodyB < 0 ? 0.0f : speedGain(bodyB);
    return 2.0f * Kokkos::fmax(freeFall, Kokkos::fmax(a, b));
  }

  /// Speed at which the two contact points move apart in the prediction (`n` points from B to A).
  template <class Contact>
  KOKKOS_INLINE_FUNCTION float separationSpeed(const Contact& c) const {
    const F3 vA = pointVelocity(c.bodyA, F3{c.rA.x, c.rA.y, c.rA.z});
    const F3 vB = c.bodyB < 0 ? F3{c.boundaryVel.x, c.boundaryVel.y, c.boundaryVel.z}
                              : pointVelocity(c.bodyB, F3{c.rB.x, c.rB.y, c.rB.z});
    return dot3(sub3(vA, vB), F3{c.normal.x, c.normal.y, c.normal.z});
  }

  /// c.dist is the gap at the predicted end; dist - dt (separation speed) the one at the start.
  /// A resting pair opens by (resting speed) dt at most in ONE substep; over several substeps its
  /// gap can add up to the tolerance, and the pair leaves (docs/deep_beds.md, limits).
  template <class Contact>
  KOKKOS_INLINE_FUNCTION bool closed(const Contact& c) const {
    if (c.dist <= 0.0f || dt <= 0.0f)
      return c.dist <= 0.0f;
    const float tolerance = gap + dt * restingSpeed(c.bodyA, c.bodyB);
    return c.dist <= tolerance || c.dist - dt * separationSpeed(c) <= tolerance;
  }

 private:
  KOKKOS_INLINE_FUNCTION float speedGain(int body) const {
    const F3 dv{velPred(body, 0) - vel(body, 0), velPred(body, 1) - vel(body, 1),
                velPred(body, 2) - vel(body, 2)};
    return Kokkos::sqrt(dot3(dv, dv));
  }
  KOKKOS_INLINE_FUNCTION F3 pointVelocity(int body, F3 arm) const {
    const F3 v{velPred(body, 0), velPred(body, 1), velPred(body, 2)};
    const F3 w{angVelPred(body, 0), angVelPred(body, 1), angVelPred(body, 2)};
    return add3(v, cross3v(w, arm));
  }
};

}  // namespace peclet::dem

#endif  // DEM_CONTACT_REACH_HPP
