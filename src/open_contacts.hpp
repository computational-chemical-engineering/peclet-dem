/// @file
/// @brief dem — the closed pairs of the gravity velocity solve that are not predicted to overlap:
/// the reach of a substep and the approach speed each such pair is still allowed
/// (docs/deep_beds.md; the test itself is ContactReach in contact_reach.hpp).
#ifndef DEM_OPEN_CONTACTS_HPP
#define DEM_OPEN_CONTACTS_HPP

#include <Kokkos_Core.hpp>

#include "contact_preprocessing.hpp"
#include "contact_reach.hpp"
#include "particles.hpp"

namespace peclet::dem {

/// Whether gravity is on (any component non-zero): it gates persistent contacts, warm-started PGS
/// and island sleeping.
inline bool gravityOn(const Particles& P) {
  return P.gravity.x != 0.0f || P.gravity.y != 0.0f || P.gravity.z != 0.0f;
}

/// The overlap projection's relaxation. 1.5 converges in about a third of the iterations, but cut
/// off at the iteration limit it leaves alternating gaps and overlaps; under gravity these open
/// loaded pairs, and hard cases (no friction, a large time step, a strong external force) fell
/// through themselves (docs/deep_beds.md). So 1 with gravity; the answer of a converged loop is the
/// same. P.positionOmega > 0 overrides it (test hook).
inline float projectionOmega(const Particles& P) {
  if (P.positionOmega > 0.0f)
    return P.positionOmega;
  return gravityOn(P) ? 1.0f : 1.5f;
}

/// The position change per iteration below which the overlap projection stops (0.01 % of a
/// particle radius), hence the gap or overlap a converged projection may leave.
inline float projectionTolerance(const Particles& P) {
  return 1e-4f * P.baseRadius * P.globalScale;
}

/// The reach of this substep's velocity solve. Without gravity there is no resting contact, and
/// the one-shot solve takes the pairs predicted to overlap.
inline ContactReach velocityContactReach(const Particles& P) {
  const F3 g = P.gravity;
  const float freeFall = P.dt * Kokkos::sqrt(dot3(g, g));
  if (freeFall <= 0.0f || !P.velocityUseGS)
    return {};
  return {.gap = projectionTolerance(P),
          .dt = P.dt,
          .freeFall = freeFall,
          .vel = P.vel,
          .velPred = P.velPred,
          .angVelPred = P.angVelPred};
}

/// The per-manifold views boundOpenContacts works on.
struct OpenContactViews {
  Kokkos::View<const ManifoldC*, CpMem> manifolds;
  Kokkos::View<const float*, CpMem> gap;  // smallest predicted gap of the manifold's points
  Kokkos::View<const float*, CpMem> vn0;  // approach speed times |Nsum| before the solve, raw sign
  Kokkos::View<const float*, CpMem> lambda;  // normal impulse carried over from the last substep
  Kokkos::View<unsigned char*, CpMem> persistent;
  Kokkos::View<float*, CpMem> allowed;  // out: allowed approach speed; < 0: predicted to overlap

  /// Approach speed of manifold `m` before the solve (> 0: closing).
  KOKKOS_INLINE_FUNCTION float approach(const ManifoldC& m, int idx) const {
    const F3 n{m.normal_sum.x, m.normal_sum.y, m.normal_sum.z};
    F3 arm{m.rA_sum.x, m.rA_sum.y, m.rA_sum.z};
    if (m.bodyB >= 0)
      arm = sub3(arm, F3{m.rB_sum.x, m.rB_sum.y, m.rB_sum.z});
    const float sgn = dot3(n, arm) > 0.0f ? 1.0f : -1.0f;
    return sgn * vn0(idx) / Kokkos::sqrt(dot3(n, n));
  }
};

/// Before the warm start: the law of every closed pair that is not predicted to overlap.
///   * It still carries an impulse: it may not approach at all, so that a loaded pair stays at
///     rest inside the reach.
///   * Else it may close its gap and no more: approach <= (gap at the start) / dt. Nothing acts
///     on a grain that only passes. It supports nothing yet, so it is not a persistent contact.
/// A pair predicted to overlap keeps the restitution law of PGSManifoldSweep (allowed = -1).
inline void boundOpenContacts(int numManifolds, const ContactReach& reach,
                              const OpenContactViews& v) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::bound_open_contacts", Kokkos::RangePolicy<CpExec>(space, 0, numManifolds),
      KOKKOS_LAMBDA(int idx) {
        v.allowed(idx) = -1.0f;
        const ManifoldC m = v.manifolds(idx);
        if (m.num_points <= 0 || v.gap(idx) <= 0.0f)
          return;
        const bool loaded = v.lambda(idx) > 0.0f;
        v.allowed(idx) =
            loaded ? 0.0f : Kokkos::fmax(0.0f, v.gap(idx) / reach.dt + v.approach(m, idx));
        if (!loaded)
          v.persistent(idx) = 0;
      });
}

}  // namespace peclet::dem

#endif  // DEM_OPEN_CONTACTS_HPP
