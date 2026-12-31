/// @file
/// @brief dem — portable (Kokkos) time integration kernels (integration.cu).
///
/// The per-particle element-wise steps of the XPBD step over the particle SoA Views: velocity
/// predict (gravity + external loads), re-integration (apply velocity deltas, trapezoidal
/// position predict, quaternion integrate+normalize), iterative delta apply, Jacobi count-averaged
/// update, final commit with periodic wrap, contact-count pre-pass, and growth-scale update.
/// Faithful copies of the CUDA kernels. Ghost generation and the thermostat are separate units.
#ifndef DEM_INTEGRATION_HPP
#define DEM_INTEGRATION_HPP

#include <Kokkos_Core.hpp>

#include "contact_preprocessing.hpp"  // ContactC, CpExec/CpMem
#include "dem_portable.hpp"
#include "free_rotation.hpp"

namespace peclet::dem {

struct Domain {
  F3 min, max, size;
  bool periodic_x, periodic_y, periodic_z;
};

using V3 = Kokkos::View<float* [3], CpMem>;
using V4 = Kokkos::View<float* [4], CpMem>;
using Vf = Kokkos::View<float*, CpMem>;
using Vi = Kokkos::View<int*, CpMem>;

namespace detail {
KOKKOS_INLINE_FUNCTION void st3(const V3& v, int i, F3 a) {
  v(i, 0) = a.x;
  v(i, 1) = a.y;
  v(i, 2) = a.z;
}
KOKKOS_INLINE_FUNCTION void st4(const V4& v, int i, F4 a) {
  v(i, 0) = a.x;
  v(i, 1) = a.y;
  v(i, 2) = a.z;
  v(i, 3) = a.w;
}
}  // namespace detail

/// The angular velocity (world frame) of a body at orientation q after the torque (world frame)
/// acted for dt. The precession of a body with unequal moments follows after the solve, in the free
/// rotation of applyVelocityAndPredictPosition; one with a locked axis has it here, explicitly.
KOKKOS_INLINE_FUNCTION F3 spinAfterTorque(F4 q, F3 w, F3 invI, F3 torque, float dt) {
  // The external torque arrives in the WORLD frame and is rotated in, as the angular velocity is.
  const F3 tb = invRotateVector(q, torque);
  if (momentsDiffer(invI))
    return add3(w, scale3(rotateVector(q, F3{invI.x * tb.x, invI.y * tb.y, invI.z * tb.z}), dt));
  if (invI.x <= 0.0f && invI.y <= 0.0f && invI.z <= 0.0f)
    return w;
  const F3 wb = invRotateVector(q, w);
  const F3 Ib{(invI.x > 0.0f) ? 1.0f / invI.x : 0.0f, (invI.y > 0.0f) ? 1.0f / invI.y : 0.0f,
              (invI.z > 0.0f) ? 1.0f / invI.z : 0.0f};
  const F3 Lb{Ib.x * wb.x, Ib.y * wb.y, Ib.z * wb.z};
  // Euler's equations in the body (principal) frame:
  //   I dw/dt = tau_body - w x (I w)   =>   dw = invI (tau_body - w x I w) dt.
  const F3 wxL = cross3v(wb, Lb);
  const F3 alpha{invI.x * (tb.x - wxL.x), invI.y * (tb.y - wxL.y), invI.z * (tb.z - wxL.z)};
  return rotateVector(q, add3(wb, scale3(alpha, dt)));
}

/// Predict velocity (gravity, external force and torque), speculative position, and clear all
/// deltas.
/// Reads `bodies` (pos, invMass, vel, quat, angVel, invInertia), writes `pred` and clears `delta`.
inline void predictVelocity(int n, const BodyState& bodies, const BodyPred& pred,
                            const BodyDelta& delta, F3 gravity, float dt, V3 extForce,
                            V3 extTorque) {
  const V3 pos = bodies.pos;
  const V3 vel = bodies.vel;
  const V3 angVel = bodies.angVel;
  const V3 invInertia = bodies.invInertia;
  const Vf invMass = bodies.invMass;
  const V4 quat = bodies.quat;
  const V3 posPred = pred.posPred;
  const V3 velPred = pred.velPred;
  const V3 angVelPred = pred.angVelPred;
  const V4 quatPred = pred.quatPred;
  const V3 deltaPos = delta.deltaPos;
  const V3 deltaVel = delta.deltaVel;
  const V3 deltaAngVel = delta.deltaAngVel;
  const V4 deltaQuat = delta.deltaQuat;
  const Vi constraintCounts = delta.constraintCounts;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::predict_velocity", Kokkos::RangePolicy<CpExec>(space, 0, n),
      KOKKOS_LAMBDA(int i) {
        const float invM = invMass(i);
        F3 v = ldF3(vel, i);
        if (invM > 0.0f) {
          v = add3(v, scale3(gravity, dt));
          // external force (fluid drag, etc.): F=ma => dv = F*invMass*dt (extForce is a FORCE, so
          // it scales with 1/mass; gravity above is already an acceleration).
          v = add3(v, scale3(ldF3(extForce, i), invM * dt));
        }
        detail::st3(velPred, i, v);

        F3 wpred = ldF3(angVel, i);
        if (invM > 0.0f)
          wpred =
              spinAfterTorque(ldF4(quat, i), wpred, ldF3(invInertia, i), ldF3(extTorque, i), dt);
        detail::st3(angVelPred, i, wpred);

        F3 x = ldF3(pos, i);
        if (invM > 0.0f)
          x = add3(x, scale3(v, dt));
        detail::st3(posPred, i, x);
        detail::st4(quatPred, i, ldF4(quat, i));

        detail::st3(deltaVel, i, F3{0, 0, 0});
        detail::st3(deltaAngVel, i, F3{0, 0, 0});
        detail::st3(deltaPos, i, F3{0, 0, 0});
        detail::st4(deltaQuat, i, F4{0, 0, 0, 0});
        constraintCounts(i) = 0;
      });
  space.fence();
}

/// Add accumulated velocity/angular deltas onto the predicted velocity, then clear the delta
/// buffers.
inline void applyVelocityDeltas(int n, V3 velPred, V3 angVelPred, V3 deltaVel, V3 deltaAngVel) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::apply_velocity_deltas", Kokkos::RangePolicy<CpExec>(space, 0, n),
      KOKKOS_LAMBDA(int i) {
        detail::st3(velPred, i, add3(ldF3(velPred, i), ldF3(deltaVel, i)));
        detail::st3(angVelPred, i, add3(ldF3(angVelPred, i), ldF3(deltaAngVel, i)));
        detail::st3(deltaVel, i, F3{0, 0, 0});
        detail::st3(deltaAngVel, i, F3{0, 0, 0});
      });
  space.fence();
}

/// The orientation q turned at the angular velocity w (world frame) for a time dt, explicitly.
KOKKOS_INLINE_FUNCTION F4 predictedQuat(F4 q, F3 omega, float dt) {
  F4 qp = q;
  qp.x += 0.5f * dt * (omega.x * q.w + omega.y * q.z - omega.z * q.y);
  qp.y += 0.5f * dt * (omega.y * q.w + omega.z * q.x - omega.x * q.z);
  qp.z += 0.5f * dt * (omega.z * q.w + omega.x * q.y - omega.y * q.x);
  qp.w += 0.5f * dt * (-omega.x * q.x - omega.y * q.y - omega.z * q.z);
  const float len = Kokkos::sqrt(qp.x * qp.x + qp.y * qp.y + qp.z * qp.z + qp.w * qp.w);
  if (len <= 1e-9f)
    return qp;
  const float s = 1.0f / len;
  return F4{qp.x * s, qp.y * s, qp.z * s, qp.w * s};
}

/// Re-integration: persist solved velocity, trapezoidal position predict, quaternion integrate; a
/// body with unequal moments turns freely (freeRotate), which changes its angular velocity too.
/// Reads and updates `bodies` (pos, invMass, invInertia, vel, quat, angVel) and `pred` (all four).
inline void applyVelocityAndPredictPosition(int n, const BodyState& bodies, const BodyPred& pred,
                                            float dt) {
  const V3 pos = bodies.pos, vel = bodies.vel, angVel = bodies.angVel,
           invInertia = bodies.invInertia;
  const Vf invMass = bodies.invMass;
  const V4 quat = bodies.quat;
  const V3 velPred = pred.velPred, angVelPred = pred.angVelPred, posPred = pred.posPred;
  const V4 quatPred = pred.quatPred;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::apply_vel_predict_pos", Kokkos::RangePolicy<CpExec>(space, 0, n),
      KOKKOS_LAMBDA(int i) {
        const F3 vStart = ldF3(vel, i);
        const F3 vFinal = ldF3(velPred, i);  // already includes deltas
        detail::st3(velPred, i, vFinal);
        detail::st3(vel, i, vFinal);  // persist v_{n+1}

        const float invM = invMass(i);
        F3 x = ldF3(pos, i);
        if (invM > 0.0f)
          x = add3(x, scale3(add3(vStart, vFinal), 0.5f * dt));
        detail::st3(posPred, i, x);

        F4 q = ldF4(quat, i);
        F3 omega = ldF3(angVelPred, i);
        if (invM > 0.0f) {
          const F3 invI = ldF3(invInertia, i);
          if (momentsDiffer(invI))
            freeRotate(q, omega, invI, dt);
          else
            q = predictedQuat(q, omega, dt);
        }
        detail::st3(angVel, i, omega);
        detail::st4(quatPred, i, q);
      });
  space.fence();
}

/// Per-contact constraint-count pre-pass (active contacts, dist <= 0).
inline void computeContactCounts(Kokkos::View<const ContactC*, CpMem> contacts, int numContacts,
                                 Vi constraintCounts) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::contact_counts", Kokkos::RangePolicy<CpExec>(space, 0, numContacts),
      KOKKOS_LAMBDA(int i) {
        const ContactC c = contacts(i);
        if (c.dist > 0.0f)
          return;
        Kokkos::atomic_add(&constraintCounts(c.bodyA), 1);
        if (c.bodyB >= 0)
          Kokkos::atomic_add(&constraintCounts(c.bodyB), 1);
      });
  space.fence();
}

/// Jacobi count-averaged apply of position/velocity deltas, then clear deltas + counts.
/// averaged = false (the mass-split 'jacobi' diagnostic, docs/contact_solve_framework.md §3.1):
/// the deltas are already true-mass corrections against copies of mass m / count, so the apply is
/// a plain add (factor 1). Updates `pred` (posPred, velPred) from `delta` (deltaPos, deltaVel,
/// constraintCounts).
inline void applyUpdates(int n, const BodyPred& pred, const BodyDelta& delta,
                         bool averaged = true) {
  const V3 posPred = pred.posPred, velPred = pred.velPred;
  const V3 deltaPos = delta.deltaPos, deltaVel = delta.deltaVel;
  const Vi constraintCounts = delta.constraintCounts;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::apply_updates", Kokkos::RangePolicy<CpExec>(space, 0, n), KOKKOS_LAMBDA(int i) {
        const int count = constraintCounts(i);
        if (count <= 0)
          return;
        const float f = averaged ? 1.0f / static_cast<float>(count) : 1.0f;
        detail::st3(posPred, i, add3(ldF3(posPred, i), scale3(ldF3(deltaPos, i), f)));
        detail::st3(velPred, i, add3(ldF3(velPred, i), scale3(ldF3(deltaVel, i), f)));
        detail::st3(deltaPos, i, F3{0, 0, 0});
        detail::st3(deltaVel, i, F3{0, 0, 0});
        constraintCounts(i) = 0;
      });
  space.fence();
}

/// Final commit: periodic wrap of the predicted position into the domain, commit position + quat.
/// Reads `bodies` (pos, invMass, quat) and `pred` (posPred, quatPred).
inline void finalCommit(int n, const BodyState& bodies, const BodyPred& pred, Domain dom) {
  const V3 pos = bodies.pos, posPred = pred.posPred;
  const Vf invMass = bodies.invMass;
  const V4 quat = bodies.quat, quatPred = pred.quatPred;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::final_commit", Kokkos::RangePolicy<CpExec>(space, 0, n), KOKKOS_LAMBDA(int i) {
        F3 p = ldF3(posPred, i);
        if (dom.periodic_x) {
          if (p.x < dom.min.x)
            p.x += dom.size.x;
          else if (p.x >= dom.max.x)
            p.x -= dom.size.x;
        }
        if (dom.periodic_y) {
          if (p.y < dom.min.y)
            p.y += dom.size.y;
          else if (p.y >= dom.max.y)
            p.y -= dom.size.y;
        }
        if (dom.periodic_z) {
          if (p.z < dom.min.z)
            p.z += dom.size.z;
          else if (p.z >= dom.max.z)
            p.z -= dom.size.z;
        }
        detail::st3(pos, i, p);
        detail::st4(quat, i, ldF4(quatPred, i));
      });
  space.fence();
}

/// Berendsen thermostat: reduce translational + rotational KE over real particles, compute the two
/// scaling factors, and rescale linear/angular velocities. Port of compute_energy_reduction_kernel
/// + apply_berendsen_thermostat_kernel (the scaling factors are computed on the host from the
/// reduced energies rather than in a shared-memory kernel — same result, simpler/portable).
/// Deterministic: no random numbers.
struct KE2 {
  double t = 0.0, r = 0.0;
  KOKKOS_INLINE_FUNCTION KE2& operator+=(const KE2& o) {
    t += o.t;
    r += o.r;
    return *this;
  }
};
/// Berendsen thermostat settings: Boltzmann constant, relaxation time, target temperature.
struct Thermostat {
  double kB, tau, temperature;
};
/// The whole system's energies and body count from this rank's (one rank: they are the same).
struct SingleRankTotals {
  void operator()(KE2&, double&) const {}
};
/// Reads `bodies` (vel, invMass, angVel, invInertia, quat); rescales vel and angVel in place.
/// `totals(energies, count)` turns this rank's sums over its owned bodies into the sums over all
/// ranks, so that every rank applies the factors of the one common temperature.
template <class Totals = SingleRankTotals>
inline void applyThermostat(int numReal, const BodyState& bodies, const Thermostat& bath, float dt,
                            const Totals& totals = {}) {
  const V3 vel = bodies.vel, angVel = bodies.angVel, invInertia = bodies.invInertia;
  const Vf invMass = bodies.invMass;
  const V4 quat = bodies.quat;
  CpExec space;
  KE2 sum;
  Kokkos::parallel_reduce(
      "peclet::dem::thermo_energy", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i, KE2& acc) {
        const float invM = invMass(i);
        const F3 v = ldF3(vel, i);
        if (invM > 0.0f)
          acc.t += 0.5 * (1.0 / invM) * (v.x * v.x + v.y * v.y + v.z * v.z);
        const F3 invI = ldF3(invInertia, i);
        if (invI.x > 0.0f || invI.y > 0.0f || invI.z > 0.0f) {
          const F3 wb = invRotateVector(ldF4(quat, i), ldF3(angVel, i));
          const double Ix = (invI.x > 0.0f) ? 1.0 / invI.x : 0.0;
          const double Iy = (invI.y > 0.0f) ? 1.0 / invI.y : 0.0;
          const double Iz = (invI.z > 0.0f) ? 1.0 / invI.z : 0.0;
          acc.r += 0.5 * (Ix * wb.x * wb.x + Iy * wb.y * wb.y + Iz * wb.z * wb.z);
        }
      },
      sum);

  double count = numReal;
  totals(sum, count);
  const double ndof = 3.0 * count;
  auto lambda = [&](double ke) {
    if (ndof <= 0 || bath.kB <= 0)
      return 1.0f;
    const double Tcur = (2.0 * ke) / (ndof * bath.kB);
    if (Tcur <= 1e-6 * bath.temperature)  // too cold to be heated by a factor
      return 1.0f;
    double f = 1.0 + (dt / bath.tau) * (bath.temperature / Tcur - 1.0);
    if (f < 0.0)
      f = 0.0;
    return static_cast<float>(Kokkos::sqrt(f));
  };
  const float lt = lambda(sum.t), lr = lambda(sum.r);

  Kokkos::parallel_for(
      "peclet::dem::thermo_scale", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) {
        detail::st3(vel, i, scale3(ldF3(vel, i), lt));
        detail::st3(angVel, i, scale3(ldF3(angVel, i), lr));
      });
  space.fence();
}

/// Growth mode: scale = target * factor (when active).
inline void updateGrowthScales(int n, Vf scale, Vf targetScale, float factor) {
  if (!(factor > 0.0f))
    return;
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::growth", Kokkos::RangePolicy<CpExec>(space, 0, n),
      KOKKOS_LAMBDA(int i) { scale(i) = targetScale(i) * factor; });
  space.fence();
}

}  // namespace peclet::dem

#endif  // DEM_INTEGRATION_HPP
