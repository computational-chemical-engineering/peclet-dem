/// @file
/// @brief dem — the free rotation of a rigid body whose principal moments of inertia differ.
///
/// Without a torque the angular momentum L of a body is constant, but its angular velocity is not:
/// it changes with the orientation. Integrating dw/dt = -I^-1 (w x I w) by an explicit Euler step
/// is of first order and feeds energy to the body without limit. `freeRotate` instead turns the
/// body in succession about its own x, y, z, y and x axis, each turn exact for the kinetic energy
/// of that axis alone: the symmetric splitting of Dullweber, Leimkuhler, McLachlan, J. Chem. Phys.
/// 107 (1997) 5840. Second order in dt, reversible, exact in L; the energy error stays bounded.
#ifndef DEM_FREE_ROTATION_HPP
#define DEM_FREE_ROTATION_HPP

#include <Kokkos_Core.hpp>

#include "dem_portable.hpp"

namespace peclet::dem {

namespace detail {

using Vec3d = Kokkos::Array<double, 3>;
using Quatd = Kokkos::Array<double, 4>;  // x, y, z, w

KOKKOS_INLINE_FUNCTION Quatd unitQuat(F4 q) {
  const double x = q.x, y = q.y, z = q.z, w = q.w;
  const double s = 1.0 / Kokkos::sqrt(x * x + y * y + z * z + w * w);
  return {x * s, y * s, z * s, w * s};
}

/// v turned by the unit quaternion q (body -> world), or by its inverse with `sign` = -1.
KOKKOS_INLINE_FUNCTION Vec3d turned(const Quatd& q, const Vec3d& v, double sign = 1.0) {
  const double x = sign * q[0], y = sign * q[1], z = sign * q[2], w = q[3];
  const double tx = 2.0 * (y * v[2] - z * v[1]);
  const double ty = 2.0 * (z * v[0] - x * v[2]);
  const double tz = 2.0 * (x * v[1] - y * v[0]);
  return {v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz,
          v[2] + w * tz + x * ty - y * tx};
}

/// Turn the body about its own axis `i` for a time dt at the rate L_i / I_i; `L` holds the
/// components of the angular momentum along the body axes, which turn the other way.
KOKKOS_INLINE_FUNCTION void turnAboutAxis(Quatd& q, Vec3d& L, const Vec3d& invI, int i, double dt) {
  const int j = (i + 1) % 3, k = (i + 2) % 3;
  const double half = 0.5 * dt * L[i] * invI[i];
  const double c = Kokkos::cos(half), s = Kokkos::sin(half);
  const Quatd p = q;
  q[i] = p[i] * c + p[3] * s;
  q[j] = p[j] * c + p[k] * s;
  q[k] = p[k] * c - p[j] * s;
  q[3] = p[3] * c - p[i] * s;
  const double c2 = c * c - s * s, s2 = 2.0 * c * s;
  const double lj = L[j], lk = L[k];
  L[j] = c2 * lj + s2 * lk;
  L[k] = c2 * lk - s2 * lj;
}

/// The angular velocity (world frame) of a body at orientation q with angular momentum L (world).
KOKKOS_INLINE_FUNCTION Vec3d spinOf(const Quatd& q, const Vec3d& L, const Vec3d& invI) {
  Vec3d b = turned(q, L, -1.0);
  for (int c = 0; c < 3; ++c)
    b[c] *= invI[c];
  return turned(q, b);
}

}  // namespace detail

/// Whether the angular velocity of a free body with these inverse principal moments changes with
/// its orientation: the moments differ by more than rounding (relative, so in any units) and no
/// axis is locked by a zero.
KOKKOS_INLINE_FUNCTION bool momentsDiffer(F3 invI) {
  if (invI.x == invI.y && invI.y == invI.z)
    return false;
  const float lo = Kokkos::min(invI.x, Kokkos::min(invI.y, invI.z));
  const float hi = Kokkos::max(invI.x, Kokkos::max(invI.y, invI.z));
  return lo > 0.0f && hi - lo > 1.0e-6f * hi;
}

/// Turn a free body for a time dt: `q` its orientation (x, y, z, w), `w` its angular velocity in
/// the world frame, `invI` its inverse principal moments, all > 0. In double, because the state is
/// in float and a step may turn the body by 1e-5 only.
KOKKOS_INLINE_FUNCTION void freeRotate(F4& q, F3& w, F3 invI, float dt) {
  const detail::Vec3d J{invI.x, invI.y, invI.z};
  detail::Quatd Q = detail::unitQuat(q);
  detail::Vec3d L = detail::turned(Q, {w.x, w.y, w.z}, -1.0);
  for (int c = 0; c < 3; ++c)
    L[c] /= J[c];
  detail::turnAboutAxis(Q, L, J, 0, 0.5 * dt);
  detail::turnAboutAxis(Q, L, J, 1, 0.5 * dt);
  detail::turnAboutAxis(Q, L, J, 2, dt);
  detail::turnAboutAxis(Q, L, J, 1, 0.5 * dt);
  detail::turnAboutAxis(Q, L, J, 0, 0.5 * dt);
  L = detail::turned(Q, L);
  q = F4{(float)Q[0], (float)Q[1], (float)Q[2], (float)Q[3]};
  // from the orientation as stored, so that its rounding does not change L
  const detail::Vec3d wd = detail::spinOf(detail::unitQuat(q), L, J);
  w = F3{(float)wd[0], (float)wd[1], (float)wd[2]};
}

}  // namespace peclet::dem

#endif  // DEM_FREE_ROTATION_HPP
