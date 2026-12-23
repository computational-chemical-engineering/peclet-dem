/// @file
/// @brief dem — one refined contact point per manifold for the g = 0 one-shot restitution solve.
///
/// The one-shot coloured GS (solveVelocityColoredGS) applies ONE impulse per manifold. Against a
/// planar target that is exactly one point contact at the centroid of the 2-8 shell points that
/// crossed first, which is off the true contact point by up to the shell spacing; e is then exact
/// at the wrong point (docs/impulse_contact_point.md §1). This pass replaces that point, per
/// manifold, by the deepest point of the shell body's SDF zero level set in its target,
///   x_c = argmin phi_B(x)  subject to  phi_A(x) = 0,
/// with phi_B the plane distance, the wall SDF or the other body's SDF (D2), and writes the
/// manifold's sums so that the unchanged solver kernel sees a one-point manifold at (n_c, r_c).
///
/// The iteration is a projected descent of at most kContactPointSteps steps: project onto phi_A = 0
/// along grad phi_A, step against y = P_t grad phi_B (P_t: projector onto A's tangent plane), whose
/// zero is the first-order contact condition grad phi_A || -grad phi_B. The first step is a probe
/// of one SDF grid spacing; later steps take a secant (Barzilai-Borwein) estimate of the tangential
/// curvature along the previous step, and the iteration ends with the first secant step shorter
/// than kContactPointStop grid spacings. A grid SDF's gradient is the central difference with a
/// stencil of ONE GRID SPACING per axis (not the narrow phase's eps = 1e-4): on a trilinear field
/// the small stencil returns the cell-wise constant slope, whose zero sits on a cell face (an O(h)
/// error, and the secant diverges on it), while the h stencil cancels the interpolation error of a
/// quadratic exactly (O(h^2)). Measured on the G3 ellipsoid: support-point error <= 0.21 mm with
/// the h stencil, up to 125 mm with eps = 1e-4.
///
/// The refined point is kept only when it is valid (finite; on A's surface; at least as deep as
/// the deepest active shell point; within a bounded distance of the start; a measurably curved,
/// i.e. unique, deepest point); otherwise the manifold is left exactly as the reduction wrote it.
/// A manifold whose active set is wider than one contact patch (several separate patches, e.g. a
/// ring landing flat) is not refined at all: the refinement would converge to one patch and put
/// the whole impulse there, while the centroid is the right one-point form (D3 guard).
/// Only manifolds whose probe body is a grid SDF enter (analytic shapes, spheres included, keep
/// their path bitwise), and only those with one target (one wall, or one body in forward one-way
/// orientation).
#ifndef DEM_CONTACT_POINT_HPP
#define DEM_CONTACT_POINT_HPP

#include <Kokkos_Core.hpp>

#include "contact_preprocessing.hpp"  // ContactC, ManifoldC, transformContact, CpExec/CpMem
#include "dem_portable.hpp"
#include "narrowphase.hpp"  // ShapeDesc, PlaneP, WallSdf, sdfEvalShape, sampleWallSdf

namespace peclet::dem {

/// Most tangential steps of the refinement (one probe + secant steps). A surface with two different
/// principal curvatures can need more than 4 (measured on ellipsoid impacts, 2026-12).
inline constexpr int kContactPointSteps = 8;
/// The refinement ends with the first secant step shorter than this many probe lengths (grid
/// spacings). The stop is needed for correctness, not only for cost: past convergence the next
/// secant is round-off, reads as "no curvature" (kContactPointFlat), and the converged point is
/// lost.
inline constexpr float kContactPointStop = 0.01f;

/// Validity status of a refined contact point (0 = keep the refined point).
enum ContactPointStatus : int {
  kContactPointRefined = 0,
  kContactPointStationary = 1,  // the start already satisfies the contact condition
  kContactPointFlat = 2,        // no measurable tangential curvature: deepest point not unique
  kContactPointInvalid = 3,     // degenerate gradient, non-finite, or no single target
  kContactPointSpread = 4,      // the active set is wider than one patch (several patches, D3)
  kContactPointOffSurface = 5,  // |phi_A(x_c)| above the tolerance
  kContactPointShallow = 6,     // shallower than the deepest active shell point
  kContactPointFar = 7,         // farther from the centroid than the distance bound
};

/// The shell body A of a contact point refinement: its pose, size and grid-SDF shape.
struct SdfBody {
  F3 pos;
  F4 q;
  float s;  // canonical -> world size (scale * globalScale)
  ShapeDesc d;
};

/// World-space SDF of body `a` at `x`.
KOKKOS_INLINE_FUNCTION float bodySdf(const SdfBody& a, F3 x, GridView grid) {
  return sdfEvalShape(scale3(invRotateVector(a.q, sub3(x, a.pos)), 1.0f / a.s), a.d, grid) * a.s;
}

/// Gradient of a grid SDF at canonical point `p`: central difference with a stencil of one node
/// spacing per axis (see the file comment for why not the narrow phase's 1e-4). Not normalized.
KOKKOS_INLINE_FUNCTION F3 gridGradSpacing(F3 p, const ShapeDesc& d, GridView grid) {
  const float hx = 1.0f / d.grid.invSpacing.x, hy = 1.0f / d.grid.invSpacing.y,
              hz = 1.0f / d.grid.invSpacing.z;
  return F3{(sampleGridSdf(F3{p.x + hx, p.y, p.z}, d, grid) -
             sampleGridSdf(F3{p.x - hx, p.y, p.z}, d, grid)) *
                (0.5f / hx),
            (sampleGridSdf(F3{p.x, p.y + hy, p.z}, d, grid) -
             sampleGridSdf(F3{p.x, p.y - hy, p.z}, d, grid)) *
                (0.5f / hy),
            (sampleGridSdf(F3{p.x, p.y, p.z + hz}, d, grid) -
             sampleGridSdf(F3{p.x, p.y, p.z - hz}, d, grid)) *
                (0.5f / hz)};
}

/// World-space gradient of a body's SDF at `x` (not normalized): the spacing stencil for a grid
/// shape, the narrow phase's closed form for every analytic kind.
KOKKOS_INLINE_FUNCTION F3 bodySdfGrad(const SdfBody& a, F3 x, GridView grid) {
  const F3 p = scale3(invRotateVector(a.q, sub3(x, a.pos)), 1.0f / a.s);
  const F3 g =
      (a.d.type == SHAPE_GRID_SDF) ? gridGradSpacing(p, a.d, grid) : sdfGradShape(p, a.d, grid);
  return rotateVector(a.q, g);
}

/// The target B of a refinement: an analytic plane, a static wall SDF, or another body.
struct ContactTarget {
  enum Kind : int { kPlane = 0, kWall = 1, kBody = 2 };
  int kind = kPlane;
  PlaneP plane{};
  WallSdf wall{};
  SdfBody body{};
};

/// The two sample pools a refinement reads: the bodies' grid SDFs and the wall SDFs.
struct SdfPools {
  GridView body;
  GridView wall;
};

/// Signed distance of `x` to the target (positive outside it, in the void).
KOKKOS_INLINE_FUNCTION float targetSdf(const ContactTarget& b, F3 x, const SdfPools& pools) {
  if (b.kind == ContactTarget::kPlane)
    return dot3(sub3(x, b.plane.point), b.plane.normal);
  if (b.kind == ContactTarget::kWall)
    return sampleWallSdf(x, b.wall, pools.wall);
  return bodySdf(b.body, x, pools.body);
}

/// Gradient of a wall SDF at `x` (not normalized): exact for a tree wall, the spacing stencil for
/// a grid wall.
KOKKOS_INLINE_FUNCTION F3 wallSdfGrad(const WallSdf& w, F3 x, GridView wallGrid) {
  if (w.shapeRoot >= 0) {
    peclet::core::Vec3<float> gt;
    (void)peclet::core::geom::evalTreeGrad<float>(
        peclet::core::geom::TablePtr<peclet::core::geom::ShapeNode<float>>{w.nodes}, w.nodeCount,
        w.shapeRoot, toCoreVec(x),
        peclet::core::geom::TablePtr<peclet::core::geom::GridDesc<float>>{nullptr},
        peclet::core::geom::PoolPtr<float>{nullptr}, gt);
    return F3{w.sign * gt.x, w.sign * gt.y, w.sign * gt.z};
  }
  const float hx = 1.0f / w.grid.invSpacing.x, hy = 1.0f / w.grid.invSpacing.y,
              hz = 1.0f / w.grid.invSpacing.z;
  return F3{(sampleWallSdf(F3{x.x + hx, x.y, x.z}, w, wallGrid) -
             sampleWallSdf(F3{x.x - hx, x.y, x.z}, w, wallGrid)) *
                (0.5f / hx),
            (sampleWallSdf(F3{x.x, x.y + hy, x.z}, w, wallGrid) -
             sampleWallSdf(F3{x.x, x.y - hy, x.z}, w, wallGrid)) *
                (0.5f / hy),
            (sampleWallSdf(F3{x.x, x.y, x.z + hz}, w, wallGrid) -
             sampleWallSdf(F3{x.x, x.y, x.z - hz}, w, wallGrid)) *
                (0.5f / hz)};
}

/// Gradient of the target's SDF at `x` (not normalized): exact for a plane, wallSdfGrad for a
/// wall, bodySdfGrad for a body.
KOKKOS_INLINE_FUNCTION F3 targetSdfGrad(const ContactTarget& b, F3 x, const SdfPools& pools) {
  if (b.kind == ContactTarget::kPlane)
    return b.plane.normal;
  if (b.kind == ContactTarget::kBody)
    return bodySdfGrad(b.body, x, pools.body);
  return wallSdfGrad(b.wall, x, pools.wall);
}

/// Result of one refinement: the contact point x (on A's surface), the target's unit outward
/// normal there, the target distance phi_B(x) (< 0: penetration) and the status.
struct ContactPoint {
  F3 x{0, 0, 0};
  F3 normal{0, 0, 0};
  float depth = 0.0f;
  int status = kContactPointInvalid;
};

/// The refinement's length scales: the first (probe) step's length and the smallest tangential
/// curvature (1 / length) a secant step must measure for the deepest point to count as unique.
struct ContactPointScales {
  float probeLen;
  float minCurvature;
};

/// One Newton projection of `x` onto phi_A = 0 along grad phi_A. False on a degenerate gradient.
KOKKOS_INLINE_FUNCTION bool projectOntoSurface(const SdfBody& a, F3& x, GridView sdfGrid) {
  const F3 g = bodySdfGrad(a, x, sdfGrid);
  const float gg = dot3(g, g);
  if (!(gg > 1e-12f))
    return false;
  x = sub3(x, scale3(g, bodySdf(a, x, sdfGrid) / gg));
  return true;
}

/// The final contact point at `x`: projected onto A's surface, with the target's normal and
/// distance there (status kContactPointInvalid on a degenerate gradient).
KOKKOS_INLINE_FUNCTION ContactPoint finishContactPoint(const SdfBody& a, const ContactTarget& b,
                                                       F3 x, const SdfPools& pools) {
  ContactPoint r;
  if (!projectOntoSurface(a, x, pools.body))
    return r;
  const F3 gB = targetSdfGrad(b, x, pools);
  const float lB = len3(gB);
  if (!(lB > 1e-6f))
    return r;
  r.x = x;
  r.normal = scale3(gB, 1.0f / lB);
  r.depth = targetSdf(b, x, pools);
  r.status = kContactPointRefined;
  return r;
}

/// The deepest point of A's surface in target B near `x0` (file comment): at most `maxSteps`
/// projected tangential steps, the first a probe of length `sc.probeLen`, then secant steps until
/// one is shorter than kContactPointStop * `sc.probeLen`. Returns kContactPointStationary when the
/// start already satisfies the contact condition (|y| below 1e-4) and kContactPointFlat when a step
/// measures no tangential curvature above `sc.minCurvature`; the caller applies the remaining
/// validity tests (contactPointValid).
KOKKOS_INLINE_FUNCTION ContactPoint refineContactPoint(const SdfBody& a, const ContactTarget& b,
                                                       F3 x0, const ContactPointScales& sc,
                                                       const SdfPools& pools,
                                                       int maxSteps = kContactPointSteps) {
  ContactPoint r;
  F3 x = x0, xPrev{0, 0, 0}, yPrev{0, 0, 0};
  for (int k = 0; k < maxSteps; ++k) {
    if (!projectOntoSurface(a, x, pools.body))
      return r;
    const F3 gA = bodySdfGrad(a, x, pools.body), gB = targetSdfGrad(b, x, pools);
    const float lA = len3(gA), lB = len3(gB);
    if (!(lA > 1e-6f) || !(lB > 1e-6f))
      return r;
    const F3 nA = scale3(gA, 1.0f / lA), nB = scale3(gB, 1.0f / lB);
    const F3 y = sub3(nB, scale3(nA, dot3(nB, nA)));  // P_t grad phi_B; zero at the optimum
    float alpha;                                      // the step is -alpha * y
    if (k == 0) {
      const float ly = len3(y);
      r.status = kContactPointStationary;
      if (ly < 1e-4f)
        return r;
      alpha = sc.probeLen / ly;
    } else {
      const F3 s = sub3(x, xPrev), dy = sub3(y, yPrev);
      const float ss = dot3(s, s), sy = dot3(s, dy);
      r.status = kContactPointFlat;
      if (!(sy > sc.minCurvature * ss))
        return r;
      alpha = ss / sy;
    }
    xPrev = x;
    yPrev = y;
    x = sub3(x, scale3(y, alpha));
    if (k > 0 && alpha * len3(y) < kContactPointStop * sc.probeLen)
      break;
  }
  return finishContactPoint(a, b, x, pools);
}

/// What a refined point is checked against: the start, the largest admissible distance from it,
/// the smallest target distance among the manifold's active shell points, and the tolerance of
/// the surface and depth tests.
struct ContactPointLimits {
  F3 x0;
  float maxShift;
  float minDist;
  float tol;
};

/// The validity test of a refined point (D2 fallback): finite, on A's surface, at least as deep as
/// the deepest active shell point, and within the bounded distance of the start. Returns
/// kContactPointRefined for a valid point, the refinement's own status when it stopped early,
/// and otherwise the first test that failed (Invalid: non-finite; OffSurface; Shallow; Far).
KOKKOS_INLINE_FUNCTION int contactPointStatus(const ContactPoint& cp, const SdfBody& a,
                                              const ContactPointLimits& lim, GridView sdfGrid) {
  if (cp.status != kContactPointRefined)
    return cp.status;
  if (!(Kokkos::isfinite(cp.x.x) && Kokkos::isfinite(cp.x.y) && Kokkos::isfinite(cp.x.z) &&
        Kokkos::isfinite(cp.depth)))
    return kContactPointInvalid;
  if (!(Kokkos::fabs(bodySdf(a, cp.x, sdfGrid)) <= lim.tol))
    return kContactPointOffSurface;
  if (!(cp.depth <= lim.minDist + lim.tol))
    return kContactPointShallow;
  return len3(sub3(cp.x, lim.x0)) <= lim.maxShift ? kContactPointRefined : kContactPointFar;
}

/// The manifold of `mf` rewritten as num_points copies of ONE contact at the refined point, in the
/// narrow phase's form (normal = B's outward normal, rA / rB the surface points on A / B,
/// pA = pB + normal * dist), transformed and aligned exactly like a detected one. `ids` are the
/// contact's probe body and target (a body slot or wallContactId); `posA` is A's centre and
/// `originB` B's centre for a body (a wall stores its world point: origin 0). num_points and the
/// boundary averages are kept.
struct ContactIds {
  int probe;
  int target;
};
KOKKOS_INLINE_FUNCTION ManifoldC onePointManifold(ManifoldC mf, const ContactPoint& cp,
                                                  ContactIds ids, F3 posA, F3 originB) {
  ContactC c{};
  c.bodyA = ids.probe;
  c.bodyB = ids.target;
  c.normal = F4{cp.normal.x, cp.normal.y, cp.normal.z, 0.0f};
  const F3 rA = sub3(cp.x, posA);
  const F3 rB = sub3(sub3(cp.x, scale3(cp.normal, cp.depth)), originB);
  c.rA = F4{rA.x, rA.y, rA.z, 0.0f};
  c.rB = F4{rB.x, rB.y, rB.z, 0.0f};
  c.dist = Kokkos::fmin(cp.depth, 0.0f);  // active: transformContact drops dist > 0
  const ManifoldC one = transformContact(c);
  const float k = static_cast<float>(mf.num_points);
  mf.normal_sum = F4{one.normal_sum.x * k, one.normal_sum.y * k, one.normal_sum.z * k, 0.0f};
  mf.torque_armA_sum =
      F4{one.torque_armA_sum.x * k, one.torque_armA_sum.y * k, one.torque_armA_sum.z * k, 0.0f};
  mf.torque_armB_sum =
      F4{one.torque_armB_sum.x * k, one.torque_armB_sum.y * k, one.torque_armB_sum.z * k, 0.0f};
  mf.rA_sum = F4{one.rA_sum.x * k, one.rA_sum.y * k, one.rA_sum.z * k, 0.0f};
  mf.rB_sum = F4{one.rB_sum.x * k, one.rB_sum.y * k, one.rB_sum.z * k, 0.0f};
  return mf;
}

/// Per-manifold summary of its active contacts that the refinement reads (filled atomically, so
/// independent of the contact order): the bounding box of the active shell points (world), the
/// smallest target distance, the tangential extent of the active set (the largest distance of an
/// active shell point from the manifold's centroid in the plane normal to its normal), the
/// extremes of the probe body, the target id and the reverse flag (equal extremes: one probe body
/// against one target in forward orientation), the world sizes of probe and target, and the
/// outcome (`status`: -1 not eligible, else a ContactPointStatus).
struct ManifoldSeed {
  float lo[3], hi[3];
  float minDist;
  float spread;
  float sizeA, sizeB;      // scale * globalScale of the probe body / target body
  int probeLo, probeHi;    // contact bodyA (the probe body)
  int targetLo, targetHi;  // contact bodyB (a body slot, or wallContactId)
  int reverse;             // any two-way reverse contact (normal.w != 0)
  int status;
};

/// Whether a probe body enters the refinement: a grid SDF with a point shell (analytic shapes,
/// spheres included, keep their path bitwise).
KOKKOS_INLINE_FUNCTION bool refinableShape(const ShapeDesc& d) {
  return d.type == SHAPE_GRID_SDF && d.numPoints > 0;
}

/// The plane or wall SDF a wall contact id `ib` (wallContactId) names: the planes come first.
KOKKOS_INLINE_FUNCTION ContactTarget boundaryTarget(int ib,
                                                    Kokkos::View<const PlaneP*, CpMem> planes,
                                                    int numPlanes,
                                                    Kokkos::View<const WallSdf*, CpMem> walls) {
  ContactTarget b;
  const int wi = wallIndexOf(ib);
  b.kind = wi < numPlanes ? ContactTarget::kPlane : ContactTarget::kWall;
  if (b.kind == ContactTarget::kPlane)
    b.plane = planes(wi);
  else
    b.wall = walls(wi - numPlanes);
  return b;
}

/// The probe body's mean active arm in a manifold, i.e. the centroid of its active shell points
/// relative to the probe's centre (the reduction's canonical arm is B's when the pair is flipped).
KOKKOS_INLINE_FUNCTION F3 probeArm(const ManifoldC& mf, int probe) {
  const F4 armSum = probe == mf.bodyA ? mf.rA_sum : mf.rB_sum;
  const float invN = 1.0f / static_cast<float>(mf.num_points);
  return F3{armSum.x * invN, armSum.y * invN, armSum.z * invN};
}

/// An estimate of the shell spacing of a probe body: sqrt(area / N) of its bounding sphere.
KOKKOS_INLINE_FUNCTION float shellSpacing(const SdfBody& a) {
  return a.d.params.x * a.s * Kokkos::sqrt(12.566371f / static_cast<float>(a.d.numPoints));
}

/// The largest tangential extent of a one-patch active set (D3 guard): three shell spacings plus
/// twice the chord half-width sqrt(2 R_b |d|) of the bounding sphere cut at the deepest active
/// depth d. A wider active set is taken to hold several separate patches and is not refined.
KOKKOS_INLINE_FUNCTION float patchSpreadBound(const SdfBody& a, float minDist) {
  return 3.0f * shellSpacing(a) +
         2.0f * Kokkos::sqrt(2.0f * a.d.params.x * a.s * Kokkos::fabs(minDist));
}

/// The start and the limits of a seeded manifold's refinement. Start: the centroid of the active
/// shell points (probeArm). Length scales: the grid spacing `h` (tolerance) and the shell spacing
/// estimate (the distance bound).
KOKKOS_INLINE_FUNCTION ContactPointLimits contactPointLimits(const ManifoldC& mf,
                                                             const ManifoldSeed& z,
                                                             const SdfBody& a, float h) {
  const F3 ext{z.hi[0] - z.lo[0], z.hi[1] - z.lo[1], z.hi[2] - z.lo[2]};
  return ContactPointLimits{add3(a.pos, probeArm(mf, z.probeLo)),
                            2.0f * (len3(ext) + shellSpacing(a)), z.minDist, 0.25f * h};
}

/// Distance of the active shell point `p` of probe body `probe` (centre `posProbe`) from the
/// manifold's centroid in the plane normal to the manifold's normal (0 on a degenerate normal).
KOKKOS_INLINE_FUNCTION float tangentialOffset(const ManifoldC& mf, int probe, F3 posProbe, F3 p) {
  const F3 nS{mf.normal_sum.x, mf.normal_sum.y, mf.normal_sum.z};
  const float ln = len3(nS);
  if (!(ln > 0.0f) || mf.num_points <= 0)
    return 0.0f;
  const F3 n = scale3(nS, 1.0f / ln);
  const F3 d = sub3(p, add3(posProbe, probeArm(mf, probe)));
  return len3(sub3(d, scale3(n, dot3(d, n))));
}

/// The bodies and boundaries a refinement reads: the predicted pose the narrow phase detected
/// with, the shapes, both sample pools, the planes and the wall SDFs.
struct ContactPointScene {
  PosView pos;
  QuatView quat;
  ContactShapes shapes;
  GridView sdfGrid;
  Kokkos::View<const PlaneP*, CpMem> planes;
  int numPlanes;
  Kokkos::View<const WallSdf*, CpMem> walls;
  GridView wallGrid;
};

/// The per-manifold scratch and the device counters of a refinement: `seed` holds at least nm
/// entries (grow-only, owned by the caller so no step allocates), `counts(0/1)` = refined / kept
/// manifolds of the last call.
struct ContactPointScratch {
  Kokkos::View<ManifoldSeed*, CpMem> seed;
  Kokkos::View<int[2], CpMem> counts;
};

/// The contacts a refinement reads: [0, num) with their manifold slots (contactSlot of
/// reduceContactsToManifolds).
struct ContactSlots {
  Kokkos::View<const ContactC*, CpMem> contacts;
  Kokkos::View<const int*, CpMem> slot;
  int num;
};

/// The refined point of one seeded manifold against its single target `b`, with its final
/// ContactPointStatus in `status`: the D3 extent guard, then the refinement from the centroid and
/// its validity test.
KOKKOS_INLINE_FUNCTION ContactPoint seededContactPoint(const ManifoldC& mf, const ManifoldSeed& z,
                                                       const SdfBody& a, const ContactTarget& b,
                                                       const SdfPools& pools) {
  ContactPoint cp;
  cp.status = kContactPointSpread;
  if (z.spread > patchSpreadBound(a, z.minDist))
    return cp;  // several patches: the centroid stays (D3 guard)
  const float h = a.s / Kokkos::fmax(a.d.grid.invSpacing.x,
                                     Kokkos::fmax(a.d.grid.invSpacing.y, a.d.grid.invSpacing.z));
  const ContactPointLimits lim = contactPointLimits(mf, z, a, h);
  cp = refineContactPoint(a, b, lim.x0, ContactPointScales{h, 0.01f / (a.d.params.x * a.s)}, pools);
  cp.status = contactPointStatus(cp, a, lim, pools.body);
  return cp;
}

/// Refine the contact point of every eligible manifold in [0, nm) (file comment) and rewrite its
/// normal_sum / torque_arm*_sum / rA_sum / rB_sum as num_points copies of ONE contact at the
/// refined point (onePointManifold) -- so solveVelocityColoredGS sees exactly a one-point manifold.
/// A manifold that is not eligible or whose point fails a validity test is left bit for bit
/// unchanged. Sets `counts(0)` to the refined manifolds and `counts(1)` to the eligible manifolds
/// kept at the centroid. Three launches on the default instance (seed init with the counter reset,
/// seed per contact, refine per manifold with one counter atomic each), no fence and no
/// allocation: the solve's kernels follow in stream order.
inline void refineManifoldContactPoints(const ContactSlots& cs,
                                        Kokkos::View<ManifoldC*, CpMem> manifolds, int nm,
                                        const ContactPointScene& scene,
                                        const ContactPointScratch& scratch) {
  const int nc = cs.num;
  CpExec space;
  if (nm <= 0 || nc <= 0 || static_cast<int>(cs.slot.extent(0)) < nc ||
      static_cast<int>(scratch.seed.extent(0)) < nm) {
    Kokkos::deep_copy(space, scratch.counts, 0);  // nothing refined (async)
    return;
  }
  const Kokkos::View<ManifoldSeed*, CpMem> seed = scratch.seed;
  const Kokkos::View<int[2], CpMem> counts = scratch.counts;
  const Kokkos::View<const ContactC*, CpMem> contacts = cs.contacts;
  const Kokkos::View<const int*, CpMem> contactSlot = cs.slot;
  const PosView pos = scene.pos;
  const QuatView quat = scene.quat;
  const ScalarF scale = scene.shapes.scale;
  const ScalarI shapeId = scene.shapes.shapeId;
  const Kokkos::View<const ShapeDesc*, CpMem> shapes = scene.shapes.shapes;
  const float globalScale = scene.shapes.globalScale;
  const GridView sdfGrid = scene.sdfGrid, wallGrid = scene.wallGrid;
  const Kokkos::View<const PlaneP*, CpMem> planes = scene.planes;
  const int numPlanes = scene.numPlanes;
  const Kokkos::View<const WallSdf*, CpMem> walls = scene.walls;
  constexpr float kBig = 3.0e38f;
  constexpr int kIntMax = 0x7fffffff;
  Kokkos::parallel_for(
      "peclet::dem::cpt::seed_init", Kokkos::RangePolicy<CpExec>(space, 0, nm),
      KOKKOS_LAMBDA(int m) {
        ManifoldSeed z;
        for (int c = 0; c < 3; ++c) {
          z.lo[c] = kBig;
          z.hi[c] = -kBig;
        }
        z.minDist = kBig;
        z.spread = 0.0f;
        z.sizeA = z.sizeB = 0.0f;
        z.probeLo = z.targetLo = kIntMax;
        z.probeHi = z.targetHi = -kIntMax;
        z.reverse = 0;
        z.status = -1;
        seed(m) = z;
        if (m == 0)
          counts(0) = counts(1) = 0;
      });
  Kokkos::parallel_for(
      "peclet::dem::cpt::seed", Kokkos::RangePolicy<CpExec>(space, 0, nc), KOKKOS_LAMBDA(int i) {
        const ContactC c = contacts(i);
        const int m = contactSlot(i);
        if (c.dist > 0.0f || m < 0 || m >= nm)
          return;  // inactive (as in transformContact), or a manifold outside the solved range
        const F3 posA = ldF3(pos, c.bodyA);
        const F3 p = add3(posA, F3{c.rA.x, c.rA.y, c.rA.z});
        const float pc[3] = {p.x, p.y, p.z};
        ManifoldSeed& z = seed(m);
        for (int k = 0; k < 3; ++k) {
          Kokkos::atomic_min(&z.lo[k], pc[k]);
          Kokkos::atomic_max(&z.hi[k], pc[k]);
        }
        Kokkos::atomic_min(&z.minDist, c.dist);
        Kokkos::atomic_max(&z.spread, tangentialOffset(manifolds(m), c.bodyA, posA, p));
        // every contact of a forward pair writes the same sizes; max keeps the write defined
        Kokkos::atomic_max(&z.sizeA, scale(c.bodyA) * globalScale);
        if (c.bodyB >= 0)
          Kokkos::atomic_max(&z.sizeB, scale(c.bodyB) * globalScale);
        Kokkos::atomic_min(&z.probeLo, c.bodyA);
        Kokkos::atomic_max(&z.probeHi, c.bodyA);
        Kokkos::atomic_min(&z.targetLo, c.bodyB);
        Kokkos::atomic_max(&z.targetHi, c.bodyB);
        if (normalOfA(c))
          Kokkos::atomic_max(&z.reverse, 1);
      });
  Kokkos::parallel_for(
      "peclet::dem::cpt::refine", Kokkos::RangePolicy<CpExec>(space, 0, nm), KOKKOS_LAMBDA(int m) {
        const ManifoldC mf = manifolds(m);
        ManifoldSeed& z = seed(m);
        const int ia = z.probeLo, ib = z.targetLo;
        if (mf.num_points <= 0 || ia != z.probeHi)
          return;
        const SdfBody a{ldF3(pos, ia), ldF4(quat, ia), z.sizeA, shapes(shapeId(ia))};
        if (!refinableShape(a.d))
          return;  // not eligible: status stays -1, not counted
        ContactTarget b;
        ContactPoint cp;  // status kContactPointInvalid: several walls or a two-way pair (D3)
        if (ib == z.targetHi && z.reverse == 0) {
          if (ib >= 0) {
            b.kind = ContactTarget::kBody;
            b.body = SdfBody{ldF3(pos, ib), ldF4(quat, ib), z.sizeB, shapes(shapeId(ib))};
          } else {
            b = boundaryTarget(ib, planes, numPlanes, walls);
          }
          cp = seededContactPoint(mf, z, a, b, SdfPools{sdfGrid, wallGrid});
        }
        z.status = cp.status;
        if (z.status == kContactPointRefined)
          manifolds(m) = onePointManifold(mf, cp, ContactIds{ia, ib}, a.pos, b.body.pos);
        Kokkos::atomic_add(&counts(z.status == kContactPointRefined ? 0 : 1), 1);
      });
}

}  // namespace peclet::dem

#endif  // DEM_CONTACT_POINT_HPP
