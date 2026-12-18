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
/// The iteration is a fixed-count projected descent: project onto phi_A = 0 along grad phi_A,
/// step against y = P_t grad phi_B (P_t: projector onto A's tangent plane), whose zero is the
/// first-order contact condition grad phi_A || -grad phi_B. The first step is a probe of one SDF
/// grid spacing; later steps take a secant (Barzilai-Borwein) estimate of the tangential curvature
/// along the previous step. A grid SDF's gradient is the central difference with a stencil of ONE
/// GRID SPACING per axis (not the narrow phase's eps = 1e-4): on a trilinear field the small
/// stencil returns the cell-wise constant slope, whose zero sits on a cell face (an O(h) error, and
/// the secant diverges on it), while the h stencil cancels the interpolation error of a quadratic
/// exactly (O(h^2)). Measured on the G3 ellipsoid: support-point error <= 0.21 mm with the h
/// stencil, up to 125 mm with eps = 1e-4.
///
/// The refined point is kept only when it is valid (finite; on A's surface; at least as deep as
/// the deepest active shell point; within a bounded distance of the start; a measurably curved,
/// i.e. unique, deepest point); otherwise the manifold is left exactly as the reduction wrote it.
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

/// Tangential steps of the refinement (one probe + secant steps). Measured on the G3 ellipsoid:
/// 3 steps reach the grid floor (0.21 mm); 4 keep a margin for 2-D (anisotropic) offsets.
inline constexpr int kContactPointSteps = 4;

/// Validity status of a refined contact point (0 = keep the refined point).
enum ContactPointStatus : int {
  kContactPointRefined = 0,
  kContactPointStationary = 1,  // the start already satisfies the contact condition
  kContactPointFlat = 2,        // no measurable tangential curvature: deepest point not unique
  kContactPointInvalid = 3,     // degenerate gradient, non-finite, off-surface, too shallow or far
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

/// Signed distance of `x` to the target (positive outside it, in the void).
KOKKOS_INLINE_FUNCTION float targetSdf(const ContactTarget& b, F3 x, GridView sdfGrid,
                                       GridView wallGrid) {
  if (b.kind == ContactTarget::kPlane)
    return dot3(sub3(x, b.plane.point), b.plane.normal);
  if (b.kind == ContactTarget::kWall)
    return sampleWallSdf(x, b.wall, wallGrid);
  return bodySdf(b.body, x, sdfGrid);
}

/// Gradient of the target's SDF at `x` (not normalized): exact for a plane and a tree wall, the
/// spacing stencil for a grid wall, bodySdfGrad for a body.
KOKKOS_INLINE_FUNCTION F3 targetSdfGrad(const ContactTarget& b, F3 x, GridView sdfGrid,
                                        GridView wallGrid) {
  if (b.kind == ContactTarget::kPlane)
    return b.plane.normal;
  if (b.kind == ContactTarget::kBody)
    return bodySdfGrad(b.body, x, sdfGrid);
  const WallSdf& w = b.wall;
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

/// Result of one refinement: the contact point x (on A's surface), the target's unit outward
/// normal there, the target distance phi_B(x) (< 0: penetration) and the status.
struct ContactPoint {
  F3 x{0, 0, 0};
  F3 normal{0, 0, 0};
  float depth = 0.0f;
  int status = kContactPointInvalid;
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

/// The deepest point of A's surface in target B near `x0` (file comment): kContactPointSteps
/// projected tangential steps, the first a probe of length `probeLen`, then secant steps. Returns
/// kContactPointStationary when the start already satisfies the contact condition (|y| below
/// 1e-4) and kContactPointFlat when a step measures no positive tangential curvature above
/// `minCurvature`; the caller applies the remaining validity tests.
KOKKOS_INLINE_FUNCTION ContactPoint refineContactPoint(const SdfBody& a, const ContactTarget& b,
                                                       F3 x0, float probeLen, float minCurvature,
                                                       GridView sdfGrid, GridView wallGrid) {
  ContactPoint r;
  F3 x = x0, xPrev{0, 0, 0}, yPrev{0, 0, 0};
  for (int k = 0; k < kContactPointSteps; ++k) {
    if (!projectOntoSurface(a, x, sdfGrid))
      return r;
    const F3 gA = bodySdfGrad(a, x, sdfGrid), gB = targetSdfGrad(b, x, sdfGrid, wallGrid);
    const float lA = len3(gA), lB = len3(gB);
    if (!(lA > 1e-6f) || !(lB > 1e-6f))
      return r;
    const F3 nA = scale3(gA, 1.0f / lA), nB = scale3(gB, 1.0f / lB);
    const F3 y = sub3(nB, scale3(nA, dot3(nB, nA)));  // P_t grad phi_B; zero at the optimum
    F3 step;
    if (k == 0) {
      const float ly = len3(y);
      if (ly < 1e-4f) {
        r.status = kContactPointStationary;
        return r;
      }
      step = scale3(y, probeLen / ly);
    } else {
      const F3 s = sub3(x, xPrev), dy = sub3(y, yPrev);
      const float ss = dot3(s, s), sy = dot3(s, dy);
      if (!(sy > minCurvature * ss)) {
        r.status = kContactPointFlat;
        return r;
      }
      step = scale3(y, ss / sy);
    }
    xPrev = x;
    yPrev = y;
    x = sub3(x, step);
  }
  if (!projectOntoSurface(a, x, sdfGrid))
    return r;
  const F3 gB = targetSdfGrad(b, x, sdfGrid, wallGrid);
  const float lB = len3(gB);
  if (!(lB > 1e-6f))
    return r;
  r.x = x;
  r.normal = scale3(gB, 1.0f / lB);
  r.depth = targetSdf(b, x, sdfGrid, wallGrid);
  r.status = kContactPointRefined;
  return r;
}

/// Per-manifold summary of its active contacts that the refinement reads (filled atomically, so
/// independent of the contact order): the bounding box of the active shell points (world), the
/// smallest target distance, and the extremes of the probe body, the target id and the reverse
/// flag -- equal extremes mean one probe body against one target in forward orientation.
struct ManifoldSeed {
  float lo[3], hi[3];
  float minDist;
  int probeLo, probeHi;    // contact bodyA (the probe body)
  int targetLo, targetHi;  // contact bodyB (a body slot, or wallContactId)
  int reverse;             // any two-way reverse contact (normal.w != 0)
};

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

/// Refine the contact point of every eligible manifold in [0, nm) (file comment) and rewrite its
/// normal_sum / torque_arm*_sum / rA_sum / rB_sum as num_points copies of ONE contact at the
/// refined point -- so solveVelocityColoredGS sees exactly a one-point manifold; num_points and
/// the boundary averages (wall velocity, restitution, friction) are left as they are. A manifold
/// that is not eligible or whose point fails a validity test is left bit for bit unchanged.
/// `counts(0)` += refined manifolds, `counts(1)` += eligible manifolds kept at the centroid.
inline void refineManifoldContactPoints(Kokkos::View<const ContactC*, CpMem> contacts, int nc,
                                        Kokkos::View<const int*, CpMem> contactSlot,
                                        Kokkos::View<ManifoldC*, CpMem> manifolds, int nm,
                                        const ContactPointScene& scene,
                                        Kokkos::View<int[2], CpMem> counts) {
  if (nm <= 0 || nc <= 0 || static_cast<int>(contactSlot.extent(0)) < nc)
    return;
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
  CpExec space;
  Kokkos::View<ManifoldSeed*, CpMem> seed(
      Kokkos::view_alloc(space, "peclet::dem::cpt::seed", Kokkos::WithoutInitializing), nm);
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
        z.probeLo = z.targetLo = kIntMax;
        z.probeHi = z.targetHi = -kIntMax;
        z.reverse = 0;
        seed(m) = z;
      });
  Kokkos::parallel_for(
      "peclet::dem::cpt::seed", Kokkos::RangePolicy<CpExec>(space, 0, nc), KOKKOS_LAMBDA(int i) {
        const ContactC c = contacts(i);
        const int m = contactSlot(i);
        if (c.dist > 0.0f || m < 0 || m >= nm)
          return;  // inactive (as in transformContact), or a manifold outside the solved range
        const F3 p = add3(ldF3(pos, c.bodyA), F3{c.rA.x, c.rA.y, c.rA.z});
        const float pc[3] = {p.x, p.y, p.z};
        ManifoldSeed& z = seed(m);
        for (int k = 0; k < 3; ++k) {
          Kokkos::atomic_min(&z.lo[k], pc[k]);
          Kokkos::atomic_max(&z.hi[k], pc[k]);
        }
        Kokkos::atomic_min(&z.minDist, c.dist);
        Kokkos::atomic_min(&z.probeLo, c.bodyA);
        Kokkos::atomic_max(&z.probeHi, c.bodyA);
        Kokkos::atomic_min(&z.targetLo, c.bodyB);
        Kokkos::atomic_max(&z.targetHi, c.bodyB);
        if (normalOfA(c))
          Kokkos::atomic_max(&z.reverse, 1);
      });
  Kokkos::parallel_for(
      "peclet::dem::cpt::refine", Kokkos::RangePolicy<CpExec>(space, 0, nm), KOKKOS_LAMBDA(int m) {
        ManifoldC mf = manifolds(m);
        const ManifoldSeed z = seed(m);
        if (mf.num_points <= 0 || z.probeLo != z.probeHi)
          return;
        const int ia = z.probeLo;
        SdfBody a{ldF3(pos, ia), ldF4(quat, ia), scale(ia) * globalScale, shapes(shapeId(ia))};
        if (a.d.type != SHAPE_GRID_SDF || a.d.numPoints <= 0)
          return;  // analytic shapes (spheres included) keep their path bitwise
        // From here on the manifold is eligible: counted as refined or kept.
        auto keep = [&]() { Kokkos::atomic_add(&counts(1), 1); };
        if (z.targetLo != z.targetHi || z.reverse != 0)
          return keep();  // several walls, or a two-way pair: no single target (D3)
        ContactTarget b;
        const int ib = z.targetLo;
        if (ib < 0) {
          const int wi = wallIndexOf(ib);
          if (wi < numPlanes) {
            b.kind = ContactTarget::kPlane;
            b.plane = planes(wi);
          } else {
            b.kind = ContactTarget::kWall;
            b.wall = walls(wi - numPlanes);
          }
        } else {
          b.kind = ContactTarget::kBody;
          b.body =
              SdfBody{ldF3(pos, ib), ldF4(quat, ib), scale(ib) * globalScale, shapes(shapeId(ib))};
        }
        // Start: the centroid of the active shell points, i.e. the probe body's mean arm (the
        // canonical arm of the reduction is B's when the pair is flipped).
        const bool probeIsCanonA = (ia == mf.bodyA);
        const float invN = 1.0f / static_cast<float>(mf.num_points);
        const F4 armSum = probeIsCanonA ? mf.rA_sum : mf.rB_sum;
        const F3 x0 = add3(a.pos, F3{armSum.x * invN, armSum.y * invN, armSum.z * invN});
        // Length scales: the grid spacing (probe step, surface tolerance) and an estimate of the
        // shell spacing, sqrt(area / N) of the bounding sphere (distance bound).
        const float h =
            a.s / Kokkos::fmax(a.d.grid.invSpacing.x,
                               Kokkos::fmax(a.d.grid.invSpacing.y, a.d.grid.invSpacing.z));
        const float rb = a.d.params.x * a.s;
        const float hShell = rb * Kokkos::sqrt(12.566371f / static_cast<float>(a.d.numPoints));
        const ContactPoint cp = refineContactPoint(a, b, x0, h, 0.01f / rb, sdfGrid, wallGrid);
        if (cp.status != kContactPointRefined)
          return keep();
        const F3 d0 = sub3(cp.x, x0);
        const F3 ext{z.hi[0] - z.lo[0], z.hi[1] - z.lo[1], z.hi[2] - z.lo[2]};
        const float bound = 2.0f * (len3(ext) + hShell);
        const float tol = 0.25f * h;
        const bool finite = Kokkos::isfinite(cp.x.x) && Kokkos::isfinite(cp.x.y) &&
                            Kokkos::isfinite(cp.x.z) && Kokkos::isfinite(cp.depth);
        if (!finite || !(Kokkos::fabs(bodySdf(a, cp.x, sdfGrid)) <= tol) ||
            !(cp.depth <= z.minDist + tol) || !(len3(d0) <= bound))
          return keep();
        // One contact at the refined point, in the narrow phase's form (normal = B's outward
        // normal, rA / rB the surface points on A / B, pA = pB + normal * dist), transformed and
        // aligned exactly like a detected one.
        ContactC c{};
        c.bodyA = ia;
        c.bodyB = ib;
        c.normal = F4{cp.normal.x, cp.normal.y, cp.normal.z, 0.0f};
        const F3 pB = sub3(cp.x, scale3(cp.normal, cp.depth));
        const F3 rA = sub3(cp.x, a.pos);
        const F3 rB = (ib >= 0) ? sub3(pB, b.body.pos) : pB;  // a wall stores its world point
        c.rA = F4{rA.x, rA.y, rA.z, 0.0f};
        c.rB = F4{rB.x, rB.y, rB.z, 0.0f};
        c.dist = Kokkos::fmin(cp.depth, 0.0f);  // active: transformContact drops dist > 0
        const ManifoldC one = transformContact(c);
        const float k = static_cast<float>(mf.num_points);
        auto times = [k](F4 v) { return F4{v.x * k, v.y * k, v.z * k, 0.0f}; };
        mf.normal_sum = times(one.normal_sum);
        mf.torque_armA_sum = times(one.torque_armA_sum);
        mf.torque_armB_sum = times(one.torque_armB_sum);
        mf.rA_sum = times(one.rA_sum);
        mf.rB_sum = times(one.rB_sum);
        manifolds(m) = mf;
        Kokkos::atomic_add(&counts(0), 1);
      });
  space.fence();
}

}  // namespace peclet::dem

#endif  // DEM_CONTACT_POINT_HPP
