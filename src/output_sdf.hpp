/// @file
/// @brief dem — portable (Kokkos) SDF-grid reconstruction: the get_sdf_grid pipeline.
///
/// Kokkos port of output_sdf.cu (init_grid + splat_particles + Jacobi-Eikonal solve). For each grid
/// voxel: (1) init to +inf (farValue), (2) SPLAT — every particle writes the EXACT transformed
/// analytic SDF over its AABB band via atomic-min (and marks those cells fixed), (3) EIKONAL — a
/// Jacobi fast-iterative-method propagates the (positive) distance into the far field,
/// periodic-wrapped, with each axis's own voxel spacing (eikonalUpdate). A faithful copy of the
/// CUDA kernels (same band, same bounding radius, same quadratic solve, same max(res)*4 iteration
/// cap), over the Kokkos particle SoA + the ported analytic SDFs. Deterministic (atomic-min +
/// Jacobi) -> matches CUDA for the same particle configuration. Runs on any Kokkos backend.
#ifndef DEM_OUTPUT_SDF_HPP
#define DEM_OUTPUT_SDF_HPP

#include <algorithm>
#include <Kokkos_Core.hpp>
#include <vector>

#include "dem_portable.hpp"  // F3/F4, invRotateVector, ShapeKind
#include "narrowphase.hpp"   // ShapeDesc, sdfEvalShape, CpExec/CpMem, view aliases

namespace peclet::dem {

/// The least value of a voxel without a neighbour value yet; a larger domain takes its extent
/// (farValue).
inline constexpr float kSdfFar = 100.0f;

/// Farther than any distance in a domain of this size.
inline float farValue(F3 dmin, F3 dmax) {
  return std::max(kSdfFar, (dmax.x - dmin.x) + (dmax.y - dmin.y) + (dmax.z - dmin.z));
}

/// First-order upwind (Godunov) solution u of |grad u| = 1 at a cubic voxel of side h, from the
/// smaller neighbour value of each axis: the largest set of the lowest values for which u is above
/// all of them, sum_k ((u - value_k) / h)^2 = 1.
KOKKOS_INLINE_FUNCTION float eikonalUpdateCubic(float a, float b, float c, float h) {
  if (a > b) {
    float t = a;
    a = b;
    b = t;
  }
  if (b > c) {
    float t = b;
    b = c;
    c = t;
  }
  if (a > b) {
    float t = a;
    a = b;
    b = t;
  }
  float u = kSdfFar, u1 = a + h;
  if (u1 <= b)
    u = u1;
  else {
    const float d2 = 2.0f * h * h - (a - b) * (a - b);
    float u2 = (d2 < 0.0f) ? kSdfFar : (a + b + Kokkos::sqrt(d2)) * 0.5f;
    if (u2 <= c)
      u = u2;
    else {
      const float s = a + b + c, qd = s * s - 3.0f * (a * a + b * b + c * c - h * h);
      u = (qd < 0.0f) ? kSdfFar : (s + Kokkos::sqrt(qd)) / 3.0f;
    }
  }
  return u;
}

/// The same with a spacing per axis: sum_k ((u - value_k) / spacing_k)^2 = 1. With equal spacings
/// it equals eikonalUpdateCubic up to rounding; cubic grids keep that one, and so their results.
KOKKOS_INLINE_FUNCTION float eikonalUpdate(F3 values, F3 spacings) {
  float value[3] = {values.x, values.y, values.z};
  float spacing[3] = {spacings.x, spacings.y, spacings.z};
  auto order = [&](int i, int j) {
    if (value[i] > value[j]) {
      const float v = value[i], h = spacing[i];
      value[i] = value[j];
      spacing[i] = spacing[j];
      value[j] = v;
      spacing[j] = h;
    }
  };
  order(0, 1);
  order(1, 2);
  order(0, 1);
  const float a = value[0], b = value[1], c = value[2], h = spacing[0];
  const float u1 = a + h;
  if (u1 <= b)
    return u1;
  // Weights relative to the first spacing, so that they are of order one in any length unit.
  const float wb = (h / spacing[1]) * (h / spacing[1]), wc = (h / spacing[2]) * (h / spacing[2]);
  const float w2 = 1.0f + wb;
  const float d2 = w2 * h * h - wb * (a - b) * (a - b);
  const float u2 = (d2 < 0.0f) ? kSdfFar : (a + wb * b + Kokkos::sqrt(d2)) / w2;
  if (u2 <= c)
    return u2;
  const float w3 = w2 + wc;
  const float d3 =
      w3 * h * h - wb * (a - b) * (a - b) - wc * (a - c) * (a - c) - wb * wc * (b - c) * (b - c);
  return (d3 < 0.0f) ? kSdfFar : (a + wb * b + wc * c + Kokkos::sqrt(d3)) / w3;
}

/// One Jacobi sweep of the far field over the voxels that the splat left free, periodic-wrapped.
/// Cubic voxels have a kernel of their own: in one kernel with the general update a device compiler
/// contracts the arithmetic differently, and the results of cubic grids would change.
template <bool Cubic>
struct EikonalSweep {
  Kokkos::View<float*, CpMem> din, dout;
  Kokkos::View<int*, CpMem> st;  // 1 = fixed by the splat
  int rx, ry, rz;
  bool px, py, pz;
  F3 vox;
  float h;        // = vox.x, the side of a cubic voxel
  float farDist;  // farValue: the distance beyond a closed boundary

  KOKKOS_INLINE_FUNCTION void operator()(long idx) const {
    if (st(idx) == 1) {
      dout(idx) = din(idx);
      return;
    }
    const long sy = rx, sz = (long)rx * ry;
    const int z = (int)(idx / sz);
    const long rem = idx % sz;
    const int y = (int)(rem / sy), x = (int)(rem % sy);
    float xm = farDist, xp = farDist, ym = farDist, yp = farDist, zm = farDist, zp = farDist;
    if (x > 0)
      xm = din(idx - 1);
    else if (px)
      xm = din(idx - 1 + rx);
    if (x < rx - 1)
      xp = din(idx + 1);
    else if (px)
      xp = din(idx + 1 - rx);
    if (y > 0)
      ym = din(idx - sy);
    else if (py)
      ym = din((long)z * sz + (long)(ry - 1) * sy + x);
    if (y < ry - 1)
      yp = din(idx + sy);
    else if (py)
      yp = din((long)z * sz + x);
    if (z > 0)
      zm = din(idx - sz);
    else if (pz)
      zm = din((long)(rz - 1) * sz + (long)y * sy + x);
    if (z < rz - 1)
      zp = din(idx + sz);
    else if (pz)
      zp = din((long)y * sy + x);
    const float a = Kokkos::fmin(xm, xp), b = Kokkos::fmin(ym, yp), c = Kokkos::fmin(zm, zp);
    if constexpr (Cubic)
      dout(idx) = eikonalUpdateCubic(a, b, c, h);
    else
      dout(idx) = eikonalUpdate(F3{a, b, c}, vox);
  }
};

// Generate the SDF grid (flat, x-fastest: i = x + y*rx + z*rx*ry; negative inside solid) over
// [min,max], sampled at the cell centres min + (i + 1/2) (max - min) / res.
/// `globalScale` multiplies every per-particle `scale`, exactly as the narrow-phase does
/// (narrowphase.hpp: `effScale = scale(i) * globalScale`). It defaults to 1 so existing callers are
/// unchanged; passing the simulation's real value is what makes the exported field agree with the
/// simulated geometry. Reads `bodies` (pos, quat, scale, shapeId).
inline std::vector<float> generateSdf(int rx, int ry, int rz, F3 dmin, F3 dmax, int numReal,
                                      const BodyState& bodies,
                                      Kokkos::View<const ShapeDesc*, CpMem> shapes, bool px,
                                      bool py, bool pz, GridView sdfGrid = GridView{},
                                      float globalScale = 1.0f) {
  const PosView pos = bodies.pos;
  const QuatView quat = bodies.quat;
  const ScalarF scale = bodies.scale;
  const ScalarI shapeId = bodies.shapeId;
  CpExec space;
  const long total = (long)rx * ry * rz;
  const F3 origin = dmin;
  const F3 vox{(dmax.x - dmin.x) / rx, (dmax.y - dmin.y) / ry, (dmax.z - dmin.z) / rz};

  Kokkos::View<float*, CpMem> grid("sdf_grid", total);
  Kokkos::View<int*, CpMem> state("sdf_state", total);
  const float farDist = farValue(dmin, dmax);
  Kokkos::deep_copy(grid, farDist);
  Kokkos::deep_copy(state, 0);

  // SPLAT: each particle writes the exact analytic signed distance over its AABB band (atomic-min).
  Kokkos::parallel_for(
      "peclet::dem::sdf::splat", Kokkos::RangePolicy<CpExec>(space, 0, numReal),
      KOKKOS_LAMBDA(int i) {
        const F3 pw = loadF3(pos, i);
        const F4 q = loadF4(quat, i);
        // scale * globalScale -- the SAME effective scale the narrow-phase applies. Using the
        // bare per-particle scale here (the old behaviour) made the exported SDF disagree with the
        // simulated geometry whenever global_scale != 1: the splat drew bodies at the wrong size
        // and the AABB band was sized for that wrong size too.
        const float sc = scale(i) * globalScale;
        const ShapeDesc shp = shapes(shapeId(i));
        float rbound = 1.0f;
        if (shp.type == HOLLOW_CYLINDER) {
          const float r = shp.params.x, h = shp.params.y;
          rbound = Kokkos::sqrt(r * r + (h * 0.5f) * (h * 0.5f));
        } else if (shp.type == BOX) {
          const F4 e = shp.params;  // half-extents
          rbound = Kokkos::sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        } else if (shp.type == SPHERE)
          rbound = shp.params.x;
        else if (shp.type == SHAPE_GRID_SDF || shp.type == SHAPE_SCENE)
          rbound = shp.params.x;  // canonical bounding radius stored in params.x
        rbound *= sc;
        rbound *= 1.2f;

        int minx = (int)Kokkos::floor((pw.x - rbound - origin.x) / vox.x),
            maxx = (int)Kokkos::ceil((pw.x + rbound - origin.x) / vox.x);
        int miny = (int)Kokkos::floor((pw.y - rbound - origin.y) / vox.y),
            maxy = (int)Kokkos::ceil((pw.y + rbound - origin.y) / vox.y);
        int minz = (int)Kokkos::floor((pw.z - rbound - origin.z) / vox.z),
            maxz = (int)Kokkos::ceil((pw.z + rbound - origin.z) / vox.z);
        if (!px) {
          minx = minx < 0 ? 0 : minx;
          maxx = maxx > rx - 1 ? rx - 1 : maxx;
        }
        if (!py) {
          miny = miny < 0 ? 0 : miny;
          maxy = maxy > ry - 1 ? ry - 1 : maxy;
        }
        if (!pz) {
          minz = minz < 0 ? 0 : minz;
          maxz = maxz > rz - 1 ? rz - 1 : maxz;
        }

        for (int z = minz; z <= maxz; ++z)
          for (int y = miny; y <= maxy; ++y)
            for (int x = minx; x <= maxx; ++x) {
              const F3 vp{origin.x + (x + 0.5f) * vox.x, origin.y + (y + 0.5f) * vox.y,
                          origin.z + (z + 0.5f) * vox.z};
              const F3 prel = sub3(vp, pw);
              const F3 plocal = scale3(invRotateVector(q, prel), 1.0f / sc);
              const float dist = sdfEvalShape(plocal, shp, sdfGrid) * sc;
              const int wx = (x % rx + rx) % rx, wy = (y % ry + ry) % ry, wz = (z % rz + rz) % rz;
              if (!px && (x < 0 || x >= rx))
                continue;
              if (!py && (y < 0 || y >= ry))
                continue;
              if (!pz && (z < 0 || z >= rz))
                continue;
              const long vi = (long)wz * rx * ry + (long)wy * rx + wx;
              Kokkos::atomic_min(&grid(vi), dist);
              if (dist < rbound)
                state(vi) = 1;
            }
      });
  space.fence();

  // EIKONAL: Jacobi fast-iterative-method (ping-pong), max(res)*4 iterations, periodic wrap.
  Kokkos::View<float*, CpMem> grid2("sdf_grid2", total);
  const int iters = Kokkos::max(Kokkos::max(rx, ry), rz) * 4;
  const bool cubic = vox.x == vox.y && vox.y == vox.z;
  Kokkos::View<float*, CpMem> in = grid, out = grid2;
  for (int it = 0; it < iters; ++it) {
    const EikonalSweep<true> cubicSweep{in, out, state, rx,  ry,    rz,
                                        px, py,  pz,    vox, vox.x, farDist};
    const EikonalSweep<false> sweep{in, out, state, rx, ry, rz, px, py, pz, vox, vox.x, farDist};
    const Kokkos::RangePolicy<CpExec> voxels(space, 0, total);
    if (cubic)
      Kokkos::parallel_for("peclet::dem::sdf::eikonal", voxels, cubicSweep);
    else
      Kokkos::parallel_for("peclet::dem::sdf::eikonal", voxels, sweep);
    space.fence();
    auto tmp = in;
    in = out;
    out = tmp;
  }

  std::vector<float> h_grid(total);
  auto hv = Kokkos::create_mirror_view(in);
  Kokkos::deep_copy(hv, in);
  for (long i = 0; i < total; ++i)
    h_grid[i] = hv(i);
  return h_grid;
}

}  // namespace peclet::dem

#endif  // DEM_OUTPUT_SDF_HPP
