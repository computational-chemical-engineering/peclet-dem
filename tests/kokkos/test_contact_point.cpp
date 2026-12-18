// The refined impulsive contact point (contact_point.hpp, docs/impulse_contact_point.md gate G8).
//
// 1. An ellipsoid (1, 0.6, 0.45) sampled on a grid SDF, tilted about y by 0..80 deg over a plane:
//    from starts displaced tangentially by up to 30 mm (about a shell spacing) the refined point
//    must lie within the SDF grid spacing of the analytic support point (gate); the measured
//    error is printed.
// 2. A box sampled on a grid SDF, face down and tilted by 0.3 deg: the deepest point is not
//    unique, so the refinement must NOT report a refined point.
// 3. The launcher on a two-contact manifold of the tilted ellipsoid against the plane: the
//    manifold is rewritten as num_points copies of one contact at the refined point, and the
//    counters read (1 refined, 0 kept).
// Runs on whatever backend Kokkos was built for.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "contact_point.hpp"

using namespace peclet::dem;

namespace {

constexpr float kAxes[3] = {1.0f, 0.6f, 0.45f};
constexpr float kBox[3] = {0.5f, 0.4f, 0.3f};

// Host grid SDF of a shape on bounds 1.15 * half-extent, n nodes per axis (x-fastest), as the
// shape builder stores it. Ellipsoid: (f - 1) / |grad f| with f = sum (x_i / a_i)^2 (the exact zero
// level set, unit gradient on it). Box: the exact box distance.
struct HostGrid {
  int n[3];
  float origin[3], spacing[3];
  std::vector<float> v;
};
HostGrid makeGrid(const float* half, int n, bool box) {
  HostGrid g;
  for (int c = 0; c < 3; ++c) {
    g.n[c] = n;
    g.origin[c] = -1.15f * half[c];
    g.spacing[c] = 2.3f * half[c] / static_cast<float>(n - 1);
  }
  g.v.resize(static_cast<size_t>(n) * n * n);
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const double p[3] = {g.origin[0] + i * g.spacing[0], g.origin[1] + j * g.spacing[1],
                             g.origin[2] + k * g.spacing[2]};
        double val;
        if (box) {
          double q[3], out = 0, mx = -1e30;
          for (int c = 0; c < 3; ++c) {
            q[c] = std::fabs(p[c]) - half[c];
            out += std::max(q[c], 0.0) * std::max(q[c], 0.0);
            mx = std::max(mx, q[c]);
          }
          val = std::sqrt(out) + std::min(mx, 0.0);
        } else {
          double f = 0, gg = 0;
          for (int c = 0; c < 3; ++c) {
            const double a2 = double(half[c]) * half[c];
            f += p[c] * p[c] / a2;
            gg += 4.0 * p[c] * p[c] / (a2 * a2);
          }
          val = (f - 1.0) / std::sqrt(gg + 1e-30);
        }
        g.v[i + n * (j + n * k)] = static_cast<float>(val);
      }
  return g;
}

ShapeDesc gridShape(const HostGrid& g, int offset, float boundingRadius) {
  ShapeDesc d{};
  d.type = SHAPE_GRID_SDF;
  d.params = F4{boundingRadius, 0, 0, 0};
  d.shellOffset = 0;
  d.numPoints = 2000;  // a shell size (only its count is read by the refinement)
  d.grid.nx = g.n[0];
  d.grid.ny = g.n[1];
  d.grid.nz = g.n[2];
  d.grid.offset = offset;
  d.grid.origin = peclet::core::Vec3<float>{g.origin[0], g.origin[1], g.origin[2]};
  d.grid.invSpacing =
      peclet::core::Vec3<float>{1.0f / g.spacing[0], 1.0f / g.spacing[1], 1.0f / g.spacing[2]};
  d.grid.extension = peclet::core::geom::GridExtension::kObject;
  return d;
}

KOKKOS_INLINE_FUNCTION F4 tiltY(float deg) {
  const float h = 0.5f * deg * 3.14159265358979f / 180.0f;
  return F4{0.0f, Kokkos::sin(h), 0.0f, Kokkos::cos(h)};
}

// Analytic support point of the ellipsoid (centre `pos`, orientation q) along -z.
F3 supportPoint(F3 pos, F4 q) {
  // M = R diag(a^2) R^T; x_s = pos + M d / sqrt(d^T M d), d = -z.
  const F3 d{0, 0, -1};
  const F3 dl = invRotateVector(q, d);
  const F3 Md{kAxes[0] * kAxes[0] * dl.x, kAxes[1] * kAxes[1] * dl.y, kAxes[2] * kAxes[2] * dl.z};
  const float s = std::sqrt(dot3(dl, Md));
  return add3(pos, rotateVector(q, scale3(Md, 1.0f / s)));
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int fails = 0;
  {
    const HostGrid ell = makeGrid(kAxes, 64, false);
    const HostGrid box = makeGrid(kBox, 64, true);
    std::vector<float> pool(ell.v);
    pool.insert(pool.end(), box.v.begin(), box.v.end());
    Kokkos::View<float*, CpMem> grid("grid", pool.size());
    Kokkos::deep_copy(grid,
                      Kokkos::View<const float*, Kokkos::HostSpace>(pool.data(), pool.size()));
    const ShapeDesc dEll = gridShape(ell, 0, 1.0f);
    const ShapeDesc dBox = gridShape(box, static_cast<int>(ell.v.size()), 0.71f);
    const float hMin = std::min({ell.spacing[0], ell.spacing[1], ell.spacing[2]});
    const float hMax = std::max({ell.spacing[0], ell.spacing[1], ell.spacing[2]});

    // --- 1. ellipsoid vs plane, several tilts and start offsets.
    const F3 pos{0.1f, -0.2f, 1.0f};
    const PlaneP plane{F3{0, 0, 0}, F3{0, 0, 1}};
    const float offs[5][2] = {{0, 0}, {0.03f, 0}, {-0.03f, 0}, {0.02f, 0.02f}, {0, -0.03f}};
    const int nTilt = 9, nOff = 5, nCase = nTilt * nOff;
    Kokkos::View<float* [4], CpMem> out("out", nCase);
    Kokkos::View<F3*, Kokkos::HostSpace> starts("starts", nCase);
    std::vector<F3> support(nCase);
    for (int t = 0; t < nTilt; ++t)
      for (int o = 0; o < nOff; ++o) {
        const F4 q = tiltY(10.0f * t);
        const F3 xs = supportPoint(pos, q);
        support[t * nOff + o] = xs;
        // tangential displacement in the plane, then 1 mm into the body (a sagging shell chord)
        starts(t * nOff + o) = F3{xs.x + offs[o][0], xs.y + offs[o][1], xs.z + 1e-3f};
      }
    auto startsDev = Kokkos::create_mirror_view_and_copy(CpMem(), starts);
    const GridView g = grid;
    Kokkos::parallel_for(
        "test_cpt_ellipsoid", Kokkos::RangePolicy<CpExec>(0, nCase), KOKKOS_LAMBDA(int c) {
          const SdfBody a{pos, tiltY(10.0f * (c / nOff)), 1.0f, dEll};
          ContactTarget b;
          b.kind = ContactTarget::kPlane;
          b.plane = plane;
          const ContactPoint r = refineContactPoint(
              a, b, startsDev(c), ContactPointScales{hMin, 0.01f}, SdfPools{g, g});
          out(c, 0) = r.x.x;
          out(c, 1) = r.x.y;
          out(c, 2) = r.x.z;
          out(c, 3) = static_cast<float>(r.status);
        });
    auto outH = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    float worst = 0.0f;
    for (int c = 0; c < nCase; ++c) {
      const F3 d = sub3(F3{outH(c, 0), outH(c, 1), outH(c, 2)}, support[c]);
      const float e = len3(d);
      const int st = static_cast<int>(outH(c, 3));
      // A zero-offset start is the support point itself: stationary is also correct there.
      const bool okStatus =
          st == kContactPointRefined || (st == kContactPointStationary && c % nOff == 0);
      if (st == kContactPointRefined)
        worst = std::max(worst, e);
      if (!okStatus || (st == kContactPointRefined && !(e <= hMin))) {
        std::printf("FAIL ellipsoid tilt %d deg start %d: status %d, |x - x_s| = %.3e\n",
                    10 * (c / nOff), c % nOff, st, e);
        ++fails;
      }
    }
    std::printf(
        "ellipsoid: max |x_c - x_support| = %.3f mm over %d cases (grid spacing %.1f-%.1f "
        "mm)\n",
        1e3f * worst, nCase, 1e3f * hMin, 1e3f * hMax);

    // --- 2. box face down (exactly, and tilted 0.3 deg): no refined point.
    Kokkos::View<int[2], CpMem> boxStatus("boxStatus");
    Kokkos::parallel_for(
        "test_cpt_box", Kokkos::RangePolicy<CpExec>(0, 2), KOKKOS_LAMBDA(int c) {
          const SdfBody a{F3{0, 0, 1}, tiltY(c == 0 ? 0.0f : 0.3f), 1.0f, dBox};
          ContactTarget b;
          b.kind = ContactTarget::kPlane;
          b.plane = plane;
          const F3 x0{0.1f, 0.05f, 1.0f - kBox[2] + 1e-3f};  // on the bottom face, off centre
          boxStatus(c) =
              refineContactPoint(a, b, x0, ContactPointScales{hMin, 0.01f / 0.71f}, SdfPools{g, g})
                  .status;
        });
    auto bs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boxStatus);
    for (int c = 0; c < 2; ++c) {
      std::printf("box %s: status %d\n", c == 0 ? "face down" : "tilted 0.3 deg", bs(c));
      if (bs(c) == kContactPointRefined) {
        std::printf("FAIL box %d: a non-unique deepest point was refined\n", c);
        ++fails;
      }
    }

    // --- 3. the launcher on one manifold (two active shell points of the 30 deg ellipsoid).
    const F4 q30 = tiltY(30.0f);
    const F3 xs30 = supportPoint(pos, q30);
    const float zPlane30 = xs30.z + 0.015f * std::tan(30.0f * 3.14159265f / 180.0f) + 2e-3f;
    const PlaneP plane30{F3{0, 0, zPlane30}, F3{0, 0, 1}};
    Kokkos::View<ContactC*, Kokkos::HostSpace> ch("ch", 2);
    for (int k = 0; k < 2; ++k) {
      const F3 p{xs30.x + 0.015f, xs30.y + (k == 0 ? 0.02f : -0.02f), xs30.z + 1e-3f};
      ContactC c{};
      c.bodyA = 0;
      c.bodyB = wallContactId(0);
      c.normal = F4{0, 0, 1, 0};
      c.rA = F4{p.x - pos.x, p.y - pos.y, p.z - pos.z, 0};
      c.rB = F4{0, 0, 0, 0};
      c.dist = p.z - zPlane30;  // the plane z = zPlane30 sits 1 mm above both points
      ch(k) = c;
    }
    auto contacts = Kokkos::create_mirror_view_and_copy(CpMem(), ch);
    Kokkos::View<ManifoldC*, CpMem> manifolds("manifolds", 2);
    Kokkos::View<int, CpMem> mCount("mCount");
    Kokkos::View<int*, CpMem> slot("slot", 2);
    const int nm = reduceContactsToManifolds(contacts, 2, manifolds, mCount, slot);
    Kokkos::View<float* [3], CpMem> posV("pos", 1);
    Kokkos::View<float* [4], CpMem> quatV("quat", 1);
    Kokkos::View<float*, CpMem> scaleV("scale", 1);
    Kokkos::View<int*, CpMem> shapeIdV("shapeId", 1);
    Kokkos::View<ShapeDesc*, CpMem> shapesV("shapes", 1);
    Kokkos::View<float* [3], CpMem> shellV("shell", 1);
    Kokkos::View<PlaneP*, CpMem> planesV("planes", 1);
    Kokkos::View<WallSdf*, CpMem> wallsV("walls", 1);
    Kokkos::parallel_for(
        "test_cpt_scene", Kokkos::RangePolicy<CpExec>(0, 1), KOKKOS_LAMBDA(int) {
          posV(0, 0) = pos.x;
          posV(0, 1) = pos.y;
          posV(0, 2) = pos.z;
          quatV(0, 0) = q30.x;
          quatV(0, 1) = q30.y;
          quatV(0, 2) = q30.z;
          quatV(0, 3) = q30.w;
          scaleV(0) = 1.0f;
          shapeIdV(0) = 0;
          shapesV(0) = dEll;
          planesV(0) = plane30;
        });
    Kokkos::View<int[2], CpMem> counts("counts");
    const ContactPointScene scene{.pos = posV,
                                  .quat = quatV,
                                  .shapes = ContactShapes{scaleV, shapeIdV, shapesV, shellV, 1.0f},
                                  .sdfGrid = grid,
                                  .planes = planesV,
                                  .numPlanes = 1,
                                  .walls = wallsV,
                                  .wallGrid = grid};
    Kokkos::View<ManifoldSeed*, CpMem> seeds("seeds", 2);
    refineManifoldContactPoints(ContactSlots{contacts, slot, 2}, manifolds, nm, scene,
                                ContactPointScratch{seeds, counts});
    auto mh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), manifolds);
    auto cnt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
    const ManifoldC m = mh(0);
    const float k = static_cast<float>(m.num_points);
    const F3 rc{m.rA_sum.x / k, m.rA_sum.y / k, m.rA_sum.z / k};
    const F3 xc = add3(pos, rc);
    const float e = len3(sub3(F3{xc.x, xc.y, 0}, F3{xs30.x, xs30.y, 0}));  // tangential error
    const F3 tau = cross3v(rc, F3{0, 0, -1});
    const float tauErr = len3(
        sub3(F3{m.torque_armA_sum.x / k, m.torque_armA_sum.y / k, m.torque_armA_sum.z / k}, tau));
    std::printf(
        "launcher: nm %d, num_points %d, counts (%d refined, %d kept), tangential error "
        "%.3f mm, |tau - r_c x n| %.1e, |N| / k %.6f\n",
        nm, m.num_points, cnt(0), cnt(1), 1e3f * e, tauErr,
        len3(F3{m.normal_sum.x, m.normal_sum.y, m.normal_sum.z}) / k);
    if (nm != 1 || m.num_points != 2 || cnt(0) != 1 || cnt(1) != 0 || !(e <= hMin) ||
        !(tauErr <= 1e-5f) || std::fabs(m.normal_sum.z / k + 1.0f) > 1e-6f) {
      std::printf("FAIL launcher\n");
      ++fails;
    }
  }
  Kokkos::finalize();
  std::printf("%s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
