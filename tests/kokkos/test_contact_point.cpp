// The refined impulsive contact point (contact_point.hpp, docs/impulse_contact_point.md gates G8
// and §7 F2). Tolerances on the refined point are hMin / 16 (about 1 mm on the 64^3 ellipsoid grid,
// spacing 16-37 mm): the h-stencil refinement reaches the grid floor of a quadratic, far below it.
//
// 1. An ellipsoid (1, 0.6, 0.45) sampled on a grid SDF, tilted about y by 0..80 deg over a plane:
//    from starts displaced tangentially by up to 30 mm (about a shell spacing) the refined point
//    must lie within hMin / 16 of the analytic support point.
// 2. A box sampled on a grid SDF, face down and tilted by 0.3 deg: the deepest point is not
//    unique, so the refinement must NOT report a refined point.
// 3. The launcher on a two-contact manifold of the tilted ellipsoid against a plane: one-point
//    manifold at the refined point, counters (1 refined, 0 kept).
// 4. The launcher on the grid-SDF ellipsoid against an ANALYTIC sphere body (probe as the pair's
//    first and as its second body): refined point within hMin / 16 of the exact closest point of
//    the ellipsoid surface to the sphere centre; then one solveVelocityColoredGS sweep conserves
//    the pair's linear and angular momentum to round-off and imposes e at the refined point.
// 5. The launcher against a static WALL SDF (a sampled tilted plane): refined point within
//    hMin / 16 of the support point along the wall normal.
// 6. One case per rejection branch, each asserting the status and the counters (0 refined,
//    1 kept): extent (two far-apart patches), depth (a shallower refined point), shift (a start
//    far from the deepest point), flat (the tilted box); the surface test on contactPointStatus.
// 7. The step limit: a grid-SDF sphere and the ellipsoid of case 1 stay refined, within hMin / 16
// of
//    the support point, for every limit from the shipped one to 32 (a converged point is never
//    lost).
// Runs on whatever backend Kokkos was built for.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "contact_point.hpp"
#include "solver_velocity.hpp"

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

// Analytic support point of the ellipsoid (centre `pos`, orientation q) along the world direction
// `dir` (unit): x_s = pos + M d / sqrt(d^T M d), M = R diag(a^2) R^T.
F3 supportAlong(F3 pos, F4 q, F3 dir) {
  const F3 dl = invRotateVector(q, dir);
  const F3 Md{kAxes[0] * kAxes[0] * dl.x, kAxes[1] * kAxes[1] * dl.y, kAxes[2] * kAxes[2] * dl.z};
  const float s = std::sqrt(dot3(dl, Md));
  return add3(pos, rotateVector(q, scale3(Md, 1.0f / s)));
}

// The ellipsoid surface point along the local direction u, and its unit outward normal (local).
F3 ellipsoidPoint(F3 u) {
  const double f = std::sqrt(double(u.x) * u.x / (kAxes[0] * kAxes[0]) +
                             double(u.y) * u.y / (kAxes[1] * kAxes[1]) +
                             double(u.z) * u.z / (kAxes[2] * kAxes[2]));
  return F3{float(u.x / f), float(u.y / f), float(u.z / f)};
}
F3 ellipsoidNormal(F3 x) {
  const F3 g{x.x / (kAxes[0] * kAxes[0]), x.y / (kAxes[1] * kAxes[1]), x.z / (kAxes[2] * kAxes[2])};
  return scale3(g, 1.0f / len3(g));
}

F3 tangential(F3 d, F3 n) {
  return sub3(d, scale3(n, dot3(d, n)));
}

// One rigid body of a launcher scene.
struct TestBody {
  F3 pos;
  F4 q;
  int shape;
};

// Everything a launcher call returns: the reduced (and possibly rewritten) manifolds, the first
// manifold's seed status and the counters.
struct LaunchOut {
  Kokkos::View<ManifoldC*, CpMem> manifolds;
  int nm;
  ManifoldC m0;
  int status0;
  int refined, kept;
};

// Reduce `ch` to manifolds and run refineManifoldContactPoints on the scene (bodies, the shared
// shape table, the body grid pool, planes, walls and the wall grid pool).
LaunchOut launch(const std::vector<ContactC>& ch, const std::vector<TestBody>& bodies,
                 Kokkos::View<ShapeDesc*, CpMem> shapes, GridView grid,
                 const std::vector<PlaneP>& planes, const std::vector<WallSdf>& walls,
                 GridView wallGrid) {
  const int nc = static_cast<int>(ch.size()), nb = static_cast<int>(bodies.size());
  Kokkos::View<ContactC*, Kokkos::HostSpace> chH("ch", nc);
  for (int i = 0; i < nc; ++i)
    chH(i) = ch[i];
  auto contacts = Kokkos::create_mirror_view_and_copy(CpMem(), chH);
  LaunchOut o;
  o.manifolds = Kokkos::View<ManifoldC*, CpMem>("manifolds", nc);
  Kokkos::View<int, CpMem> mCount("mCount");
  Kokkos::View<int*, CpMem> slot("slot", nc);
  o.nm = reduceContactsToManifolds(contacts, nc, o.manifolds, mCount, slot);
  Kokkos::View<float* [3], CpMem> posV("pos", nb);
  Kokkos::View<float* [4], CpMem> quatV("quat", nb);
  Kokkos::View<float*, CpMem> scaleV("scale", nb);
  Kokkos::View<int*, CpMem> shapeIdV("shapeId", nb);
  auto posH = Kokkos::create_mirror_view(posV);
  auto quatH = Kokkos::create_mirror_view(quatV);
  auto scaleH = Kokkos::create_mirror_view(scaleV);
  auto shapeIdH = Kokkos::create_mirror_view(shapeIdV);
  for (int b = 0; b < nb; ++b) {
    posH(b, 0) = bodies[b].pos.x;
    posH(b, 1) = bodies[b].pos.y;
    posH(b, 2) = bodies[b].pos.z;
    quatH(b, 0) = bodies[b].q.x;
    quatH(b, 1) = bodies[b].q.y;
    quatH(b, 2) = bodies[b].q.z;
    quatH(b, 3) = bodies[b].q.w;
    scaleH(b) = 1.0f;
    shapeIdH(b) = bodies[b].shape;
  }
  Kokkos::deep_copy(posV, posH);
  Kokkos::deep_copy(quatV, quatH);
  Kokkos::deep_copy(scaleV, scaleH);
  Kokkos::deep_copy(shapeIdV, shapeIdH);
  Kokkos::View<PlaneP*, Kokkos::HostSpace> plH("planes", std::max<size_t>(1, planes.size()));
  Kokkos::View<WallSdf*, Kokkos::HostSpace> wH("walls", std::max<size_t>(1, walls.size()));
  for (size_t i = 0; i < planes.size(); ++i)
    plH(i) = planes[i];
  for (size_t i = 0; i < walls.size(); ++i)
    wH(i) = walls[i];
  auto planesV = Kokkos::create_mirror_view_and_copy(CpMem(), plH);
  auto wallsV = Kokkos::create_mirror_view_and_copy(CpMem(), wH);
  Kokkos::View<float* [3], CpMem> shellV("shell", 1);
  const ContactPointScene scene{.pos = posV,
                                .quat = quatV,
                                .shapes = ContactShapes{scaleV, shapeIdV, shapes, shellV, 1.0f},
                                .sdfGrid = grid,
                                .planes = planesV,
                                .numPlanes = static_cast<int>(planes.size()),
                                .walls = wallsV,
                                .wallGrid = wallGrid};
  Kokkos::View<ManifoldSeed*, CpMem> seeds("seeds", std::max(1, o.nm));
  Kokkos::View<int[2], CpMem> counts("counts");
  Kokkos::deep_copy(counts, 7);  // the launcher must reset them
  refineManifoldContactPoints(ContactSlots{contacts, slot, nc}, o.manifolds, o.nm, scene,
                              ContactPointScratch{seeds, counts});
  auto mh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o.manifolds);
  auto sh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), seeds);
  auto cnt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), counts);
  o.m0 = mh(0);
  o.status0 = sh(0).status;
  o.refined = cnt(0);
  o.kept = cnt(1);
  return o;
}

// A forward shell contact of probe `ia` (centre posA) at world point p against target `ib` whose
// surface point is p - normal * dist (a body: arm from its centre posB; a wall: world point).
ContactC shellContact(int ia, int ib, F3 posA, F3 posB, F3 p, F3 normal, float dist) {
  ContactC c{};
  c.bodyA = ia;
  c.bodyB = ib;
  c.normal = F4{normal.x, normal.y, normal.z, 0};
  c.rA = F4{p.x - posA.x, p.y - posA.y, p.z - posA.z, 0};
  const F3 rB = sub3(sub3(p, scale3(normal, dist)), posB);
  c.rB = F4{rB.x, rB.y, rB.z, 0};
  c.dist = dist;
  return c;
}

// The world inertia tensor applied to w: R diag(I) R^T w.
F3 inertiaTimes(F4 q, F3 I, F3 w) {
  const F3 wl = invRotateVector(q, w);
  return rotateVector(q, F3{I.x * wl.x, I.y * wl.y, I.z * wl.z});
}

}  // namespace

// Case 7: refine `shape` (semi-axes `ax`, tilted about y) against the plane z = 0 from displaced
// starts, with every step limit from kContactPointSteps to 32. Returns the number of failures.
int checkStepLimits(const char* what, const ShapeDesc& shape, const float* ax, float h,
                    GridView grid) {
  const F3 pos{0.1f, -0.2f, 1.0f};
  const int nTilt = 9, nOff = 4, nLimit = 33 - kContactPointSteps, nStart = nTilt * nOff;
  const float offs[nOff][2] = {{0.03f, 0}, {-0.03f, 0}, {0.02f, 0.02f}, {0.005f, -0.03f}};
  Kokkos::View<F3*, Kokkos::HostSpace> support("support", nStart), starts("starts", nStart);
  for (int c = 0; c < nStart; ++c) {
    const F3 dl = invRotateVector(tiltY(10.0f * (c / nOff)), F3{0, 0, -1});
    const F3 Md{ax[0] * ax[0] * dl.x, ax[1] * ax[1] * dl.y, ax[2] * ax[2] * dl.z};
    const F3 xl = scale3(Md, 1.0f / std::sqrt(dot3(dl, Md)));
    support(c) = add3(pos, rotateVector(tiltY(10.0f * (c / nOff)), xl));
    starts(c) = add3(support(c), F3{offs[c % nOff][0], offs[c % nOff][1], 1e-3f});
  }
  const auto supportDev = Kokkos::create_mirror_view_and_copy(CpMem(), support);
  const auto startsDev = Kokkos::create_mirror_view_and_copy(CpMem(), starts);
  int lost = 0;
  float worst = 0.0f;
  Kokkos::parallel_reduce(
      "test_cpt_step_limit", Kokkos::RangePolicy<CpExec>(0, nStart * nLimit),
      KOKKOS_LAMBDA(int i, int& nLost, float& maxErr) {
        const int c = i % nStart;
        const SdfBody a{pos, tiltY(10.0f * (c / nOff)), 1.0f, shape};
        ContactTarget b;
        b.kind = ContactTarget::kPlane;
        b.plane = PlaneP{F3{0, 0, 0}, F3{0, 0, 1}};
        const ContactPoint r =
            refineContactPoint(a, b, startsDev(c), ContactPointScales{h, 0.01f},
                               SdfPools{grid, grid}, kContactPointSteps + i / nStart);
        if (r.status != kContactPointRefined)
          ++nLost;
        else
          maxErr = Kokkos::fmax(maxErr, len3(sub3(r.x, supportDev(c))));
      },
      lost, Kokkos::Max<float>(worst));
  std::printf("step limits %d..32, %s: %d of %d points lost, max error %.3f mm\n",
              kContactPointSteps, what, lost, nStart * nLimit, 1e3f * worst);
  if (lost == 0 && worst <= h / 16.0f)
    return 0;
  std::printf("FAIL step limits, %s\n", what);
  return 1;
}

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
    const float tolPoint = hMin / 16.0f;  // refined-point tolerance (header comment)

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
      if (!okStatus || (st == kContactPointRefined && !(e <= tolPoint))) {
        std::printf("FAIL ellipsoid tilt %d deg start %d: status %d, |x - x_s| = %.3e\n",
                    10 * (c / nOff), c % nOff, st, e);
        ++fails;
      }
    }
    std::printf(
        "ellipsoid: max |x_c - x_support| = %.3f mm over %d cases (grid spacing %.1f-%.1f "
        "mm)\n",
        1e3f * worst, nCase, 1e3f * hMin, 1e3f * hMax);

    // --- 7. larger step limits, on the ellipsoid and on a sphere sampled on a grid SDF.
    fails += checkStepLimits("ellipsoid", dEll, kAxes, hMin, g);
    {
      const float r3[3] = {0.5f, 0.5f, 0.5f};
      const HostGrid sph = makeGrid(r3, 64, false);
      Kokkos::View<float*, CpMem> sphGrid("sphGrid", sph.v.size());
      Kokkos::deep_copy(sphGrid,
                        Kokkos::View<const float*, Kokkos::HostSpace>(sph.v.data(), sph.v.size()));
      fails += checkStepLimits("sphere", gridShape(sph, 0, 0.5f), r3, sph.spacing[0], sphGrid);
    }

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

    // --- the launcher scenes share one shape table: 0 ellipsoid, 1 box (grid SDFs), 2 sphere.
    constexpr float kSphereR = 0.5f;
    Kokkos::View<ShapeDesc*, CpMem> shapesV("shapes", 3);
    {
      auto sh = Kokkos::create_mirror_view(shapesV);
      sh(0) = dEll;
      sh(1) = dBox;
      ShapeDesc ds{};
      ds.type = SPHERE;
      ds.params = F4{kSphereR, 0, 0, 0};
      sh(2) = ds;
      Kokkos::deep_copy(shapesV, sh);
    }
    const auto expect = [&](const char* what, const LaunchOut& o, int status, int refined,
                            int kept) {
      std::printf("%s: nm %d, status %d, counts (%d refined, %d kept)\n", what, o.nm, o.status0,
                  o.refined, o.kept);
      if (o.nm != 1 || o.status0 != status || o.refined != refined || o.kept != kept) {
        std::printf("FAIL %s: expected status %d, counts (%d, %d)\n", what, status, refined, kept);
        ++fails;
      }
    };

    // --- 3. the launcher on one manifold (two active shell points of the 30 deg ellipsoid).
    const F4 q30 = tiltY(30.0f);
    const F3 xs30 = supportPoint(pos, q30);
    const float zPlane30 = xs30.z + 0.015f * std::tan(30.0f * 3.14159265f / 180.0f) + 2e-3f;
    const std::vector<PlaneP> plane30{PlaneP{F3{0, 0, zPlane30}, F3{0, 0, 1}}};
    const auto planeContacts = [&](F3 c0, float dy, float dist) {
      std::vector<ContactC> ch;
      for (int k = 0; k < 2; ++k) {
        const F3 p{c0.x, c0.y + (k == 0 ? dy : -dy), c0.z};
        ch.push_back(shellContact(0, wallContactId(0), pos, F3{0, 0, 0}, p, F3{0, 0, 1},
                                  dist < 0.0f ? dist : p.z - zPlane30));
      }
      return ch;
    };
    {
      const F3 c0{xs30.x + 0.015f, xs30.y, xs30.z + 1e-3f};
      const LaunchOut o = launch(planeContacts(c0, 0.02f, 1.0f), {TestBody{pos, q30, 0}}, shapesV,
                                 grid, plane30, {}, grid);
      const ManifoldC m = o.m0;
      const float k = static_cast<float>(m.num_points);
      const F3 rc{m.rA_sum.x / k, m.rA_sum.y / k, m.rA_sum.z / k};
      const F3 xc = add3(pos, rc);
      const float e = len3(sub3(F3{xc.x, xc.y, 0}, F3{xs30.x, xs30.y, 0}));  // tangential error
      const F3 tau = cross3v(rc, F3{0, 0, -1});
      const float tauErr = len3(
          sub3(F3{m.torque_armA_sum.x / k, m.torque_armA_sum.y / k, m.torque_armA_sum.z / k}, tau));
      std::printf("launcher plane: tangential error %.3f mm, |tau - r_c x n| %.1e, |N| / k %.6f\n",
                  1e3f * e, tauErr, len3(F3{m.normal_sum.x, m.normal_sum.y, m.normal_sum.z}) / k);
      expect("launcher plane", o, kContactPointRefined, 1, 0);
      if (m.num_points != 2 || !(e <= tolPoint) || !(tauErr <= 1e-5f) ||
          std::fabs(m.normal_sum.z / k + 1.0f) > 1e-6f) {
        std::printf("FAIL launcher plane\n");
        ++fails;
      }
    }

    // --- 4. ellipsoid (grid SDF) against an analytic sphere body; one GS sweep at the point.
    // A surface point s0 of the 30 deg ellipsoid near its lower pole; the sphere's centre on the
    // outward normal there, 2 mm closer than its radius: s0 is the exact closest point of the
    // ellipsoid surface to the centre (the normal radii of curvature there, >= 0.8, exceed the
    // distance 0.498), i.e. the deepest point of A's surface in the sphere.
    {
      const F3 s0l = ellipsoidPoint(F3{0.25f, -0.2f, -1.0f});
      const F3 s0 = add3(pos, rotateVector(q30, s0l));
      const F3 n0 = rotateVector(q30, ellipsoidNormal(s0l));
      const F3 cS = add3(s0, scale3(n0, kSphereR - 2e-3f));
      // three shell points of A around s0 (radially projected onto the analytic surface)
      std::vector<F3> shellPts;
      const float offs3[3][2] = {{0.015f, 0.01f}, {-0.012f, 0.012f}, {0.0f, -0.015f}};
      for (const auto& d : offs3)
        shellPts.push_back(
            add3(pos, rotateVector(q30, ellipsoidPoint(F3{s0l.x + d[0], s0l.y + d[1], s0l.z}))));
      for (int order = 0; order < 2; ++order) {  // probe = body 0, then probe = body 1
        const int ia = order == 0 ? 0 : 1, ib = 1 - ia;
        std::vector<TestBody> bodies(2);
        bodies[ia] = TestBody{pos, q30, 0};
        bodies[ib] = TestBody{cS, F4{0, 0, 0, 1}, 2};
        std::vector<ContactC> ch;
        for (const F3& p : shellPts) {
          const F3 d = sub3(p, cS);
          const float l = len3(d);
          ch.push_back(shellContact(ia, ib, pos, cS, p, scale3(d, 1.0f / l), l - kSphereR));
        }
        const LaunchOut o = launch(ch, bodies, shapesV, grid, {}, {}, grid);
        const ManifoldC m = o.m0;
        const float k = static_cast<float>(m.num_points);
        const F4 armP = ia == m.bodyA ? m.rA_sum : m.rB_sum;
        const F3 xc = add3(pos, F3{armP.x / k, armP.y / k, armP.z / k});
        const float e = len3(tangential(sub3(xc, s0), n0));
        std::printf("sphere target (probe body %d): %d active, tangential error %.3f mm\n", ia,
                    m.num_points, 1e3f * e);
        expect("sphere target", o, kContactPointRefined, 1, 0);
        if (!(e <= tolPoint)) {
          std::printf("FAIL sphere target: refined point off the closest point\n");
          ++fails;
        }
        // one GS sweep: masses, local inertias (uniform ellipsoid / sphere), pre-solve velocities
        const float mass[2] = {ia == 0 ? 2.0f : 1.5f, ia == 0 ? 1.5f : 2.0f};
        const F3 Iell{0.4f * 2.0f * (0.36f + 0.2025f), 0.4f * 2.0f * (1.0f + 0.2025f),
                      0.4f * 2.0f * (1.0f + 0.36f)};
        const float Isph = 0.4f * 1.5f * kSphereR * kSphereR;
        const F3 inertia[2] = {ia == 0 ? Iell : F3{Isph, Isph, Isph},
                               ia == 0 ? F3{Isph, Isph, Isph} : Iell};
        const F3 v0[2] = {
            ia == 0 ? add3(scale3(n0, 1.2f), F3{0.1f, 0.2f, 0}) : F3{-0.2f, 0.1f, 0.3f},
            ia == 0 ? F3{-0.2f, 0.1f, 0.3f} : add3(scale3(n0, 1.2f), F3{0.1f, 0.2f, 0})};
        const F3 w0[2] = {ia == 0 ? F3{0.5f, -0.3f, 0.8f} : F3{0.1f, 0.2f, -0.4f},
                          ia == 0 ? F3{0.1f, 0.2f, -0.4f} : F3{0.5f, -0.3f, 0.8f}};
        Kokkos::View<float*, CpMem> invMassV("invMass", 2);
        Kokkos::View<float* [3], CpMem> invIV("invI", 2), velV("vel", 2), angV("ang", 2);
        Kokkos::View<float* [4], CpMem> quatV("quat", 2);
        Kokkos::View<int*, CpMem> realV("real", 2), colorV("color", 1);
        Kokkos::View<float, CpMem> maxApproach("maxApproach");
        auto imH = Kokkos::create_mirror_view(invMassV);
        auto iiH = Kokkos::create_mirror_view(invIV);
        auto vH = Kokkos::create_mirror_view(velV);
        auto wH = Kokkos::create_mirror_view(angV);
        auto qH = Kokkos::create_mirror_view(quatV);
        auto rH = Kokkos::create_mirror_view(realV);
        for (int b = 0; b < 2; ++b) {
          imH(b) = 1.0f / mass[b];
          iiH(b, 0) = 1.0f / inertia[b].x;
          iiH(b, 1) = 1.0f / inertia[b].y;
          iiH(b, 2) = 1.0f / inertia[b].z;
          vH(b, 0) = v0[b].x;
          vH(b, 1) = v0[b].y;
          vH(b, 2) = v0[b].z;
          wH(b, 0) = w0[b].x;
          wH(b, 1) = w0[b].y;
          wH(b, 2) = w0[b].z;
          const F4 qb = bodies[b].q;
          qH(b, 0) = qb.x;
          qH(b, 1) = qb.y;
          qH(b, 2) = qb.z;
          qH(b, 3) = qb.w;
          rH(b) = b;
        }
        Kokkos::deep_copy(invMassV, imH);
        Kokkos::deep_copy(invIV, iiH);
        Kokkos::deep_copy(velV, vH);
        Kokkos::deep_copy(angV, wH);
        Kokkos::deep_copy(quatV, qH);
        Kokkos::deep_copy(realV, rH);
        constexpr float kE = 0.5f;
        solveVelocityColoredGS(
            ColoredManifolds{
                .manifolds = o.manifolds, .numManifolds = 1, .mColor = colorV, .numColors = 1},
            VelocitySweepBodies{.invMass = invMassV,
                                .invInertia = invIV,
                                .quat = quatV,
                                .velPred = velV,
                                .angVelPred = angV,
                                .realIdx = realV},
            /*growthRate=*/0.0f, kE, /*restVelThreshold=*/0.0f, maxApproach);
        Kokkos::deep_copy(vH, velV);
        Kokkos::deep_copy(wH, angV);
        F3 dP{0, 0, 0}, dL{0, 0, 0}, v1[2], w1[2];
        float jScale = 0.0f;
        for (int b = 0; b < 2; ++b) {
          v1[b] = F3{vH(b, 0), vH(b, 1), vH(b, 2)};
          w1[b] = F3{wH(b, 0), wH(b, 1), wH(b, 2)};
          const F3 dv = scale3(sub3(v1[b], v0[b]), mass[b]);
          dP = add3(dP, dv);
          dL = add3(dL, add3(cross3v(bodies[b].pos, dv),
                             inertiaTimes(bodies[b].q, inertia[b], sub3(w1[b], w0[b]))));
          jScale = std::max(jScale, len3(dv));
        }
        // e at the refined point: relative normal velocity of the two arms, before and after
        const F3 nC = scale3(F3{m.normal_sum.x, m.normal_sum.y, m.normal_sum.z}, 1.0f / k);
        const F3 rA{m.rA_sum.x / k, m.rA_sum.y / k, m.rA_sum.z / k};
        const F3 rB{m.rB_sum.x / k, m.rB_sum.y / k, m.rB_sum.z / k};
        const int a0 = m.bodyA, b0 = m.bodyB;
        const auto vn = [&](const F3* v, const F3* w) {
          return dot3(sub3(add3(v[a0], cross3v(w[a0], rA)), add3(v[b0], cross3v(w[b0], rB))), nC);
        };
        const float vnPre = vn(v0, w0), vnPost = vn(v1, w1);
        const float lScale = jScale * (1.0f + len3(pos) + len3(cS));
        std::printf("  GS sweep: impulse %.4f, |dP| %.1e, |dL| %.1e, vn %.5f -> %.5f (e %.6f)\n",
                    jScale, len3(dP), len3(dL), vnPre, vnPost, -vnPost / vnPre);
        if (!(jScale > 0.1f) || !(len3(dP) <= 2e-6f * jScale) || !(len3(dL) <= 2e-6f * lScale) ||
            !(std::fabs(vnPost + kE * vnPre) <= 1e-5f * std::fabs(vnPre))) {
          std::printf("FAIL sphere target GS sweep\n");
          ++fails;
        }
      }
    }

    // --- 5. ellipsoid against a static wall SDF: a plane tilted 10 deg about y, sampled on a
    // 13^3 container grid (trilinear interpolation of a linear field is exact).
    {
      const float t = 10.0f * 3.14159265f / 180.0f;
      const F3 nw{std::sin(t), 0.0f, std::cos(t)};
      const F3 xs = supportAlong(pos, q30, scale3(nw, -1.0f));
      const F3 p0 = add3(xs, scale3(nw, 2e-3f));  // the wall 2 mm above the support point
      constexpr int nW = 13;
      const float hW = 0.25f;
      const F3 oW{-1.4f, -1.7f, -0.5f};
      std::vector<float> wv(nW * nW * nW);
      for (int kz = 0; kz < nW; ++kz)
        for (int jy = 0; jy < nW; ++jy)
          for (int ix = 0; ix < nW; ++ix)
            wv[ix + nW * (jy + nW * kz)] =
                dot3(sub3(F3{oW.x + ix * hW, oW.y + jy * hW, oW.z + kz * hW}, p0), nw);
      Kokkos::View<float*, CpMem> wallGrid("wallGrid", wv.size());
      Kokkos::deep_copy(wallGrid,
                        Kokkos::View<const float*, Kokkos::HostSpace>(wv.data(), wv.size()));
      WallSdf w{};
      w.grid.nx = w.grid.ny = w.grid.nz = nW;
      w.grid.offset = 0;
      w.grid.origin = peclet::core::Vec3<float>{oW.x, oW.y, oW.z};
      w.grid.invSpacing = peclet::core::Vec3<float>{1.0f / hW, 1.0f / hW, 1.0f / hW};
      w.grid.extension = peclet::core::geom::GridExtension::kContainer;
      // two shell points 15 mm off the support point, 1 mm below the wall
      const F3 t1 = cross3v(nw, F3{0, 1, 0}), t2{0, 1, 0};
      std::vector<ContactC> ch;
      for (int k = 0; k < 2; ++k) {
        const F3 p = add3(add3(xs, scale3(t1, 0.015f)),
                          add3(scale3(t2, k == 0 ? 0.02f : -0.02f), scale3(nw, 1e-3f)));
        ch.push_back(
            shellContact(0, wallContactId(0), pos, F3{0, 0, 0}, p, nw, dot3(sub3(p, p0), nw)));
      }
      const LaunchOut o = launch(ch, {TestBody{pos, q30, 0}}, shapesV, grid, {}, {w}, wallGrid);
      const float k = static_cast<float>(o.m0.num_points);
      const F3 xc = add3(pos, F3{o.m0.rA_sum.x / k, o.m0.rA_sum.y / k, o.m0.rA_sum.z / k});
      const float e = len3(tangential(sub3(xc, xs), nw));
      const F3 nC = scale3(F3{o.m0.normal_sum.x, o.m0.normal_sum.y, o.m0.normal_sum.z}, 1.0f / k);
      std::printf("wall SDF target: tangential error %.3f mm, |n + n_wall| %.1e\n", 1e3f * e,
                  len3(add3(nC, nw)));
      expect("wall SDF target", o, kContactPointRefined, 1, 0);
      if (!(e <= tolPoint) || !(len3(add3(nC, nw)) <= 1e-5f)) {
        std::printf("FAIL wall SDF target\n");
        ++fails;
      }
    }

    // --- 6. the rejection branches (each kept at the centroid: counts (0, 1), manifold as
    // reduced).
    {
      const TestBody ell30{pos, q30, 0};
      // extent: two patches 1.2 apart, 0.6 from the centroid each (the bound is
      // 3 h_shell + 2 sqrt(2 R_b |d|) = 0.24 + 0.28 = 0.52 here, d = -9.7 mm)
      const LaunchOut spread =
          launch(planeContacts(F3{xs30.x + 0.015f, xs30.y, xs30.z + 1e-3f}, 0.6f, 1.0f), {ell30},
                 shapesV, grid, plane30, {}, grid);
      expect("reject extent", spread, kContactPointSpread, 0, 1);
      // depth: the shell claims 50 mm of penetration, the surface reaches only 2 mm
      const LaunchOut shallow =
          launch(planeContacts(F3{xs30.x + 0.015f, xs30.y, xs30.z + 1e-3f}, 0.02f, -0.05f), {ell30},
                 shapesV, grid, plane30, {}, grid);
      expect("reject depth", shallow, kContactPointShallow, 0, 1);
      // shift: a compact active set 0.25 from the deepest point (the bound is 2 (0.02 + 0.08))
      const LaunchOut far = launch(planeContacts(F3{xs30.x + 0.25f, xs30.y, xs30.z}, 0.01f, -1e-3f),
                                   {ell30}, shapesV, grid, plane30, {}, grid);
      expect("reject shift", far, kContactPointFar, 0, 1);
      // flat: the box tilted 0.3 deg, two points of its bottom face
      const float zBox = 1.0f - kBox[2];
      const std::vector<PlaneP> planeBox{PlaneP{F3{0, 0, zBox + 1e-3f}, F3{0, 0, 1}}};
      std::vector<ContactC> chBox;
      for (int k = 0; k < 2; ++k)
        chBox.push_back(shellContact(0, wallContactId(0), F3{0, 0, 1}, F3{0, 0, 0},
                                     F3{0.1f, k == 0 ? 0.05f : -0.05f, zBox}, F3{0, 0, 1}, -1e-3f));
      const LaunchOut flat =
          launch(chBox, {TestBody{F3{0, 0, 1}, tiltY(0.3f), 1}}, shapesV, grid, planeBox, {}, grid);
      expect("reject flat", flat, kContactPointFlat, 0, 1);
      for (const LaunchOut* o : {&spread, &shallow, &far, &flat}) {
        if (o->m0.num_points != 2 || o->m0.normal_sum.z != -2.0f) {
          std::printf("FAIL a rejected manifold was rewritten\n");
          ++fails;
        }
      }
      // surface: a refined point h / 2 off A's surface (the tolerance is h / 4)
      Kokkos::View<int[1], CpMem> st("st");
      const F3 xsOff = add3(xs30, F3{0, 0, -0.5f * hMin});
      Kokkos::parallel_for(
          "test_cpt_surface", Kokkos::RangePolicy<CpExec>(0, 1), KOKKOS_LAMBDA(int) {
            const SdfBody a{pos, tiltY(30.0f), 1.0f, dEll};
            ContactPoint cp;
            cp.x = xsOff;
            cp.normal = F3{0, 0, 1};
            cp.depth = -2e-3f;
            cp.status = kContactPointRefined;
            st(0) =
                contactPointStatus(cp, a, ContactPointLimits{xsOff, 1.0f, -1e-3f, 0.25f * hMin}, g);
          });
      auto stH = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), st);
      std::printf("reject surface: status %d\n", stH(0));
      if (stH(0) != kContactPointOffSurface) {
        std::printf("FAIL reject surface\n");
        ++fails;
      }
    }
  }
  Kokkos::finalize();
  std::printf("%s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
