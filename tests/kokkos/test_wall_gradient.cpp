// The normal of a grid wall in `step` (wallGridGradient) is the slope of the interpolated samples.
// Reference: the central difference of the same field with a step of 1e-4, the rule of dem 1.1 and
// before, here in double precision, so without its round-off. Inside a cell, on node planes, edges
// and nodes, on the faces of the stored box and outside it. Then the same wall 1000 and 10 000
// units away from the origin.
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <random>
#include <vector>

#include "../../src/narrowphase.hpp"

using namespace peclet::dem;
namespace geom = peclet::core::geom;

namespace {

constexpr int kNx = 7, kNy = 6, kNz = 9;
constexpr double kSpacing[3] = {0.5, 0.25, 1.0}, kOrigin[3] = {-1.5, 0.5, -4.0};
constexpr double kStep = 1e-4;

struct Point {
  double x[3];
};

/// Points in cells, with 0 to 3 coordinates on a node plane (faces included) and 0 to 3 outside the
/// box.
std::vector<Point> points() {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> in(0.05, 0.95), away(0.2, 1.5);
  const int n[3] = {kNx, kNy, kNz};
  std::vector<Point> p;
  for (int i = 0; i < 6400; ++i) {
    Point q{};
    for (int a = 0; a < 3; ++a) {
      const int kind = (i >> (2 * a)) & 3;  // 0, 1: in a cell, 2: on a node, 3: outside
      double f = static_cast<int>(rng() % (n[a] - 1)) + in(rng);
      if (kind == 2)
        f = static_cast<double>(rng() % n[a]);
      if (kind == 3 && i % 2)
        f = (rng() % 2) ? -away(rng) : n[a] - 1 + away(rng);
      q.x[a] = kOrigin[a] + f * kSpacing[a];
    }
    p.push_back(q);
  }
  return p;
}

/// Largest component of the difference between wallGridGradient and the reference, the wall moved
/// by `far`.
double worstError(const std::vector<float>& samples, const std::vector<Point>& pts, double far) {
  geom::GridDesc<double> ref;
  ref.nx = kNx, ref.ny = kNy, ref.nz = kNz;
  ref.origin = {kOrigin[0], kOrigin[1], kOrigin[2]};
  ref.invSpacing = {1 / kSpacing[0], 1 / kSpacing[1], 1 / kSpacing[2]};
  ref.extension = geom::GridExtension::kContainer;
  WallSdf w{};
  w.grid.nx = kNx, w.grid.ny = kNy, w.grid.nz = kNz;
  w.grid.origin = {float(kOrigin[0] + far), float(kOrigin[1] + far), float(kOrigin[2] + far)};
  w.grid.invSpacing = {float(1 / kSpacing[0]), float(1 / kSpacing[1]), float(1 / kSpacing[2])};
  w.grid.extension = geom::GridExtension::kContainer;

  const int m = static_cast<int>(pts.size());
  Kokkos::View<float*, CpMem> grid("grid", samples.size());
  Kokkos::View<F3*, CpMem> at("at", m), got("got", m);
  auto hGrid = Kokkos::create_mirror_view(grid);
  auto hAt = Kokkos::create_mirror_view(at);
  for (std::size_t i = 0; i < samples.size(); ++i)
    hGrid(i) = samples[i];
  for (int i = 0; i < m; ++i)
    hAt(i) = F3{float(pts[i].x[0] + far), float(pts[i].x[1] + far), float(pts[i].x[2] + far)};
  Kokkos::deep_copy(grid, hGrid);
  Kokkos::deep_copy(at, hAt);
  const GridView pool = grid;
  Kokkos::parallel_for(
      "wall_gradient", Kokkos::RangePolicy<CpExec>(0, m),
      KOKKOS_LAMBDA(int i) { got(i) = wallGridGradient(at(i), w, pool); });
  auto hGot = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), got);

  double worst = 0.0;
  for (int i = 0; i < m; ++i)
    for (int a = 0; a < 3; ++a) {
      double side[2];
      for (int k = 0; k < 2; ++k) {
        double x[3] = {double(hAt(i).x) - far, double(hAt(i).y) - far, double(hAt(i).z) - far};
        x[a] += k ? kStep : -kStep;
        side[k] = geom::sampleGrid(peclet::core::Vec3<double>{x[0], x[1], x[2]}, ref,
                                   geom::PoolPtr<float>{samples.data()});
      }
      worst = std::fmax(worst, std::fabs((&hGot(i).x)[a] - (side[1] - side[0]) / (2.0 * kStep)));
    }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int status = 0;
  {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float> samples(kNx * kNy * kNz);
    for (float& v : samples)
      v = value(rng);
    const std::vector<Point> pts = points();
    // Far away only the points in the cells and outside: a rounded coordinate may leave a node
    // plane.
    std::vector<Point> open;
    for (const Point& p : pts) {
      bool onNode = false;
      for (int a = 0; a < 3; ++a) {
        const double f = (p.x[a] - kOrigin[a]) / kSpacing[a];
        onNode = onNode || std::fabs(f - std::round(f)) < 0.02;
      }
      if (!onNode)
        open.push_back(p);
    }
    const double near = worstError(samples, pts, 0.0);
    const double far = worstError(samples, open, 1024.0),
                 farther = worstError(samples, open, 8192.0);
    std::printf(
        "[wall_gradient] largest difference of a component: %.1e (%zu points), at 1024 %.1e, "
        "at 8192 %.1e\n",
        near, pts.size(), far, farther);
    if (!(near < 1e-3 && far < 1e-3 && farther < 1e-3)) {
      std::fprintf(stderr, "FAIL: limit 1e-3 (slopes up to 8)\n");
      status = 1;
    }
  }
  Kokkos::finalize();
  return status;
}
