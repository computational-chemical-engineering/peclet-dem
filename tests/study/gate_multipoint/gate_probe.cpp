// Study instrument (host backends only): reads the manifolds and the impulse ledger of the last
// substep of a peclet.dem Simulation, which the Python surface does not hand out. No kernel is
// launched and nothing is written: the module only dereferences host pointers.
#include <nanobind/nanobind.h>

#include <cmath>
#include <Kokkos_Core.hpp>

#include "sim.hpp"

namespace nb = nanobind;
using namespace peclet::dem;

namespace {

// Legal access to the protected member ShapeRegistry::P_ (explicit instantiation ignores access).
struct ParticlesTag {
  using type = Particles ShapeRegistry::*;
  friend type get(ParticlesTag);
};
template <class Tag, typename Tag::type M>
struct Expose {
  friend typename Tag::type get(Tag) { return M; }
};
template struct Expose<ParticlesTag, &ShapeRegistry::P_>;

/// thr: the ballistic threshold speed 8 g dt of the last substep.
nb::dict probe(Simulation& s, float thr) {
  static_assert(Kokkos::SpaceAccessibility<Kokkos::HostSpace, CpMem>::accessible,
                "gate_probe reads the step state from the host");
  const Particles& P = s.*get(ParticlesTag{});
  const int nm = *P.manifoldCount.data();
  double jw[3] = {0, 0, 0};
  long nBody = 0, nWall = 0, points = 0, onePoint = 0, onePointInexact = 0, close = 0;
  long slow = 0, slowLost = 0, flagged = 0, persistentPairs = 0, wallMulti = 0, wallMultiLost = 0;
  for (int i = 0; i < nm; ++i) {
    const ManifoldC& m = P.manifolds.data()[i];
    if (m.num_points <= 0)
      continue;
    const F3 N{m.normal_sum.x, m.normal_sum.y, m.normal_sum.z};
    const float lenN = std::sqrt(dot3(N, N));
    const float vn0 = std::fabs(P.vn0.data()[i]);
    if (m.num_points == 1) {
      ++onePoint;
      if (lenN != 1.0f) {
        ++onePointInexact;
        if ((vn0 > thr) != (vn0 > thr * lenN))
          ++close;  // a decision that differs between the two forms of the gate
      }
    }
    if (m.bodyB < 0) {
      ++nWall;
      if (m.num_points > 1) {  // all walls of a body share one manifold: also a sphere in a corner
        ++wallMulti;
        if ((vn0 > thr) != (vn0 > thr * lenN))
          ++wallMultiLost;
      }
      const float sgn = dot3(N, F3{m.rA_sum.x, m.rA_sum.y, m.rA_sum.z}) > 0.0f ? 1.0f : -1.0f;
      const double p = -sgn * P.lambdaAcc.data()[i];
      jw[0] += p * N.x + P.lambdaT(i, 0);
      jw[1] += p * N.y + P.lambdaT(i, 1);
      jw[2] += p * N.z + P.lambdaT(i, 2);
      continue;
    }
    ++nBody;
    points += m.num_points;
    if (P.sideFlags.data()[i])
      ++flagged;
    if (P.manifoldPersistent.data()[i])
      ++persistentPairs;
    if (vn0 <= thr * lenN) {
      ++slow;
      if (vn0 > thr)
        ++slowLost;  // slow contact that the unscaled comparison calls ballistic
    }
  }
  nb::dict r;
  r["wall_impulse"] = nb::make_tuple(jw[0], jw[1], jw[2]);
  r["body_manifolds"] = nBody;
  r["wall_manifolds"] = nWall;
  r["body_points"] = points;
  r["persistent_pairs"] = persistentPairs;
  r["flagged"] = flagged;
  r["slow"] = slow;
  r["slow_lost"] = slowLost;
  r["one_point"] = onePoint;
  r["one_point_inexact"] = onePointInexact;
  r["one_point_flips"] = close;
  r["wall_multi"] = wallMulti;
  r["wall_multi_flips"] = wallMultiLost;
  return r;
}

}  // namespace

NB_MODULE(gate_probe, m) {
  nb::module_::import_("peclet.dem");  // registers Simulation
  m.def("probe", &probe, nb::arg("sim"), nb::arg("thr"));
}
