// The ledger of stored impulses names every pair once. A pair across a periodic side gives two
// manifolds, (A, image of B) and (B, image of A), and the step solves one of them. When the other
// one wrote the key of the pair too, with impulse 0, the next substep found either of the two rows
// and about half of the loaded pairs across the side started from nothing.
#include <algorithm>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <vector>

#include "sim.hpp"

namespace {
using peclet::dem::Simulation;

constexpr int kSide = 5;
constexpr float kPitch = 1.02f;

struct LedgerProbe : Simulation {
  using Simulation::Simulation;

  /// Pairs across a periodic side (by their unsolved manifold) in the last substep.
  int pairsAcross() const {
    const auto manifolds = P_.manifolds;
    const auto real = P_.realIndices;
    int count = 0;
    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<peclet::dem::CpExec>(0, P_.prevPairCount),
        KOKKOS_LAMBDA(int i, int& c) {
          const peclet::dem::ManifoldC m = manifolds(i);
          c += m.num_points > 0 && m.bodyB >= 0 && real(m.bodyA) > real(m.bodyB);
        },
        count);
    return count;
  }

  /// Keys that the ledger of the last substep holds more than once (~0 means "no pair").
  int repeatedKeys() const {
    const auto keys = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), P_.prevPairKeys);
    std::vector<unsigned long long> k(keys.data(), keys.data() + P_.prevPairCount);
    k.erase(std::remove(k.begin(), k.end(), ~0ull), k.end());
    std::sort(k.begin(), k.end());
    return static_cast<int>(k.end() - std::unique(k.begin(), k.end()));
  }
};

/// kSide x kSide columns of three spheres on a floor, periodic in x and y, at rest after 300 steps.
int run(const char* restitution) {
  std::vector<float> pos;
  for (int i = 0; i < 3 * kSide * kSide; ++i) {
    pos.push_back(kPitch * (0.5f + i % kSide) + 0.01f * static_cast<float>(i % 3));
    pos.push_back(kPitch * (0.5f + i / kSide % kSide) + 0.01f * static_cast<float>(i % 7));
    pos.push_back(0.55f + 1.05f * static_cast<float>(i / (kSide * kSide)));
  }
  const int n = static_cast<int>(pos.size() / 3);
  LedgerProbe s(n);
  s.setSphereShape(0.5f);
  s.setDomainMinMax(peclet::dem::F3{0, 0, -1}, peclet::dem::F3{kSide * kPitch, kSide * kPitch, 6});
  s.enablePeriodicity(true, true, false);
  s.setGravity(0.0f, 0.0f, -10.0f);
  s.setMaterialParams(0.5f, 0.0f, 0.5f);
  s.setRestitutionModel(restitution);
  s.setSolverIterations(12, 8);
  s.setSleeping(false);
  s.addPlane(0, 0, 0, 0, 0, 1);
  s.setDt(0.01f);
  s.setPositions(pos);
  int across = 0, repeated = 0;
  for (int k = 0; k < 300; ++k) {
    s.step();
    across += s.pairsAcross();
    repeated += s.repeatedKeys();
  }
  if (across == 0 || repeated != 0) {
    std::fprintf(stderr, "FAIL (%s): %d pairs across a side, %d keys twice in the ledger\n",
                 restitution, across, repeated);
    return 1;
  }
  std::printf("[pair ledger, %s] PASS: %d pairs across a side, no key twice\n", restitution,
              across);
  return 0;
}
}  // namespace

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  return run("newton") + run("poisson");
}
