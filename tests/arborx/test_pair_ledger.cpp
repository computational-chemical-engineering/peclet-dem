// The ledger of stored impulses names every pair once. A pair across a periodic side gives two
// manifolds, (A, image of B) and (B, image of A), and the step solves one of them. When the other
// one wrote the key of the pair too, with impulse 0, the next substep found either of the two rows
// and about half of the loaded pairs across the side started from nothing. So after every substep
// the gather of the next one must find, for each solved pair across a side, the impulses and the
// bank that this substep left; and the unsolved manifold of a pair still gets the persistence flag
// of the solved one (read where they overlap: boundOpenContacts clears the flag of an open pair
// without an impulse, which the unsolved one never has).
#include <algorithm>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <map>
#include <vector>

#include "sim.hpp"

namespace {
using peclet::dem::Simulation;

constexpr int kSide = 5;
constexpr float kPitch = 1.02f;

/// What one substep left for the pairs across a periodic side.
struct Across {
  int pairs = 0;   // by their unsolved manifold
  int loaded = 0;  // solved ones with a normal impulse
  int banked = 0;  // solved ones with a Poisson bank
  int lost = 0;    // solved ones that the next substep would start from something else
  int flags = 0;   // overlapping pairs whose two manifolds differ in the persistence flag
  Across& operator+=(const Across& o) {
    pairs += o.pairs;
    loaded += o.loaded;
    banked += o.banked;
    lost += o.lost;
    flags += o.flags;
    return *this;
  }
};

/// A host copy of the first `n` rows of `view`; of the whole view if it has columns, whose first
/// rows are not contiguous on a GPU.
template <class V>
auto first(const V& view, int n) {
  if constexpr (V::rank() == 1)
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                               Kokkos::subview(view, Kokkos::pair<int, int>(0, n)));
  else
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
}

struct LedgerProbe : Simulation {
  using Simulation::Simulation;

  /// The pairs across a periodic side in the last substep.
  Across across() const {
    using peclet::dem::CpMem;
    const int n = P_.prevPairCount;
    const Kokkos::View<unsigned long long*, CpMem> keys("keys", n);
    const Kokkos::View<float*, CpMem> normal("normal", n), bank("bank", n), peak("peak", n);
    const Kokkos::View<float*, CpMem> load("load", n);
    const Kokkos::View<float* [3], CpMem> tangential("tangential", n);
    peclet::dem::gatherWarmLambda(P_.manifolds, n, P_.realIndices, P_.realIndices,
                                  P_.prevPairLedger(), P_.prevPosImpulse, n,
                                  {keys, normal, tangential, bank, peak}, load);
    const auto manifolds = first(P_.manifolds, n);
    const auto real = first(P_.realIndices, P_.numParticles);
    const auto flag = first(P_.manifoldPersistent, n);
    const auto gap = first(P_.manifoldGap, n);
    const auto lambda = first(P_.lambdaAcc, n), owed = first(P_.restBank, n);
    const auto lambdaT = first(P_.lambdaT, n), startT = first(tangential, n);
    const auto start = first(normal, n), startOwed = first(bank, n);
    Across a;
    std::map<std::pair<int, int>, int> solvedFlag;
    for (int i = 0; i < n; ++i) {
      const peclet::dem::ManifoldC& m = manifolds(i);
      if (m.num_points <= 0 || m.bodyB < 0 || real(m.bodyA) > real(m.bodyB))
        continue;
      if (gap(i) <= 0.0f)
        solvedFlag[{real(m.bodyA), real(m.bodyB)}] = flag(i);
      if (real(m.bodyB) == m.bodyB && real(m.bodyA) == m.bodyA)
        continue;
      a.loaded += lambda(i) != 0.0f;
      a.banked += owed(i) != 0.0f;
      a.lost += start(i) != lambda(i) || startOwed(i) != owed(i) || startT(i, 0) != lambdaT(i, 0) ||
                startT(i, 1) != lambdaT(i, 1) || startT(i, 2) != lambdaT(i, 2);
    }
    for (int i = 0; i < n; ++i) {
      const peclet::dem::ManifoldC& m = manifolds(i);
      if (m.num_points <= 0 || m.bodyB < 0 || real(m.bodyA) <= real(m.bodyB))
        continue;
      ++a.pairs;
      const auto solved = solvedFlag.find({real(m.bodyB), real(m.bodyA)});
      a.flags += gap(i) <= 0.0f && solved != solvedFlag.end() && solved->second != flag(i);
    }
    return a;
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
  Across all;
  int repeated = 0;
  for (int k = 0; k < 300; ++k) {
    s.step();
    all += s.across();
    repeated += s.repeatedKeys();
  }
  const bool bankSeen = all.banked > 0 || s.restitutionModel() != "poisson";
  const bool pass = all.loaded > 0 && bankSeen && repeated == 0 && all.lost == 0 && all.flags == 0;
  std::printf(
      "[pair ledger, %s] %s: %d pairs across a side, %d loaded, %d with a bank; %d keys "
      "twice, %d lose what they had, %d with two flags\n",
      restitution, pass ? "PASS" : "FAIL", all.pairs, all.loaded, all.banked, repeated, all.lost,
      all.flags);
  return pass ? 0 : 1;
}
}  // namespace

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  return run("newton") + run("poisson");
}
