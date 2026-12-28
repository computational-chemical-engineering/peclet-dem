// An exception inside the contact solve of a step with sleeping: the solve runs on the sleepers'
// effective inverse masses (sleepImmovableFrac x their own), and the real ones must be back when
// the exception reaches the caller. The exception comes from a Kokkos Tools callback at the start
// of the solve, where a failed allocation or an uncolourable contact graph would throw.
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <vector>

#include "sim.hpp"

namespace {
void throwInSolve(const char* region) {
  if (std::strcmp(region, "dem::solve::prep") == 0)
    throw std::runtime_error("test");
}

int run() {
  peclet::dem::Simulation s(4);
  s.setSphereShape(0.5f);
  s.setDomainMinMax(peclet::dem::F3{-5, -5, -1}, peclet::dem::F3{5, 5, 9});
  s.setGravity(0.0f, 0.0f, -9.81f);
  s.setSolverIterations(8, 8);
  s.addPlane(0, 0, 0, 0, 0, 1);
  s.setDt(1.0e-3f);
  s.setPositions({0.0f, 0.0f, 0.5f, 2.0f, 0.0f, 0.5f});
  s.setInvMass({1.0f, 0.5f});
  s.step(300);
  if (s.numAsleep() != 2) {
    std::fprintf(stderr, "FAIL: %d of 2 grains asleep\n", s.numAsleep());
    return 1;
  }
  Kokkos::Tools::Experimental::set_push_region_callback(throwInSolve);
  bool thrown = false;
  try {
    s.step();
  } catch (const std::runtime_error&) {
    thrown = true;
  }
  Kokkos::Tools::Experimental::set_push_region_callback(nullptr);
  const std::vector<float> m = s.getMasses();
  if (!thrown || m[0] != 1.0f || m[1] != 2.0f) {
    std::fprintf(stderr, "FAIL: thrown %d, masses %g and %g instead of 1 and 2\n", int(thrown),
                 double(m[0]), double(m[1]));
    return 1;
  }
  std::printf("[step exception] PASS: the masses are the bodies' own after an exception\n");
  return 0;
}
}  // namespace

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  return run();
}
