// The ballistic gate of the two contact-stabilization passes for contacts with several points:
// computeSideFlags (the one-sided pass, solver_velocity.hpp) and mldetail::eligible (the
// multilevel aggregation, solver_multilevel.hpp). Both compare the pair's pre-solve normal speed
// with a threshold speed. computeVn0 stores that speed as v . Nsum, the SUM over the manifold's
// points, so the comparison has to carry |Nsum|: the decision may depend on the speed of the
// contact and never on the number of points the narrow phase found on the face.
//
// One persistent body-body manifold per case, A above a grounded, resting B, the normal tilted 20
// degrees from the vertical, points placed symmetrically about the face centre (zero torque sum):
//   parallel : n = 1, 2, 4, 8 points with the same normal; approach and separation at 0.99 and
//              1.01 times the threshold, with a slip of half the threshold on top.
//   fan      : 2 points whose normals lie +-30 degrees about the mean normal (|Nsum| = 1.73, not
//              2): the speed is the one along the mean normal, so |Nsum| is the scale and the
//              number of points is not.
// Expected: below the threshold B is held (flag 1) and the pair is coarse-eligible; above it the
// pair stays symmetric (flag 0) and fine-level only.
//
// All walls that a body touches form one manifold, and mldetail::eligible sees it (computeSideFlags
// skips walls). For a sphere in an edge (two normals at 90 degrees, |Nsum| = 1.41) and in a corner
// (three, 1.73) of the box:
//   along the mean normal : the limit is the threshold speed, as for one point;
//   towards one wall only : the limit is 1.41 (edge) and 1.22 (corner) times the threshold. In the
//                           corner the slip gate, the same threshold on the tangential speed, is
//                           the first to act.
//
// A sleeper takes no one-sided push: its motion is discarded after the solve and its inverse mass
// is scaled down, so the impulse that stops it against a held grain is as many times too large, and
// the awake grain would get it from the next warm start. With the upper body asleep the pair stays
// symmetric; the lower one may be a sleeper.
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>

#include "solver_multilevel.hpp"
#include "solver_velocity.hpp"

using namespace peclet::dem;

namespace {

constexpr float kThr = 0.05f;  // threshold speed (8 g dt in the solver)
constexpr float kPi = 3.14159265358979f;

struct Decision {
  int sideFlag;
  bool eligible;
  float vn0, lenN;
};

/// The manifold of `n` points between A (slot 0, above) and B (slot 1). `fan`: half the points
/// have the normal turned by +fan about the slip axis, the other half by -fan.
ManifoldC makeManifold(int n, F3 nrm, F3 tan, float fan) {
  ManifoldC m{};
  m.bodyA = 0;
  m.bodyB = 1;
  m.normal_sum = F4{0, 0, 0, 0};
  for (int k = 0; k < n; ++k) {
    const float a = (n > 1) ? ((k % 2 == 0) ? fan : -fan) : 0.0f;
    const F3 nk = add3(scale3(nrm, std::cos(a)), scale3(tan, std::sin(a)));
    m.normal_sum.x += nk.x;
    m.normal_sum.y += nk.y;
    m.normal_sum.z += nk.z;
    m.rA_sum.x += 0.5f * nrm.x;
    m.rA_sum.y += 0.5f * nrm.y;
    m.rA_sum.z += 0.5f * nrm.z;
    m.rB_sum.x -= 0.5f * nrm.x;
    m.rB_sum.y -= 0.5f * nrm.y;
    m.rB_sum.z -= 0.5f * nrm.z;
  }
  m.num_points = n;
  m.restitution_sum = -1.0f * static_cast<float>(n);  // global material
  m.friction_sum = -1.0f * static_cast<float>(n);
  return m;
}

/// Both gates on one manifold, through the solver's own computeVn0. `sleeper`: the body that sleeps
/// (-1: none).
Decision decide(const ManifoldC& m, F3 vA, F3 nrm, int sleeper = -1) {
  Kokkos::View<ManifoldC*, CpMem> man("man", 1);
  Kokkos::deep_copy(man, m);
  Kokkos::View<float* [3], CpMem> vel("vel", 2), ang("ang", 2), pos("pos", 2);
  auto hv = Kokkos::create_mirror_view(vel);
  auto hp = Kokkos::create_mirror_view(pos);
  const float v[3] = {vA.x, vA.y, vA.z}, d[3] = {nrm.x, nrm.y, nrm.z};
  for (int c = 0; c < 3; ++c) {
    hv(0, c) = v[c];  // A moves, B rests at the origin; the normal points from A to B
    hv(1, c) = 0.0f;
    hp(0, c) = -d[c];
    hp(1, c) = 0.0f;
  }
  Kokkos::deep_copy(vel, hv);
  Kokkos::deep_copy(pos, hp);
  Kokkos::View<int*, CpMem> real("real", 2), color("color", 1);  // colour 0
  auto hr = Kokkos::create_mirror_view(real);
  hr(0) = 0;
  hr(1) = 1;
  Kokkos::deep_copy(real, hr);
  Kokkos::View<unsigned char*, CpMem> persistent("persistent", 1), grounded("grounded", 2),
      flag("flag", 1), asleep("asleep", 2);
  if (sleeper >= 0)
    Kokkos::deep_copy(Kokkos::subview(asleep, sleeper), static_cast<unsigned char>(1));
  Kokkos::deep_copy(persistent, static_cast<unsigned char>(1));
  Kokkos::deep_copy(grounded, static_cast<unsigned char>(1));
  Kokkos::View<float*, CpMem> vn0("vn0", 1);
  Kokkos::View<float* [3], CpMem> vt0("vt0", 1);
  computeVn0(man, 1, BodyPred{.velPred = vel, .angVelPred = ang}, real, /*growthRate=*/0.0f, vn0,
             vt0);

  const F3 gHat{0.0f, 0.0f, -1.0f};
  computeSideFlags(man, 1, real,
                   ShockPropagation{.persistent = persistent,
                                    .posPred = pos,
                                    .gHat = gHat,
                                    .grounded = grounded,
                                    .asleep = asleep},
                   vel, /*riseThr=*/kThr, flag, vn0, /*approachThr=*/kThr);
  int elig = 0;
  Kokkos::parallel_reduce(
      "test_eligible", Kokkos::RangePolicy<CpExec>(0, 1),
      KOKKOS_LAMBDA(int idx, int& acc) {
        acc += mldetail::eligible(man(idx), idx, color, vn0, vt0, persistent, pos, gHat, kThr,
                                  mldetail::kGateSlip)
                   ? 1
                   : 0;
      },
      elig);
  Decision r;
  unsigned char f = 0;
  Kokkos::deep_copy(f, Kokkos::subview(flag, 0));
  Kokkos::deep_copy(r.vn0, Kokkos::subview(vn0, 0));
  r.sideFlag = f;
  r.eligible = elig != 0;
  r.lenN = std::sqrt(m.normal_sum.x * m.normal_sum.x + m.normal_sum.y * m.normal_sum.y +
                     m.normal_sum.z * m.normal_sum.z);
  return r;
}

/// mldetail::eligible, with the gates of the multilevel pass, on a sphere that touches `n` walls
/// with orthogonal normals (x, y, z) and has the velocity `v`.
bool wallEligible(int n, F3 v) {
  ManifoldC m{};
  m.bodyA = 0;
  m.bodyB = -1;
  m.num_points = n;
  m.normal_sum = F4{1.0f, n > 1 ? 1.0f : 0.0f, n > 2 ? 1.0f : 0.0f, 0.0f};
  m.rA_sum = F4{0.5f * m.normal_sum.x, 0.5f * m.normal_sum.y, 0.5f * m.normal_sum.z, 0.0f};
  Kokkos::View<ManifoldC*, CpMem> man("man", 1);
  Kokkos::deep_copy(man, m);
  Kokkos::View<float* [3], CpMem> vel("vel", 1), ang("ang", 1), pos("pos", 1), vt0("vt0", 1);
  auto hv = Kokkos::create_mirror_view(vel);
  hv(0, 0) = v.x;
  hv(0, 1) = v.y;
  hv(0, 2) = v.z;
  Kokkos::deep_copy(vel, hv);
  Kokkos::View<int*, CpMem> real("real", 1), color("color", 1);
  Kokkos::View<unsigned char*, CpMem> persistent("persistent", 1);
  Kokkos::View<float*, CpMem> vn0("vn0", 1);
  computeVn0(man, 1, BodyPred{.velPred = vel, .angVelPred = ang}, real, /*growthRate=*/0.0f, vn0,
             vt0);
  int elig = 0;
  Kokkos::parallel_reduce(
      "test_wall_eligible", Kokkos::RangePolicy<CpExec>(0, 1),
      KOKKOS_LAMBDA(int idx, int& acc) {
        acc += mldetail::eligible(man(idx), idx, color, vn0, vt0, persistent, pos,
                                  F3{0.0f, 0.0f, -1.0f}, kThr, mldetail::kGateSlip)
                   ? 1
                   : 0;
      },
      elig);
  return elig != 0;
}

/// A sphere in `n` walls moves along `dir` (unit length): eligible up to `limit` threshold speeds.
int checkWalls(const char* name, int n, F3 dir, float limit) {
  int bad = 0;
  for (float s : {0.99f, 1.01f}) {
    const bool got = wallEligible(n, scale3(dir, s * limit * kThr));
    const bool ok = got == (s < 1.0f);
    std::printf("%-22s walls=%d speed=%.3f thr: eligible %d %s\n", name, n, s * limit, got ? 1 : 0,
                ok ? "ok" : "FAIL");
    bad += ok ? 0 : 1;
  }
  return bad;
}

int check(const char* name, const ManifoldC& m, float speed, F3 nrm, F3 tan) {
  const F3 vA = add3(scale3(nrm, speed), scale3(tan, 0.5f * kThr));
  const Decision r = decide(m, vA, nrm);
  const bool slow = std::fabs(speed) <= kThr;
  const bool okSide = r.sideFlag == (slow ? 1 : 0), okMl = r.eligible == slow;
  std::printf(
      "%-8s n=%d speed=%+.2f thr |Nsum|=%.3f vn0=%+.4f thr: side flag %d %s, eligible %d %s\n",
      name, m.num_points, speed / kThr, r.lenN, r.vn0 / kThr, r.sideFlag, okSide ? "ok" : "FAIL",
      r.eligible ? 1 : 0, okMl ? "ok" : "FAIL");
  return (okSide ? 0 : 1) + (okMl ? 0 : 1);
}

/// A slow pair with one sleeper: the side flag must be `want`.
int checkSleeper(const char* name, F3 nrm, int sleeper, int want) {
  const Decision r =
      decide(makeManifold(1, nrm, F3{1, 0, 0}, 0.0f), scale3(nrm, 0.5f * kThr), nrm, sleeper);
  std::printf("%-30s side flag %d %s\n", name, r.sideFlag, r.sideFlag == want ? "ok" : "FAIL");
  return r.sideFlag == want ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    const float tilt = 20.0f * kPi / 180.0f;
    const F3 nrm{std::sin(tilt), 0.0f, -std::cos(tilt)};  // A -> B
    const F3 tan{std::cos(tilt), 0.0f, std::sin(tilt)};
    for (int n : {1, 2, 4, 8})
      for (float s : {0.99f, 1.01f, -0.99f, -1.01f})
        bad += check("parallel", makeManifold(n, nrm, tan, 0.0f), s * kThr, nrm, tan);
    for (float s : {0.99f, 1.01f, -0.99f, -1.01f})
      bad += check("fan", makeManifold(2, nrm, tan, 30.0f * kPi / 180.0f), s * kThr, nrm, tan);
    const float h2 = std::sqrt(0.5f), h3 = std::sqrt(1.0f / 3.0f);
    bad += checkWalls("one wall", 1, F3{1, 0, 0}, 1.0f);
    bad += checkWalls("edge, mean normal", 2, F3{h2, h2, 0}, 1.0f);
    bad += checkWalls("edge, one wall", 2, F3{1, 0, 0}, std::sqrt(2.0f));
    bad += checkWalls("corner, mean normal", 3, F3{h3, h3, h3}, 1.0f);
    bad += checkWalls("corner, one wall", 3, F3{1, 0, 0}, std::sqrt(1.5f));
    const F3 down{0, 0, -1}, up{0, 0, 1};  // from A to B: A is the upper body, or the lower one
    bad += checkSleeper("A on B, A asleep", down, 0, 0);
    bad += checkSleeper("A on B, B asleep", down, 1, 1);
    bad += checkSleeper("B on A, B asleep", up, 1, 0);
    bad += checkSleeper("B on A, A asleep", up, 0, 2);
    std::printf("[ballistic_gate] %s: %d wrong decisions of 54 (exec: %s)\n", bad ? "FAIL" : "PASS",
                bad, CpExec::name());
  }
  Kokkos::finalize();
  return bad ? 1 : 0;
}
