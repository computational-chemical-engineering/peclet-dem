// The friction of one fired impulse (ImpulseFriction, the route without gravity), called directly
// and held against the law in double precision: J = -K^-1 v_t, cut to mu J_n.
//   plain   : bodies with a mass, down to 1e-8 of their turning response. Error at most 50 u (V / l
//   +
//             trace K / l |J|), V the speeds that go in, l the smallest eigenvalue of K. Taking the
//             normal part out of the sliding velocity once instead of twice breaks this bound.
//   sticks  : no sliding at all, velocity along n: no number that is not finite, and no friction
//             beyond the rounding. The sideways response is 0 here. Two things keep the 0/0 out:
//             the question before the division and the fallback after it. This sees only both
//             missing.
//   flap    : a held body that turns about one axis (K has rank 1): friction against the sliding,
//             min(mu J_n, what stops it).
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <random>
#include <vector>

#include "solver_friction.hpp"

using namespace peclet::dem;

namespace {

struct D3 {
  double x, y, z;
};
D3 dbl(F3 a) {
  return {a.x, a.y, a.z};
}
D3 plus(D3 a, D3 b, double f = 1.0) {
  return {a.x + f * b.x, a.y + f * b.y, a.z + f * b.z};
}
double in(D3 a, D3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
D3 cross(D3 a, D3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double size(D3 a) {
  return std::sqrt(in(a, a));
}

// One body against a wall at rest, axes of inertia along the world axes.
struct Case {
  F3 v, w, arm, invI, n;
  float invMass, jn, mu;
};

double respond(const Case& c, D3 s, D3 t) {
  const D3 a = cross(dbl(c.arm), s), b = cross(dbl(c.arm), t), i = dbl(c.invI);
  return in(s, t) * c.invMass + a.x * i.x * b.x + a.y * i.y * b.y + a.z * i.z * b.z;
}
D3 sliding(const Case& c, D3 n) {
  const D3 v = plus(dbl(c.v), cross(dbl(c.w), dbl(c.arm)));
  return plus(v, n, -in(v, n));
}

// The impulse the kernel gives, on whatever backend Kokkos was built for.
std::vector<D3> kernel(const std::vector<Case>& cases) {
  const int N = static_cast<int>(cases.size());
  Kokkos::View<float* [3], CpMem> vel("vel", N), spin("spin", N);
  Kokkos::View<Case*, CpMem> in_("cases", N);
  auto hv = Kokkos::create_mirror_view(vel), hw = Kokkos::create_mirror_view(spin);
  auto hc = Kokkos::create_mirror_view(in_);
  for (int i = 0; i < N; ++i) {
    hc(i) = cases[i];
    const F3 v = cases[i].v, w = cases[i].w;
    hv(i, 0) = v.x, hv(i, 1) = v.y, hv(i, 2) = v.z;
    hw(i, 0) = w.x, hw(i, 1) = w.y, hw(i, 2) = w.z;
  }
  Kokkos::deep_copy(vel, hv), Kokkos::deep_copy(spin, hw), Kokkos::deep_copy(in_, hc);
  Kokkos::View<double* [3], CpMem> out("J", N);
  const ImpulseFriction rub{vel, spin, 0.0f};
  Kokkos::parallel_for(
      "test::impulse_friction", Kokkos::RangePolicy<CpExec>(0, N), KOKKOS_LAMBDA(int i) {
        const Case c = in_(i);
        out(i, 0) = out(i, 1) = out(i, 2) = 0.0;
        const ImpulseEnd a{i, c.invMass, c.invI, F4{0, 0, 0, 1}, c.arm};
        const F3 J = rub.impulse(FiredImpulse{.a = a,
                                              .b = ImpulseEnd{},
                                              .normal = c.n,
                                              .magnitude = c.jn,
                                              .wallVel = F3{0, 0, 0},
                                              .mu = c.mu});
        out(i, 0) = J.x, out(i, 1) = J.y, out(i, 2) = J.z;
      });
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<D3> J(N);
  for (int i = 0; i < N; ++i)
    J[i] = {ho(i, 0), ho(i, 1), ho(i, 2)};
  return J;
}

std::mt19937 rng(7);
float uni(float a, float b) {
  return std::uniform_real_distribution<float>(a, b)(rng);
}
F3 any(float r) {
  return F3{uni(-r, r), uni(-r, r), uni(-r, r)};
}
F3 unit() {
  F3 a = any(1.0f);
  while (dot3(a, a) < 0.05f)
    a = any(1.0f);
  return scale3(a, 1.0f / std::sqrt(dot3(a, a)));
}

int plain() {
  std::vector<Case> cs;
  for (int i = 0; i < 400000; ++i) {
    const float m = std::pow(10.0f, uni(-8.0f, 0.0f)), fast = std::pow(10.0f, uni(-6.0f, 2.0f));
    Case c{any(fast), any(1.0f), any(1.0f),        F3{uni(.2f, 5.f), uni(.2f, 5.f), uni(.2f, 5.f)},
           unit(),    m,         uni(1e-3f, 1.0f), uni(0.05f, 1.0f)};
    if (i % 2) {  // close to sticking: what is left across n is 1e-9 to 1 of the speed along n
      const F3 across = scale3(any(1.0f), fast * std::pow(10.0f, uni(-9.0f, 0.0f)));
      c.v = add3(sub3(scale3(c.n, uni(-fast, fast)), cross3v(c.w, c.arm)), across);
    }
    cs.push_back(c);
  }
  const auto J = kernel(cs);
  int bad = 0;
  double worst = 0;
  for (size_t i = 0; i < cs.size(); ++i) {
    const Case& c = cs[i];
    const D3 n = plus({0, 0, 0}, dbl(c.n), 1.0 / size(dbl(c.n))), vt = sliding(c, n);
    const D3 p = std::fabs(n.x) < 0.7 ? D3{1, 0, 0} : D3{0, 1, 0};
    D3 e = cross(n, p);
    e = plus({0, 0, 0}, e, 1.0 / size(e));
    const D3 f = cross(n, e);
    const double a = respond(c, e, e), b = respond(c, e, f), d = respond(c, f, f);
    const double det = a * d - b * b, mid = 0.5 * (a + d);
    const double low = det / (mid + std::sqrt(0.25 * (a - d) * (a - d) + b * b));
    const double x = in(vt, e), y = in(vt, f);
    D3 want = plus(plus({0, 0, 0}, e, -(d * x - b * y) / det), f, -(a * y - b * x) / det);
    const double cap = double(c.mu) * c.jn;
    if (size(want) > cap)
      want = plus({0, 0, 0}, want, cap / size(want));
    const double V = size(dbl(c.v)) + size(dbl(c.w)) * size(dbl(c.arm));
    const double bound = std::ldexp(1.0, -24) * (V / low + 2 * mid / low * size(want));
    const double off = size(plus(J[i], want, -1.0));
    if (!(off <= std::fmin(50.0 * bound, 2.001 * cap)) || !(size(J[i]) <= 1.0001 * cap))
      ++bad;
    worst = std::fmax(worst, off / bound);
  }
  printf("plain: %zu cases, %d outside the bound, largest error %.1f of 50\n", cs.size(), bad,
         worst);
  return bad;
}

int sticks() {
  std::vector<Case> cs;
  for (int i = 0; i < 100000; ++i) {
    const F3 k{float(int(uni(-3.99f, 3.99f))), float(int(uni(-3.99f, 3.99f))), 1.0f};
    const F3 n = scale3(k, 1.0f / std::sqrt(dot3(k, k)));
    cs.push_back({scale3(k, uni(-1.0f, 1.0f)), F3{0, 0, 0}, any(1.0f),
                  F3{uni(.2f, 5.f), uni(.2f, 5.f), uni(.2f, 5.f)}, n,
                  std::pow(10.0f, uni(-8.0f, 0.0f)), 1.0f, 0.3f});
  }
  const auto J = kernel(cs);
  int bad = 0;
  double worst = 0;
  for (size_t i = 0; i < cs.size(); ++i) {
    // as an impulse: what would stop the rounding of v, for the mass alone
    const double j = size(J[i]) * cs[i].invMass / std::fmax(size(dbl(cs[i].v)), 1e-30);
    if (!(j < 1e-6))  // also catches NaN
      ++bad;
    worst = std::fmax(worst, j);
  }
  printf("sticks: %zu cases, %d with friction or not finite, largest %.1e of v\n", cs.size(), bad,
         worst);
  return bad;
}

// The flap turns about z (axis of inertia), the normal is any direction that its motion can hit.
int flap() {
  std::vector<Case> cs;
  while (cs.size() < 100000) {
    Case c{
        F3{0, 0, 0}, F3{0, 0, uni(-2.0f, 2.0f)}, any(1.0f),       F3{0, 0, uni(.2f, 5.f)}, unit(),
        0.0f,        uni(1e-3f, 1.0f),           uni(0.05f, 1.0f)};
    if (size(sliding(c, dbl(c.n))) > 0.05)
      cs.push_back(c);
  }
  const auto J = kernel(cs);
  int bad = 0;
  double worst = 0;
  for (size_t i = 0; i < cs.size(); ++i) {
    const Case& c = cs[i];
    const D3 vt = sliding(c, dbl(c.n)), t = plus({0, 0, 0}, vt, 1.0 / size(vt));
    const double want = std::fmin(double(c.mu) * c.jn, size(vt) / respond(c, t, t));
    const double off = size(plus(J[i], t, want)) / want;
    if (!(off < 1e-3))
      ++bad;
    worst = std::fmax(worst, off);
  }
  printf("flap: %zu cases, %d off by more than 1e-3, largest %.1e\n", cs.size(), bad, worst);
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  const int bad = plain() + sticks() + flap();
  Kokkos::finalize();
  printf("%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
