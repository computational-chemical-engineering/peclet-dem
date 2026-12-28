/// @file
/// @brief dem — test-only checks of the graph colorings behind the contact solves
/// (`Simulation.diagnostics`): conflicts and uncolored items of the last solved substep.
#ifndef DEM_COLORING_CHECKS_HPP
#define DEM_COLORING_CHECKS_HPP

#include <algorithm>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <utility>

#include "contact_preprocessing.hpp"
#include "particles.hpp"
#include "solve_copies.hpp"
#include "solve_driver.hpp"  // readInt
#include "solver_multilevel.hpp"

namespace peclet::dem {

/// TEST-ONLY colouring self-check: over the LAST solved substep's colourings, count how many
/// (manifold, contact) pairs violate the graph-colouring invariant "no two same-colour items share
/// a body" — must be exactly (0, 0) for a valid colouring (the incremental warm-start path must
/// never import a conflict). Returns {velocity-colour conflicts, position-colour conflicts}.
inline std::pair<int, int> coloringConflicts(const Particles& P) {
  CpExec space;
  const int nm = readInt(P.manifoldCount);
  const int nc = readInt(P.contactCount);
  // Colouring vertices include the hub copy slots (docs/contact_solve_framework.md §4.4), which
  // sit above the SoA's live span; under MPI the contacts also reference ghost slots.
  const int nb = std::max({P.numParticles, P.numReal, P.velCopies.slotBase, P.posCopies.slotBase}) +
                 std::max(P.velCopies.nCopies, P.posCopies.nCopies) + 1;
  Kokkos::View<std::uint64_t*, CpMem> seen("dbg_color_seen", std::max(nb, P.capacity + 1));
  int velConf = 0, posConf = 0;
  if (nm > 0) {
    Kokkos::deep_copy(space, seen, std::uint64_t(0));
    auto manifolds = P.manifolds;
    auto realIdx = P.realIndices;
    auto mColor = P.manifoldColor;
    const SlotOverride ov = P.velCopies.nHubs > 0
                                ? SlotOverride{P.velCopies.slotA, P.velCopies.slotB, {}, 1.0f}
                                : SlotOverride{};
    Kokkos::parallel_reduce(
        "peclet::dem::dbg_vel_color", Kokkos::RangePolicy<CpExec>(space, 0, nm),
        KOKKOS_LAMBDA(int idx, int& acc) {
          const int c = mColor(idx);
          if (c < 0)
            return;
          const auto m = manifolds(idx);
          const std::uint64_t bit = std::uint64_t(1) << c;
          if ((Kokkos::atomic_fetch_or(&seen(ov.slotA(idx, realIdx(m.bodyA))), bit) >> c) & 1)
            acc += 1;
          if (m.bodyB >= 0 &&
              ((Kokkos::atomic_fetch_or(&seen(ov.slotB(idx, realIdx(m.bodyB))), bit) >> c) & 1))
            acc += 1;
        },
        velConf);
  }
  // Position graph: its edges are the position units (docs/contact_solve_framework.md §4.3),
  // each the leader contact's (bodyA, bodyB) -- a unit's contacts share one colour by design.
  const int nu = P.numPosUnits;
  if (nc > 0 && nu > 0) {
    Kokkos::deep_copy(space, seen, std::uint64_t(0));
    auto contacts = P.contacts;
    auto uColor = P.unitColor;
    const PosUnits units{P.unitStart, P.unitContacts};
    const SlotOverride ov = P.posCopies.nHubs > 0
                                ? SlotOverride{P.posCopies.slotA, P.posCopies.slotB, {}, 1.0f}
                                : SlotOverride{};
    Kokkos::parallel_reduce(
        "peclet::dem::dbg_pos_color", Kokkos::RangePolicy<CpExec>(space, 0, nu),
        KOKKOS_LAMBDA(int idx, int& acc) {
          const int c = uColor(idx);
          if (c < 0)
            return;
          const auto ct = contacts(units.leader(idx));
          const std::uint64_t bit = std::uint64_t(1) << c;
          if ((Kokkos::atomic_fetch_or(&seen(ov.slotA(idx, ct.bodyA)), bit) >> c) & 1)
            acc += 1;
          if (ct.bodyB >= 0 &&
              ((Kokkos::atomic_fetch_or(&seen(ov.slotB(idx, ct.bodyB)), bit) >> c) & 1))
            acc += 1;
        },
        posConf);
  }
  space.fence();
  return {velConf, posConf};
}

/// TEST-ONLY: (velocity, position) edges the LAST substep's colourings left uncoloured (-1, or
/// -3 = no free colour): manifolds and position units. After hub splitting this is 0 or the step
/// threw (the colouring invariant, docs/contact_solve_framework.md §4.2, §12 S3). Single-rank:
/// under MPI the non-owned tail of the manifold list keeps stale colours.
inline std::pair<int, int> coloringLeftovers(const Particles& P) {
  CpExec space;
  const int nm = readInt(P.manifoldCount);
  const int nu = P.numPosUnits;
  int velLeft = 0, posLeft = 0;
  auto mColor = P.manifoldColor;
  auto uColor = P.unitColor;
  if (nm > 0 && P.velocityUseGS)
    Kokkos::parallel_reduce(
        "peclet::dem::dbg_vel_left", Kokkos::RangePolicy<CpExec>(space, 0, nm),
        KOKKOS_LAMBDA(int i, int& acc) {
          acc += (mColor(i) == -1 || mColor(i) == kColorUncolourable) ? 1 : 0;
        },
        velLeft);
  if (nu > 0)
    Kokkos::parallel_reduce(
        "peclet::dem::dbg_pos_left", Kokkos::RangePolicy<CpExec>(space, 0, nu),
        KOKKOS_LAMBDA(int u, int& acc) {
          acc += (uColor(u) == -1 || uColor(u) == kColorUncolourable) ? 1 : 0;
        },
        posLeft);
  space.fence();
  return {velLeft, posLeft};
}

/// TEST-ONLY (docs/contact_solve_framework.md §WO-4 item 3): same-colour pairs at an AGGREGATE
/// in the last multilevel hierarchy, summed over levels -- a valid coarse colouring is
/// group-disjoint per (level, colour). 0 when no hierarchy was built.
inline int multilevelColoringConflicts(const Particles& P) {
  const auto& L = P.mlLast;
  if (L.numLevels <= 0 || L.numManifolds <= 0)
    return 0;
  CpExec space;
  const int nm = L.numManifolds, nb = L.numBodies;
  Kokkos::View<int*, CpMem> grp("dbg_ml_grp", nb);
  auto realIdx = P.realIndices;
  auto manifolds = P.manifolds;
  auto cp = P.mlColorPacked;
  auto parent = P.mlParent;
  Kokkos::parallel_for(
      "peclet::dem::dbg_ml_grp0", Kokkos::RangePolicy<CpExec>(space, 0, nb),
      KOKKOS_LAMBDA(int i) { grp(i) = i; });
  int total = 0;
  for (int lvl = 1; lvl <= L.numLevels; ++lvl) {
    const int pOff = L.parentOff[lvl - 1], ng = L.numGroups[lvl - 1];
    const int shift = 6 * (lvl - 1);
    Kokkos::parallel_for(
        "peclet::dem::dbg_ml_compose", Kokkos::RangePolicy<CpExec>(space, 0, nb),
        KOKKOS_LAMBDA(int i) { grp(i) = parent(pOff + grp(i)); });
    Kokkos::View<std::uint64_t*, CpMem> seen("dbg_ml_seen", ng + 1);
    int conf = 0;
    Kokkos::parallel_reduce(
        "peclet::dem::dbg_ml_color", Kokkos::RangePolicy<CpExec>(space, 0, nm),
        KOKKOS_LAMBDA(int idx, int& acc) {
          const int c = static_cast<int>((cp(idx) >> shift) & 63);
          if (c == kMlSlotSkip)
            return;
          const auto m = manifolds(idx);
          const int gA = grp(realIdx(m.bodyA));
          const int gB = m.bodyB >= 0 ? grp(realIdx(m.bodyB)) : -1;
          const std::uint64_t bit = std::uint64_t(1) << c;
          if ((Kokkos::atomic_fetch_or(&seen(gA), bit) >> c) & 1)
            acc += 1;
          if (gB >= 0 && gB != gA && ((Kokkos::atomic_fetch_or(&seen(gB), bit) >> c) & 1))
            acc += 1;
        },
        conf);
    total += conf;
  }
  space.fence();
  return total;
}

}  // namespace peclet::dem

#endif  // DEM_COLORING_CHECKS_HPP
