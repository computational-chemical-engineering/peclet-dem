/// @file
/// @brief dem — the shared contact-solve driver: the full modern velocity + position solve
/// sequence (warm-started colored PGS with persistent contacts, gravity statics / stabilization
/// passes, friction, colored-GS overlap projection, adaptive stops), extracted from demStep so the
/// single-GPU and the distributed (MPI) steps run ONE driver instead of drifting copies.
///
/// The two callers differ only through the `Hooks` policy:
///   * SoloSolveHooks (single-GPU): every hook is a no-op / identity — the driver compiles to
///     exactly the pre-extraction demStep sequence (validated bit-for-bit on the Serial backend).
///   * MpiSolveHooks (step_solve_mpi.hpp, PECLET_DEM_MPI): processor-block Gauss–Seidel with a
///     SINGLE owner per contact (docs/mpi_momentum_conservation.md) — `nc` / `nm` are the counts
///     of the contacts / manifolds this rank owns, and only they are swept, over owned + ghost
///     body slots; the partner half of every impulse lands in the ghost slot. `beginSolve` marks
///     the ghosts' velocity baselines; `syncVelocities` / `syncPositions` reverse-accumulate each
///     ghost's change since its baseline onto its owner, then refresh owner->ghost (reverse, then
///     forward), every `syncEvery` iterations plus once after every solve phase;
///     `publishPositions` opens the position phase with a forward only (the integration of a
///     ghost is not an interaction); `syncFrictionCounts` makes the legacy-friction counts and
///     `syncContactCounts` the Jacobi count-averaging counts the serial ones.
///     `visibleManifolds(nm)` is the whole visible range, read only by the label passes
///     (warm-ledger match, grounded / height levels). `allMax` turns each adaptive-stop residual
///     into a global MPI_Allreduce(MAX) so all ranks take the same break (a rank-local break
///     would desynchronise the collective syncs and deadlock); `allMaxAny` folds a rank-local
///     vote (the colouring-invariant check, §12 S3) into that same Allreduce.
///
/// `nBodies` is the body-slot span of the solve graph: numReal on the single-GPU path (ghost slots
/// are realIndices-mapped onto their owners), numReal + numGhost under MPI (ghosts are self-mapped
/// slots solved in place). `keyIdx` maps a body slot to the identity used in the persistent-pair
/// keys: realIndices on the single-GPU path, the global particle id under MPI (local slots are not
/// stable across halo rebuilds / migration).
#ifndef DEM_SOLVE_DRIVER_HPP
#define DEM_SOLVE_DRIVER_HPP

#include <algorithm>
#include <cstdlib>
#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "broadphase_arborx.hpp"
#include "contact_point.hpp"
#include "contact_preprocessing.hpp"
#include "open_contacts.hpp"
#include "particles.hpp"
#include "solve_copies.hpp"
#include "solver_friction.hpp"
#include "solver_multilevel.hpp"
#include "solver_position.hpp"
#include "solver_velocity.hpp"

namespace peclet::dem {

inline int readInt(Kokkos::View<int, CpMem> v) {
  int h;
  Kokkos::deep_copy(h, v);
  return h;
}
inline float readFloat(Kokkos::View<float, CpMem> v) {
  float h;
  Kokkos::deep_copy(h, v);
  return h;
}

/// gid(i) = base + i over [0, n) — the per-rank global-id re-base of the distributed step
/// (namespace scope: nvcc forbids KOKKOS_LAMBDA in member functions).
inline void fillGidBase(Vi gid, int n, int base) {
  Kokkos::parallel_for(
      "peclet::dem::gid_base", Kokkos::RangePolicy<CpExec>(0, n),
      KOKKOS_LAMBDA(int i) { gid(i) = base + i; });
  Kokkos::fence();
}

/// Largest effective particle radius over the owned set (= max scale × globalScale, growth
/// included). The ghost band + broadphase margin are sized off THIS, not globalScale directly, so
/// they scale with the actual grain size — set particles in SI (`radius = 1e-3`, globalScale left
/// at 1) and the halo layer follows automatically. For the usual convention (globalScale ≈ grain
/// size, scale ≈ 1) it is numerically identical to the old `1.0*globalScale`.
inline float maxOwnedRadius(const Particles& P) {
  if (P.numReal <= 0)
    return P.globalScale * P.baseRadius;
  float mx = 0.0f;
  auto sc = P.scale;
  Kokkos::parallel_reduce(
      "peclet::dem::max_scale", Kokkos::RangePolicy<CpExec>(0, P.numReal),
      KOKKOS_LAMBDA(int i, float& m) { m = sc(i) > m ? sc(i) : m; }, Kokkos::Max<float>(mx));
  return mx * P.globalScale * P.baseRadius;
}

/// World radii rad(i) = scale(i) * globalScale * baseRadius over [0, n): the owned span before a
/// step, owned + ghosts after periodic ghost generation or a halo gather. Every step driver (XPBD,
/// overlap probe, force-based, their distributed forms) fills the radii through this one kernel.
/// Fences the default instance: the callers' next launch on that instance is stream-ordered
/// anyway, so the fence changes nothing about the result.
inline void fillWorldRadii(Vf scale, Vf rad, float gs, float bR, int n) {
  CpExec space;
  Kokkos::parallel_for(
      "peclet::dem::world_radii", Kokkos::RangePolicy<CpExec>(space, 0, n),
      KOKKOS_LAMBDA(int i) { rad(i) = scale(i) * gs * bR; });
  space.fence();
}

/// Broad phase with an automatically-grown pair buffer.
///
/// `findCollisionsArborX` guards its pair WRITES at `maxPairs` but returns the RAW candidate count,
/// which can exceed `P.pairs`' capacity once a bed compacts (more neighbour pairs than the buffer
/// holds — e.g. a fluidized bed driven denser by the CFD-DEM drag). Feeding that raw count straight
/// into `detectContacts` as its loop bound makes the narrowphase read `P.pairs` out of bounds
/// → `cudaErrorIllegalAddress`. Here we detect the overflow, reallocate `P.pairs` (with headroom so
/// an oscillating count doesn't realloc every step) and re-run once so no candidate pair is
/// silently dropped, then clamp defensively so the returned count is ALWAYS ≤ the buffer extent —
/// the narrowphase can never walk off the end regardless.
/// The search replaces the list of the Verlet skin (impNumPairs), which shares the buffer.
inline int findCollisionsGrow(Particles& P, float margin) {
  P.impNumPairs = -1;
  const float boxCap = std::max(std::max(P.domain.size.x, P.domain.size.y), P.domain.size.z);
  int np = findCollisionsArborX(P.posPred, P.crad(), P.numParticles, P.numReal, margin, P.pairs,
                                P.pairCount, boxCap);
  if (np > static_cast<int>(P.pairs.extent(0))) {
    const int grown = np + np / 2 + 64;  // 1.5× + slack
    Kokkos::realloc(Kokkos::WithoutInitializing, P.pairs, grown);
    P.maxPairs = grown;
    np = findCollisionsArborX(P.posPred, P.crad(), P.numParticles, P.numReal, margin, P.pairs,
                              P.pairCount, boxCap);
  }
  return std::min(np, static_cast<int>(P.pairs.extent(0)));
}

/// An impulse step ends the list of step_hertz: it searches into the same buffer, and it moves the
/// bodies without the springs that belong to the list and to the walls.
inline void dropHertzList(Particles& P) {
  P.hertzNumPairs = -1;
  P.hertzPrevCount = 0;
  if (P.hertzWallHistory) {
    Kokkos::deep_copy(P.hertzXiWall, 0.0f);
    Kokkos::deep_copy(P.hertzSnWall, 0.0f);
    P.hertzWallHistory = false;
  }
}

/// Verlet-cached impulse broadphase (single-GPU, non-periodic). Reuse the last ArborX candidate
/// list while no particle's predicted position has moved more than skin/2 since the build; the list
/// is built at `margin + skin`, so every within-`margin` pair is still present between rebuilds — a
/// SUPERSET, so the narrowphase yields identical contacts (order differs -> run-scatter, like the
/// colouring/fused paths). Rebuilds on an invalid cache, growth beyond the skin, or the
/// displacement bound. Composes with sleeping: a frozen bed has zero displacement, so it never
/// rebuilds. The caller guarantees non-periodic (no per-step ghost-slot churn) and verletSkinFrac >
/// 0.
inline int findCollisionsVerlet(Particles& P, float margin, float maxRad) {
  const float skin = P.verletSkinFrac * maxRad;
  bool rebuild = (P.impNumPairs < 0);
  if (!rebuild) {
    float md2 = 0.0f;
    auto pp = P.posPred;
    auto rp = P.impRefPos;
    Kokkos::parallel_reduce(
        "peclet::dem::verlet_disp", Kokkos::RangePolicy<CpExec>(0, P.numReal),
        KOKKOS_LAMBDA(int i, float& acc) {
          const float dx = pp(i, 0) - rp(i, 0), dy = pp(i, 1) - rp(i, 1), dz = pp(i, 2) - rp(i, 2);
          const float d = dx * dx + dy * dy + dz * dz;
          if (d > acc)
            acc = d;
        },
        Kokkos::Max<float>(md2));
    Kokkos::fence();
    // Growth grows radii between rebuilds; a pair can close by ~2x the radius growth with no CoM
    // motion, so fold it into the displacement budget.
    const float grow = std::max(0.0f, maxRad - P.impRefMaxRad);
    if (std::sqrt(md2) + 2.0f * grow > 0.5f * skin)
      rebuild = true;
  }
  if (rebuild) {
    const int np = findCollisionsGrow(P, margin + skin);  // candidate list at margin + skin
    const auto rng = Kokkos::pair<int, int>(0, P.numReal);
    Kokkos::deep_copy(Kokkos::subview(P.impRefPos, rng, Kokkos::ALL),
                      Kokkos::subview(P.posPred, rng, Kokkos::ALL));
    P.impNumPairs = np;
    P.impRefMaxRad = maxRad;
    return np;
  }
  return P.impNumPairs;  // reuse the cached candidate list (P.pairs is unchanged)
}

#ifdef KOKKOS_ENABLE_CUDA
/// Capture-once / replay-N for the iteration loops. Each velocity / stabilization / position
/// iteration re-submits an IDENTICAL sequence of tiny kernels (colour sweeps, coarse cycles) —
/// measured 3,300 launches per step at 25k, ~11 ms of pure host submission, the step's actual
/// bound. A CUDA graph replays the whole iteration as ONE launch; the residual readback (which
/// must stay on the host) runs between replays exactly as it ran between submissions, so the
/// numerics are the submission-path's, bit for bit. Falls back cleanly (returns false) when the
/// stream refuses capture; MPI paths never capture (ghost syncs inside the loop).
struct CudaIterGraph {
  cudaGraphExec_t exec = nullptr;
  template <class F>
  bool capture(CpExec& space, F&& emit, void*& cacheSlot) {
    cudaStream_t str = space.cuda_stream();
    if (cudaStreamBeginCapture(str, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    emit();
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(str, &g) != cudaSuccess || g == nullptr) {
      (void)cudaGetLastError();
      return false;
    }
    // Instantiation dominates the per-step graph cost (~10 us/node); the topology is stable
    // step-to-step, so refresh last step's executable in place and only re-instantiate when the
    // structure genuinely changed (bucket emptiness pattern / colour count shifts).
    if (cacheSlot != nullptr) {
      exec = static_cast<cudaGraphExec_t>(cacheSlot);
      cudaGraphExecUpdateResultInfo ri;
      if (cudaGraphExecUpdate(exec, g, &ri) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaGraphExecDestroy(exec);
        exec = nullptr;
        cacheSlot = nullptr;
      }
    }
    if (exec == nullptr) {
      if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        exec = nullptr;
      }
      cacheSlot = exec;
    }
    cudaGraphDestroy(g);
    return exec != nullptr;
  }
  void launch(CpExec& space) { cudaGraphLaunch(exec, space.cuda_stream()); }
  // the executable is owned by the cross-step cache slot, not this per-step handle
};
/// Capture `emitVar`'s launches as a CUDA graph into `slotVar` (single-rank only). `P` is the
/// enclosing scope's Particles: P.cudaGraphs is the set_cuda_graphs() policy.
#define PECLET_DEM_GRAPH_LOOP(useVar, graphVar, emitVar, slotVar) \
  if constexpr (!Hooks::distributed) {                            \
    if (P.cudaGraphs)                                             \
      useVar = graphVar.capture(space, emitVar, slotVar);         \
  }
#else
struct CudaIterGraph {
  template <class F>
  bool capture(CpExec&, F&&, void*&) {
    return false;
  }
  void launch(CpExec&) {}
};
#define PECLET_DEM_GRAPH_LOOP(useVar, graphVar, emitVar, slotVar) (void)graphVar;
#endif

/// Rank-level M (docs/contact_solve_framework.md §13.3) as the hooks expose it to the driver:
/// whether this rank reconciles copies with neighbours at all (it sends or receives ghosts). The
/// per-slot counts themselves live in Particles (aVel / aPos from the driver's activity pass,
/// kVel / kPos from the halo's openings) and feed the solve-view builder
/// (buildSolveViewsRankK) and the coarse vertex masses.
struct RankK {
  bool exchanges = false;
  // Rank-level X (§1.4, WO-6): this rank's colour col(r), the number of colours C of the rank
  // graph, and the sync interval (solver iterations per sync) that the holder cycle steps with.
  int color = 0;
  int numColors = 1;
  int syncInterval = 1;
};

/// Single-GPU hooks: no ghost refresh, residuals are already global. Everything inlines away.
struct SoloSolveHooks {
  static constexpr bool distributed = false;
  float allMax(float v) const { return v; }
  float allMaxAny(float v, bool&) const { return v; }
  bool syncPoint(int) const { return false; }
  int visibleManifolds(int nm) const { return nm; }
  void beginSolve(Particles&) const {}
  void syncVelocities(Particles&) const {}
  void publishPositions(Particles&) const {}
  void syncPositions(Particles&) const {}
  void syncFrictionCounts(Particles&) const {}
  void syncContactCounts(Particles&) const {}
  // Rank-level M (docs/contact_solve_framework.md §13.3): a single rank has no remote copies, so
  // the opening is "step 0" only -- k = max(1, a(own)) = WO-4's groupK, which the driver uses
  // directly -- and there is no rank-level k to expose.
  RankK rankK() const { return {}; }
  void openVelocityPhase(Particles&, bool) const {}
  void openPositionCounts(Particles&, bool) const {}
  void restoreOrphanBalance(Particles&) const {}
};

/// Diagnostics (docs/contact_solve_framework.md §12 S12): the device scalar a fused main loop
/// writes its iteration count to (slot 0 velocity, 1 position), allocated on first use.
inline int* demIterCountSlot(Particles& P, int slot) {
  if (P.iterCountDev.extent(0) < 2)
    P.iterCountDev = Kokkos::View<int*, CpMem>("peclet::dem::iter_count", 2);
  return P.iterCountDev.data() + slot;
}
/// The count a fused main loop wrote (one small readback, only with P.iterCounters on); -1 with
/// the counters off (no fence, no copy).
inline int demReadIterCount(const Particles& P, int slot) {
  if (!P.iterCounters || P.iterCountDev.extent(0) < 2)
    return -1;
  int v = -1;
  Kokkos::deep_copy(v, Kokkos::subview(P.iterCountDev, slot));
  return v;
}

/// The colouring invariant (§4.2 item 4, §12 S3): the failing phase's edges, the accumulated
/// message, and whether the distributed vote is still owed. A single rank throws at seal(); the
/// distributed step throws inside the first stop vote, on every rank.
struct ColoringInvariant {
  Kokkos::View<int*, CpMem> edgeA, edgeB;  // a failed phase's colouring edges (scratch)
  std::string msg;
  bool pending = false;

  void note(const char* phase, Kokkos::View<const int*, CpMem> color, int n,
            Kokkos::View<const int*, CpMem> vertexDegree) {
    // Name the first uncolourable edge's vertices and their degrees (host readback, error path).
    auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), color);
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), edgeA);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), edgeB);
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vertexDegree);
    int bad = 0, first = -1;
    for (int e = 0; e < n; ++e)
      if (hc(e) == -1 || hc(e) == kColorUncolourable) {
        ++bad;
        if (first < 0)
          first = e;
      }
    std::string m = std::string("colouring invariant violated: ") + std::to_string(bad) + " " +
                    phase + " uncolourable edges after hub splitting";
    if (first >= 0) {
      m += " (first: vertex " + std::to_string(ha(first)) + ", degree " +
           std::to_string(ha(first) >= 0 ? hd(ha(first)) : 0);
      if (hb(first) >= 0)
        m += "; vertex " + std::to_string(hb(first)) + ", degree " + std::to_string(hd(hb(first)));
      m += ")";
    }
    msg += (msg.empty() ? "" : "; ") + m;
  }

  // The colouring invariant (§4.2 item 4, §12 S3): a single rank throws now; the distributed step
  // votes the flag in its first stop Allreduce and every rank throws there (a rank-local throw
  // would leave the others waiting in a collective).
  template <class Hooks>
  void seal() {
    pending = !msg.empty();
    if constexpr (!Hooks::distributed) {
      if (pending)
        throw std::runtime_error(msg);
    }
  }

  template <class Hooks>
  float vote(const Hooks& hooks, float res) {
    bool bad = pending;
    pending = false;
    const float r = hooks.allMaxAny(res, bad);
    if (bad)
      throw std::runtime_error(
          msg.empty() ? std::string("colouring invariant violated on another rank") : msg);
    return r;
  }
};

/// Room for nCopies copy slots appended at slotBase (the colour phases' hub copies).
inline void growCopySlots(Particles& P, int slotBase, int nCopies) {
  if (slotBase + nCopies > P.capacity)
    P.ensureCapacity(slotBase + nCopies + 64);
}

/// Velocity-phase colouring (docs/contact_solve_framework.md §4.2 item 4, §4.4), the PGS paths
/// only: colour the manifold graph -- incrementally or in full -- and, if an edge found no free
/// colour, split the hubs into copies and recolour. Returns the colour count; a failed attempt
/// leaves its colouring edges in inv.edgeA / inv.edgeB for inv.note.
template <class Hooks>
inline int colorVelocityPhase(Particles& P, int nm, int nBodies, bool usePersistPre,
                              bool incrColorOff,
                              const Kokkos::View<const unsigned char*, CpMem> mSleep,
                              PhaseCopies& vcs, int slotBase, ColoringInvariant& inv) {
  Kokkos::View<int*, CpMem>& edgeA = inv.edgeA;
  Kokkos::View<int*, CpMem>& edgeB = inv.edgeB;
  int velLeftover = 0;
  int numColors = 0;
  // Incremental colouring (single-GPU PGS path only): carry surviving pairs' colours across
  // substeps, re-arbitrating only the new manifolds. Bit-identical colouring FORM to the full
  // recolour; forced full on the fresh substep and when the colour count creeps > 1.3x the last
  // full recolour (compaction keeps the serialized-phase count bounded). Under MPI or g == 0 the
  // full recolour stays (a carried colour can cross a rank boundary it never arbitrated against).
  const bool incrColor = usePersistPre && P.velocityUseGS && !Hooks::distributed && !incrColorOff;
  if (incrColor) {
    // A substep coloured through hub copies carried per-COPY colours: recolour in full.
    bool didFull = (P.prevPairCount <= 0) || P.velCopiesLastSubstep;
    numColors = colorManifoldsIncremental(P.manifolds, nm, P.realIndices, nBodies,
                                          P.prevManifoldColors(), P.manifoldColor, P.colorScratch(),
                                          velLeftover, /*forceFull*/ didFull, mSleep);
    if (!didFull && P.velLastFullColors > 0 && numColors > (P.velLastFullColors * 13) / 10) {
      numColors = colorManifoldsIncremental(
          P.manifolds, nm, P.realIndices, nBodies, P.prevManifoldColors(), P.manifoldColor,
          P.colorScratch(), velLeftover, /*forceFull*/ true, mSleep);
      didFull = true;
    }
    if (didFull)
      P.velLastFullColors = numColors;
  } else {
    numColors = colorManifolds(P.manifolds, nm, P.realIndices, nBodies, P.manifoldColor,
                               P.colorScratch(), velLeftover, mSleep, {},
                               /*dedupTwins*/ !Hooks::distributed);
  }
  if (velLeftover > 0 && nm > 0) {
    // Attempt failed: hub copies over the vertices realIdx(body) (§4.4), full recolour.
    edgeA = Kokkos::View<int*, CpMem>("peclet::dem::copies_eA", nm);
    edgeB = Kokkos::View<int*, CpMem>("peclet::dem::copies_eB", nm);
    velocityEdgeEnds(P.manifolds, nm, P.realIndices,
                     Kokkos::View<const int*, CpMem>(P.manifoldColor), edgeA, edgeB);
    growCopyView(P.vertexDegree, static_cast<std::size_t>(nBodies), "peclet::dem::vertexDegree");
    vertexDegree(edgeA, edgeB, nm, nBodies, P.vertexDegree);
    buildHubCopies(edgeA, edgeB, nm, nBodies, slotBase, P.vertexDegree, vcs);
    growCopySlots(P, slotBase, vcs.nCopies);
    const SlotOverride ovColor{vcs.slotA, vcs.slotB, {}, 1.0f};
    numColors = colorManifolds(P.manifolds, nm, P.realIndices, nBodies, P.manifoldColor,
                               P.colorScratch(), velLeftover, mSleep, ovColor,
                               /*dedupTwins*/ !Hooks::distributed, slotBase + vcs.nCopies);
    if (incrColor)
      P.velLastFullColors = numColors;
    buildCopyGroups(P.realIndices, nBodies, P.numReal, P.vertexDegree, {}, vcs,
                    /*identityBodies*/ true);
    P.splitStats.lightHubs = countLightHubs(vcs, edgeA, edgeB, nm, nBodies,
                                            Kokkos::View<const float*, CpMem>(P.invMass));
    if (velLeftover > 0)
      inv.note("velocity", Kokkos::View<const int*, CpMem>(P.manifoldColor), nm, P.vertexDegree);
  }
  P.velCopiesLastSubstep = vcs.nCopies > 0;
  return numColors;
}

/// Position-phase colouring (docs/contact_solve_framework.md §4.2 item 3, §4.3, §4.4), the PGS
/// paths only: build the position units, colour them -- incrementally or in full -- with hub
/// copies when an edge found no free colour (and fold groups for periodic images), then give
/// every contact its unit's colour. Returns the colour count; a failed attempt leaves its
/// colouring edges in inv.edgeA / inv.edgeB for inv.note.
template <class Hooks>
inline int colorPositionPhase(Particles& P, int nc, int nm, bool usePersistPre, bool incrColorOff,
                              const Kokkos::View<const unsigned char*, CpMem> cSleep,
                              PhaseCopies& pcs, int slotBase, ColoringInvariant& inv,
                              int& numPosUnits, PosUnits& posUnits) {
  Kokkos::View<int*, CpMem>& edgeA = inv.edgeA;
  Kokkos::View<int*, CpMem>& edgeB = inv.edgeB;
  int posLeftover = 0;
  int numPosColors = 0;
  // Incremental position colouring, same single-GPU PGS gate + creep policy as the velocity path.
  const bool incrPosColor =
      usePersistPre && P.velocityUseGS && !Hooks::distributed && !incrColorOff;
  bool posDidFull = false;
  numPosUnits = buildPositionUnits(P.contacts, nc, P.unitStart, P.unitContacts, nm);
  P.numPosUnits = numPosUnits;
  // All singletons (spheres): the unit map is the identity -- the empty PosUnits, so the
  // sweeps and passes index contacts directly (no two-level indirection per contact).
  if (numPosUnits != nc)
    posUnits = PosUnits{Kokkos::subview(Kokkos::View<const int*, CpMem>(P.unitStart),
                                        Kokkos::pair<int, int>(0, numPosUnits + 1)),
                        Kokkos::subview(Kokkos::View<const int*, CpMem>(P.unitContacts),
                                        Kokkos::pair<int, int>(0, nc))};
  if (incrPosColor) {
    posDidFull = (P.posPrevContactCount <= 0);
    numPosColors = colorContactsIncremental(
        P.contacts, numPosUnits, P.numParticles, P.prevContactColors(), P.unitColor, P.contactKeys,
        P.colorScratch(), posLeftover, /*forceFull*/ posDidFull, cSleep, posUnits);
    if (!posDidFull && P.posLastFullColors > 0 && numPosColors > (P.posLastFullColors * 13) / 10) {
      numPosColors = colorContactsIncremental(
          P.contacts, numPosUnits, P.numParticles, P.prevContactColors(), P.unitColor,
          P.contactKeys, P.colorScratch(), posLeftover, /*forceFull*/ true, cSleep, posUnits);
      posDidFull = true;
    }
    if (posDidFull)
      P.posLastFullColors = numPosColors;
  } else {
    numPosColors = colorContacts(P.contacts, numPosUnits, P.numParticles, P.unitColor,
                                 P.colorScratch(), posLeftover, cSleep, posUnits);
  }
  // Position vertices are raw slots. demStep's periodic images are local copies of their body
  // (§WO-4 item 2): they join its fold group, which needs the per-slot degree even without hubs.
  const bool images = !Hooks::distributed && P.numParticles > P.numReal;
  if ((posLeftover > 0 || images) && numPosUnits > 0) {
    edgeA = Kokkos::View<int*, CpMem>("peclet::dem::copies_eA", numPosUnits);
    edgeB = Kokkos::View<int*, CpMem>("peclet::dem::copies_eB", numPosUnits);
    positionEdgeEnds(P.contacts, posUnits, numPosUnits,
                     Kokkos::View<const int*, CpMem>(P.unitColor), edgeA, edgeB);
    growCopyView(P.vertexDegree, static_cast<std::size_t>(P.numParticles),
                 "peclet::dem::vertexDegree");
    vertexDegree(edgeA, edgeB, numPosUnits, P.numParticles, P.vertexDegree);
    if (posLeftover > 0) {
      // Attempt failed: hub copies over the raw slots (§4.4), full recolour (the incremental
      // path falls back to this full path with copies).
      buildHubCopies(edgeA, edgeB, numPosUnits, P.numParticles, slotBase, P.vertexDegree, pcs);
      growCopySlots(P, slotBase, pcs.nCopies);
      const SlotOverride ovColor{pcs.slotA, pcs.slotB, {}, 1.0f};
      numPosColors =
          colorContacts(P.contacts, numPosUnits, P.numParticles, P.unitColor, P.colorScratch(),
                        posLeftover, cSleep, posUnits, ovColor, slotBase + pcs.nCopies);
      if (incrPosColor) {
        posDidFull = true;
        P.posLastFullColors = numPosColors;
      }
      if (posLeftover > 0)
        inv.note("position", Kokkos::View<const int*, CpMem>(P.unitColor), numPosUnits,
                 P.vertexDegree);
    }
    buildCopyGroups(P.realIndices, P.numParticles, P.numReal, P.vertexDegree,
                    images ? Kokkos::View<const float* [3], CpMem>(P.imageShift)
                           : Kokkos::View<const float* [3], CpMem>(),
                    pcs, /*identityBodies*/ Hooks::distributed);
  }
  // Every contact carries its unit's colour: the per-contact ledger commit below and the
  // diagnostics read it.
  expandUnitColors(posUnits, numPosUnits, Kokkos::View<const int*, CpMem>(P.unitColor),
                   P.contactColor);
  if (incrPosColor) {
    // Commit this substep's (contact key, colour) for next substep's warm gather.
    commitContactColor(Kokkos::View<const unsigned long long*, CpMem>(P.contactKeys),
                       Kokkos::View<const int*, CpMem>(P.contactColor), P.prevContactKeys,
                       P.prevContactColor, P.posCommitPerm, nc);
    P.posPrevContactCount = nc;
  }
  return numPosColors;
}

/// §12 S14: a stop vote's residual with the largest consensus correction since the previous vote
/// folded in (read, then zeroed) when the phase has copies (cons); res unchanged otherwise.
inline float withConsensus(Particles& P, float res, bool cons) {
  if (!cons)
    return res;
  const float c = readFloat(P.maxConsensus);
  Kokkos::deep_copy(P.maxConsensus, 0.0f);
  return std::max(res, c);
}

/// The overlap projection's loop context: what its iterations read that solvePositionPhase settles
/// before them -- the units and colour schedule, the stop tolerance and the phase's switches.
/// Host-side only: runOverlapProjection unpacks it into locals before any kernel, so no device
/// lambda names it.
struct PositionSolveContext {
  PosUnits posUnits;
  int numPosUnits = 0;
  ColorSchedule posSched;
  float posTol = 0.0f;
  float fusedOff = -1.0f;
  bool stopsOn = true;
  bool posCopiesOn = false;
  bool posCons = false;
};

/// The overlap projection's iterations to their adaptive stop (WO-12): the fused device loop
/// (CUDA, single-rank), CUDA-graph replay or host submission of one iteration (emitPosIter), or
/// mass-split Jacobi; the position syncs and the final owner->ghost refresh.
template <class Hooks, class EmitPosIter, class SyncPos>
inline void runOverlapProjection(Particles& P, int nc, const Hooks& hooks, CpExec& space,
                                 const PositionSolveContext& ctx, EmitPosIter&& emitPosIter,
                                 SyncPos&& syncPos, ColoringInvariant& inv) {
  const auto& posUnits = ctx.posUnits;
  const auto& numPosUnits = ctx.numPosUnits;
  const auto& posSched = ctx.posSched;
  const auto& posTol = ctx.posTol;
  const auto& fusedOff = ctx.fusedOff;
  const auto& stopsOn = ctx.stopsOn;
  const auto& posCopiesOn = ctx.posCopiesOn;
  const auto& posCons = ctx.posCons;
  // Device-side position loop (CUDA, single-rank): all overlap-projection iterations + the
  // adaptive stop in ONE kernel. Disabled while the phase has copies (the fold runs between
  // iterations on the host-driven path).
  bool posLoopDone = false;
  if constexpr (!Hooks::distributed) {
    if (P.velocityUseGS && !posCopiesOn && posSched.fused) {
      FusedLoopSpec spec{P.positionIterations, stopsOn ? posTol : fusedOff, true};
      if (P.iterCounters)  // diagnostics (§12 S12)
        spec.iters = demIterCountSlot(P, 1);
      Kokkos::deep_copy(space, P.maxOverlap, 0.0f);  // the largest violation over the device loop
      posLoopDone =
          solvePositionColoredGS(P.contacts, posUnits, numPosUnits, posSched, P.invMass, P.posPred,
                                 P.quatPred, P.quat, P.invInertia, P.maxOverlap, P.posLambdaContact,
                                 &spec, {}, P.posResidual, projectionOmega(P));
    }
  }
  bool graphPos = false;
  CudaIterGraph gPos;
  if (!posLoopDone && P.velocityUseGS) {
    PECLET_DEM_GRAPH_LOOP(graphPos, gPos, emitPosIter, P.graphCache[3])
  }
  P.splitStats.posItersUsed = posLoopDone ? demReadIterCount(P, 1) : 0;
  if (posCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  for (int it = 0; !posLoopDone && it < P.positionIterations; ++it) {
    ++P.splitStats.posItersUsed;
    if (P.velocityUseGS) {
      if (graphPos)
        gPos.launch(space);
      else
        emitPosIter();
      // Every active unit is coloured (§4.2): the count-averaged fallback is gone; the stop's
      // Allreduce carries the colouring-invariant vote if the velocity loop did not.
      const float posRes = inv.vote(hooks, withConsensus(P, readFloat(P.posResidual), posCons));
      // Adaptive stop (WO-12): end once no contact's projection moves it by more than posTol
      // (|d| w, retractions included). Fixed positionIterations is the cap. Distributed:
      // Allreduce-MAXed so all ranks break together.
      if (stopsOn && posRes < posTol)
        break;
    } else {
      // Mass-split Jacobi (see the velocity branch): count, global counts, solve, add.
      countPositionJacobi(P.contacts, nc, P.constraintCounts);
      hooks.syncContactCounts(P);
      solvePosition(P.contacts, nc, P.bodyState(), P.bodyPred(), P.bodyDelta(), P.maxOverlap, {}, 0,
                    /*massSplit=*/true);
      applyUpdates(P.numParticles, P.bodyPred(), P.bodyDelta(), /*averaged=*/false);
    }
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncPos();
    }
  }
  if constexpr (Hooks::distributed)
    syncPos();  // final owner->ghost refresh of the position phase
}

/// The position phase (docs/contact_solve_framework.md §4.4, §4.5, §13.3 step 9; WO-12): seed the
/// position-phase copies, run the accumulated overlap projection to its adaptive stop, and carry
/// the position-channel Coulomb bound to the next substep. Closes the solve's profiling region.
template <class Hooks>
inline void solvePositionPhase(Particles& P, int nc, int nm, const Hooks& hooks, CpExec& space,
                               PhaseCopies& pcs, int slotBase, bool rankM, bool usePGS,
                               const PosUnits posUnits, int numPosUnits,
                               const ColorSchedule& posSched, bool stopsOn, float fusedOff,
                               ColoringInvariant& inv) {
  // Position-phase copies (§4.4, §4.5; demStep's periodic images, §WO-4 item 2): seeded after the
  // predict (and, under MPI, the publish). An image is re-seeded to its body's predicted position
  // plus its generation shift, so its increments are relative to the body.
  const bool posCopiesOn = pcs.nGroups > 0;
  Kokkos::View<const float*, CpMem> invMassPos = P.invMass;
  Kokkos::View<const float* [3], CpMem> invInertiaPos = P.invInertia;
  SlotOverride posOv{};
  // Rank-level M in the position phase (§13.3 step 9): an exchanging rank on the GS paths (both
  // openings made k_pos). The solve views carry each raw slot's global k_pos (a hub copy its
  // base's); the local fold still divides by the local count a; the syncs are M in the halo.
  const bool posM = rankM && P.velocityUseGS;
  if (posM) {
    buildSolveViewsRankK(P, pcs, slotBase + (posCopiesOn ? pcs.nCopies : 0), P.invMass,
                         P.invInertia, Kokkos::View<const int*, CpMem>(P.kPos));
    invMassPos = P.invMassSolve;
    invInertiaPos = P.invInertiaSolve;
    if (posCopiesOn) {
      seedCopySlotState(P, pcs);
      markCopySeeds(pcs, P.posPred, {}, {}, {});
      if (pcs.nHubs > 0)
        posOv = SlotOverride{pcs.slotA, pcs.slotB, {}, 1.0f};
#if defined(PECLET_DEM_TEST_MUTANT) && PECLET_DEM_TEST_MUTANT == 7
      posOv = SlotOverride{pcs.slotA, pcs.slotB, P.splitSlot, 1.5f};  // G13 mutant 7
#endif
    }
  } else if (posCopiesOn) {
    buildSolveViews(P, pcs, slotBase + pcs.nCopies, P.invMass, P.invInertia);
    seedCopySlotState(P, pcs);
    markCopySeeds(pcs, P.posPred, {}, {}, {});
    invMassPos = P.invMassSolve;
    invInertiaPos = P.invInertiaSolve;
    // The slot overrides only: the overlap projection is never relaxed (§13.1).
    if (pcs.nHubs > 0)
      posOv = SlotOverride{pcs.slotA, pcs.slotB, {}, 1.0f};
#if defined(PECLET_DEM_TEST_MUTANT) && PECLET_DEM_TEST_MUTANT == 7
    posOv = SlotOverride{pcs.slotA, pcs.slotB, P.splitSlot, 1.5f};  // G13 mutant 7
#endif
  }
  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::pushRegion("dem::solve::pos");
  auto syncPos = [&] {
    if constexpr (Hooks::distributed) {
      hooks.syncPositions(P);
      if (posCopiesOn)
        markCopySeeds(pcs, P.posPred, {}, {}, {});
    }
  };

  // Overlap resolved once the deepest penetration falls below ~0.01% of a particle radius.
  const float posTol = projectionTolerance(P);
  {
    auto pc = Kokkos::subview(P.posLambdaContact, Kokkos::pair<int, int>(0, nc));
    Kokkos::deep_copy(pc, 0.0f);
  }

  // One position iteration (async residual zero + colored overlap sweep), graph-captured on
  // the single-GPU path like the velocity loops.
  // WO-12: the accumulated, retractable projection (§13.5) at omega = projectionOmega(P); the stop
  // reads the position change (posResidual), maxOverlap the largest violation seen.
  auto emitPosIter = [&] {
    Kokkos::deep_copy(space, P.maxOverlap, 0.0f);
    Kokkos::deep_copy(space, P.posResidual, 0.0f);
    solvePositionColoredGS(P.contacts, posUnits, numPosUnits, posSched, invMassPos, P.posPred,
                           P.quatPred, P.quat, invInertiaPos, P.maxOverlap, P.posLambdaContact,
                           nullptr, posOv, P.posResidual, projectionOmega(P));
    if (posCopiesOn)
      foldCopies(space, pcs, P.posPred, {}, {}, {}, P.maxConsensus);
  };
  // §12 S14: the position phase folds its consensus corrections (|dx| of a local fold or an M
  // sync, absolute like maxOverlap) into its stop vote, exactly as the velocity phase does.
  const bool posCons = posCopiesOn || posM;
  const PositionSolveContext posCtx{.posUnits = posUnits,
                                    .numPosUnits = numPosUnits,
                                    .posSched = posSched,
                                    .posTol = posTol,
                                    .fusedOff = fusedOff,
                                    .stopsOn = stopsOn,
                                    .posCopiesOn = posCopiesOn,
                                    .posCons = posCons};
  runOverlapProjection(P, nc, hooks, space, posCtx, emitPosIter, syncPos, inv);
  // Position-channel Coulomb-bound carry (PGS path): next substep's friction cone sees
  // mu * (velocity-impulse channel + this position-channel load). Without it a jostled bed's
  // bound under-counts the true normal force and stick leaks (measured: 99% sliding wall
  // contacts in the benchmark drum while the Hertz reference sticks).
  if (usePGS && nm > 0)
    commitPosImpulse(P.posLambdaContact, nc, P.contactSlot, P.manifolds, nm, P.pairKeys,
                     P.prevPairKeys, P.prevPairCount, P.dt, P.vn0, P.prevPosImpulse);
  Kokkos::Profiling::popRegion();
}

/// The velocity sweep's bodies: the masses `invMass`/`invInertia` (true masses or the solve
/// copies'), P's orientation, predicted velocities and velocity slots, the slot overrides `ov`.
inline VelocitySweepBodies velocitySweepBodies(Particles& P,
                                               Kokkos::View<const float*, CpMem> invMass,
                                               Kokkos::View<const float* [3], CpMem> invInertia,
                                               SlotOverride ov = {}) {
  return VelocitySweepBodies{.invMass = invMass,
                             .invInertia = invInertia,
                             .quat = P.quat,
                             .velPred = P.velPred,
                             .angVelPred = P.angVelPred,
                             .realIdx = P.realIndices,
                             .ov = ov};
}

/// The solve's Poisson views: the banks and the orphan accounts when the model is on, else empty.
inline PoissonBankViews poissonBankViews(Particles& P, bool on) {
  return PoissonBankViews{.bank = on ? P.restBank : Kokkos::View<float*, CpMem>(),
                          .rel = on ? P.restRel : Kokkos::View<float*, CpMem>(),
                          .vPeak = on ? Kokkos::View<const float*, CpMem>(P.restVPeak)
                                      : Kokkos::View<const float*, CpMem>(),
                          .orphan = on ? P.bodyOrphan : Kokkos::View<float*, CpMem>(),
                          .orphanPeak = on ? P.bodyOrphanVPeak : Kokkos::View<float*, CpMem>()};
}

/// The velocity phase's solve context: everything the velocity-phase loops read that
/// demSolveContacts settles before them -- the colour schedule, the solve views and slot override
/// (true masses, mass-split copies or rank-level M), the Poisson restitution views, gravity, the
/// rank-level X gate and the phase's switches. Built once the warm start and the copies' solve
/// views are in place; the loops never reassign a member. Host-side only: the helpers unpack it
/// into locals before any kernel, so no device lambda names it.
struct VelocitySolveContext {
  ColorSchedule velSched;
  int numColors = 0;
  Kokkos::View<const int*, CpMem> velPermC;
  const FusedSweepCtx* velFusedP = nullptr;
  Kokkos::View<const float*, CpMem> invMassVel;
  Kokkos::View<const float* [3], CpMem> invInertiaVel;
  SlotOverride velOv;
  // Event-level (Poisson) restitution views (empty when off).
  PoissonBankViews poissonViews;
  RankK rk;
  F3 gHat{0, 0, 0};
  float gMagP = 0.0f;
  int nmVisible = 0;
  bool usePGS = false;
  bool poisson = false;
  bool legacyFriction = false;
  bool sleepOn = false;
  bool wantFused = false;
  bool xOn = false;
  bool velCopiesOn = false;
  bool velM = false;
  bool velCons = false;
  bool stopsOn = true;
  float fusedOff = -1.0f;
};

/// The g = 0 one-shot's refined contact points (contact_point.hpp): every grid-SDF manifold of the
/// solved range [0, nm) against the predicted pose the narrow phase detected with. Resets and
/// fills the split_stats counters of this substep.
inline void refineOneShotContactPoints(Particles& P, int nc, int nm) {
  if (P.contactPointCounts.data() == nullptr)
    P.contactPointCounts = Kokkos::View<int[2], CpMem>("peclet::dem::contactPointCounts");
  if (static_cast<int>(P.manifoldSeeds.extent(0)) < nm)  // grow-only, 1.5x slack
    P.manifoldSeeds = Kokkos::View<ManifoldSeed*, CpMem>(
        Kokkos::view_alloc("peclet::dem::manifoldSeeds", Kokkos::WithoutInitializing),
        static_cast<std::size_t>(nm) + nm / 2 + 64);
  refineManifoldContactPoints(ContactSlots{P.contacts, P.contactSlot, nc}, P.manifolds, nm,
                              ContactPointScene{.pos = P.posPred,
                                                .quat = P.quatPred,
                                                .shapes = P.contactShapes(),
                                                .sdfGrid = P.sdfGrid,
                                                .planes = P.planes,
                                                .numPlanes = P.numPlanes,
                                                .walls = P.walls,
                                                .wallGrid = P.wallGrid},
                              ContactPointScratch{P.manifoldSeeds, P.contactPointCounts});
}

/// The velocity-phase copies' fold, run in every iteration after the sweep (none without copies).
inline void foldVelocityCopies(CpExec& space, Particles& P, const VelocitySolveContext& ctx) {
  if (ctx.velCopiesOn)
    foldCopies(space, P.velCopies, P.velPred, P.angVelPred, ctx.poissonViews.orphan,
               ctx.poissonViews.orphanPeak, P.maxConsensus);
}

/// A rank sync inside the velocity phase: orphan accounts back to balances, the raw reverse +
/// forward, then the copies' seeds re-marked from the reconciled bases.
/// Under rank-level M (velM) the sync itself is M (the halo's weighted apply; the bases hold
/// their shares, so no unfold first) and the copies re-seed from their bases' shares.
template <class Hooks>
inline void syncVelocityPhase(Particles& P, const Hooks& hooks, const VelocitySolveContext& ctx) {
  if constexpr (Hooks::distributed) {
    if (ctx.velM) {
      hooks.syncVelocities(P);
      if (ctx.velCopiesOn)
        markCopySeeds(P.velCopies, P.velPred, P.angVelPred, ctx.poissonViews.orphan,
                      ctx.poissonViews.orphanPeak, /*shareFromBase*/ true);
      return;
    }
    if (ctx.velCopiesOn)
      unfoldOrphan(P.velCopies, ctx.poissonViews.orphan);
    hooks.syncVelocities(P);
    if (ctx.velCopiesOn)
      markCopySeeds(P.velCopies, P.velPred, P.angVelPred, ctx.poissonViews.orphan,
                    ctx.poissonViews.orphanPeak);
  }
}

/// The main velocity phase's device-side iteration loop (CUDA, single-rank PGS with a fused
/// schedule and no copies): the whole adaptive loop as ONE kernel. Returns whether it ran; when
/// it did not, solveVelocityPhase iterates on the host.
template <class Hooks>
inline bool launchFusedVelocityLoop(Particles& P, int nm, float vRest,
                                    const VelocitySolveContext& ctx) {
  const auto& velSched = ctx.velSched;
  const auto& velFusedP = ctx.velFusedP;
  const auto& usePGS = ctx.usePGS;
  const auto& velCopiesOn = ctx.velCopiesOn;
  const auto& stopsOn = ctx.stopsOn;
  const auto& fusedOff = ctx.fusedOff;
  bool velLoopDone = false;
  if constexpr (!Hooks::distributed) {
    if (usePGS && P.velocityUseGS && !velCopiesOn && velFusedP) {
      FusedLoopSpec spec{P.velocityIterations, stopsOn ? 0.02f * vRest : fusedOff, false};
      if (P.iterCounters)  // diagnostics (§12 S12): the loop writes its count on the device
        spec.iters = demIterCountSlot(P, 0);
      velLoopDone = solveVelocityPGS(
          makePGSManifoldSweep(
              P.manifolds, velocitySweepBodies(P, P.invMass, P.invInertia), P.growthRate,
              P.restitutionNormal, vRest, P.maxApproach, {}, P.lambdaAcc, P.vn0,
              Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
              P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
              ctx.poissonViews, P.allowedApproach),
          nm, velSched, &spec);
    }
  }
  return velLoopDone;
}

/// Whether any contact of the g = 0 one-shot can rub: the global material, a wall or a material
/// pair.
inline bool impulseFrictionOn(const Particles& P) {
  return P.frictionDynamic > 0.0f || P.wallFrictionMax > 0.0f || P.pairFrictionMax > 0.0f;
}

/// One iteration of the g = 0 one-shot coloured GS velocity solve (velocityUseGS on, PGS off): the
/// residual zero, the rank-level X gate for sync interval `it`, the coloured sweep with the
/// friction of each impulse that fires, the copy fold.
inline void oneShotVelocityIteration(Particles& P, int nm, int it, float vRest, CpExec& space,
                                     const VelocitySolveContext& ctx) {
  const auto& numColors = ctx.numColors;
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& rk = ctx.rk;
  const auto& xOn = ctx.xOn;
  Kokkos::deep_copy(space, P.maxApproach, 0.0f);
  // Rank-level X (§1.4, WO-6): in sync interval t a contact fires only if this rank holds
  // every rank-split endpoint; a non-firing contact still records its approach for the stop.
  XGateSpec xGate;  // evaluated inline in the sweep (no separate pass)
  if (xOn) {
    const long long t = P.solveEpoch + it / rk.syncInterval;
    xGate = XGateSpec{Kokkos::View<const unsigned long long*, CpMem>(P.velMask), rk.color,
                      rk.numColors, t};
    if (P.iterCounters) {  // diagnostics only: the explicit gate pass, to count the unfired
      computeXGate(P.manifolds, nm, P.realIndices,
                   Kokkos::View<const unsigned long long*, CpMem>(P.velMask), P.xGate, rk.color,
                   rk.numColors, t);
      P.splitStats.unfiredSplitContacts += countUnfired(P.xGate, nm);
    }
  }
  const auto sweep = [&](const auto& friction) {
    solveVelocityColoredGS(ColoredManifolds{.manifolds = P.manifolds,
                                            .numManifolds = nm,
                                            .mColor = P.manifoldColor,
                                            .numColors = numColors},
                           velocitySweepBodies(P, invMassVel, invInertiaVel, velOv), P.growthRate,
                           P.restitutionNormal, vRest, P.maxApproach, xGate, {}, friction);
  };
  if (impulseFrictionOn(P))
    sweep(ImpulseFriction{
        .velPred = P.velPred, .angVelPred = P.angVelPred, .frictionDynamic = P.frictionDynamic});
  else
    sweep(NoImpulseFriction{});
  foldVelocityCopies(space, P, ctx);
}

/// Mass-split Jacobi (velocityUseGS off, a global setting; docs/contact_solve_framework.md
/// §3.1): every manifold is its own copy. Count first, make the counts global (every copy of
/// a body must see the serial count), solve each manifold against copies of mass m / n with
/// true-mass deltas, and add them with factor 1 -- conservative at every iterate.
template <class Hooks>
inline void massSplitVelocityIteration(Particles& P, int nm, const Hooks& hooks, float vRest) {
  countVelocityJacobi(P.manifolds, nm, P.realIndices, P.constraintCounts,
                      /*dedupTwins*/ !Hooks::distributed);
  hooks.syncContactCounts(P);
  solveVelocity(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.growthRate,
                P.restitutionNormal, vRest, P.deltaVel, P.deltaAngVel, P.constraintCounts, {}, 0,
                {}, /*massSplit=*/true,
                /*dedupTwins*/ !Hooks::distributed);
  applyVelocityDeltasAveraged(P.numParticles, P.velPred, P.angVelPred, P.deltaVel, P.deltaAngVel,
                              P.constraintCounts, /*averaged=*/false);
}

/// The main velocity phase (docs/contact_solve_framework.md §4.4, §4.5, §13.3): the warm-started
/// PGS iterations (|g| > 0; fused device loop, CUDA-graph replay or host submission), the g = 0
/// one-shot coloured GS with rank-level X, or mass-split Jacobi, each to its adaptive stop, and the
/// final owner->ghost refresh. Closes the "dem::solve::prep" profiling region and opens
/// "dem::solve::vel".
template <class Hooks>
inline void solveVelocityPhase(Particles& P, int nc, int nm, const Hooks& hooks, CpExec& space,
                               const VelocitySolveContext& ctx, ColoringInvariant& inv) {
  const auto& velSched = ctx.velSched;
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& gMagP = ctx.gMagP;
  const auto& usePGS = ctx.usePGS;
  const auto& legacyFriction = ctx.legacyFriction;
  const auto& velCons = ctx.velCons;
  const auto& stopsOn = ctx.stopsOn;
  // Restitution threshold ~ the speed one substep of free fall gains: below it a contact is
  // RESTING and bounces with e=0 (see solveVelocity — dense-pile energy-bomb guard).
  const float vRest = 2.0f * P.dt * gMagP;
  // One PGS velocity iteration (async residual zero + full colour sweep). Captured as a CUDA
  // graph and replayed per iteration on the single-GPU path: the step is host-submission-bound
  // (measured 3,300 launches / ~11 ms per step at 25k), and replay collapses each iteration's
  // launch storm into one. The residual readback between replays is unchanged, so the adaptive
  // stop — and the physics — are bit-identical to the submission path.
  auto emitVelIter = [&] {
    Kokkos::deep_copy(space, P.maxApproach, 0.0f);
    solveVelocityPGS(
        makePGSManifoldSweep(
            P.manifolds, velocitySweepBodies(P, invMassVel, invInertiaVel, velOv), P.growthRate,
            P.restitutionNormal, vRest, P.maxApproach, {}, P.lambdaAcc, P.vn0,
            Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
            P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
            ctx.poissonViews, P.allowedApproach),
        nm, velSched);
    foldVelocityCopies(space, P, ctx);
  };
  // Device-side iteration loop (CUDA, single-rank): the whole adaptive velocity loop as ONE
  // kernel — same sweeps, same residual, same stop; the per-iteration readback and the graph
  // capture disappear. The final residual stays in P.maxApproach for the stabilization trigger.
  const bool velLoopDone = launchFusedVelocityLoop<Hooks>(P, nm, vRest, ctx);
  bool graphVel = false;
  CudaIterGraph gVel;
  if (!velLoopDone && usePGS && P.velocityUseGS) {
    PECLET_DEM_GRAPH_LOOP(graphVel, gVel, emitVelIter, P.graphCache[0])
  }
  P.splitStats.velItersUsed = velLoopDone ? demReadIterCount(P, 0) : 0;
  if (velCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::pushRegion("dem::solve::vel");
  for (int it = 0; !velLoopDone && it < P.velocityIterations; ++it) {
    ++P.splitStats.velItersUsed;
    if (legacyFriction)
      accumulateNormalImpulse(P.contacts, nc, P.bodyState(), P.bodyPred(), P.realIndices,
                              P.growthRate,
                              /*dedupTwins*/ !Hooks::distributed);
    if (P.velocityUseGS) {
      if (usePGS) {
        if (graphVel)
          gVel.launch(space);
        else
          emitVelIter();
      } else {
        oneShotVelocityIteration(P, nm, it, vRest, space, ctx);
      }
      // Every active manifold is coloured (§4.2): the count-averaged fallback is gone. The stop's
      // Allreduce carries the colouring-invariant vote (inv.vote; no extra message).
      const float velRes = inv.vote(hooks, withConsensus(P, readFloat(P.maxApproach), velCons));
      // Adaptive stop. One-shot GS: end once no pair approaches above the resting threshold. PGS:
      // maxApproach records the largest APPLIED correction, and meaningful increments are ~g dt
      // (they propagate a chain one link per sweep), so the tolerance must sit well below vRest or
      // the stop starves deep-chain convergence permanently (measured: a 113-layer pile plateaued
      // at vz ~ -5 with the vRest stop). Once the warm-started network is converged the first
      // sweep's correction is ~0 and the loop still exits immediately. Distributed: the residual
      // is Allreduce-MAXed so every rank takes the same break (collective-refresh consistency).
      if (stopsOn && velRes <= (usePGS ? 0.02f * vRest : vRest))
        break;
    } else {
      // Mass-split Jacobi (velocityUseGS off, a global setting; §3.1).
      massSplitVelocityIteration(P, nm, hooks, vRest);
    }
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncVelocityPhase(P, hooks, ctx);
    }
  }
  if constexpr (Hooks::distributed)
    syncVelocityPhase(P, hooks, ctx);  // final owner->ghost refresh of the main velocity phase
}

/// The ONE-SIDED grounded stabilization pass (stabilization mode 1, the default): held-lower-side
/// impulses, to the adaptive stop at vRestS.
template <class Hooks>
inline void stabilizeOneSided(Particles& P, int nm, const Hooks& hooks, CpExec& space,
                              const VelocitySolveContext& ctx, const float vRestS) {
  const auto& velSched = ctx.velSched;
  const auto& velFusedP = ctx.velFusedP;
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& gHat = ctx.gHat;
  const auto& gMagP = ctx.gMagP;
  const auto& velCopiesOn = ctx.velCopiesOn;
  const auto& velCons = ctx.velCons;
  const auto& stopsOn = ctx.stopsOn;
  const auto& fusedOff = ctx.fusedOff;
  computeSideFlags(
      P.manifolds, nm, P.realIndices,
      ShockPropagation{.persistent = P.manifoldPersistent,
                       .posPred = P.posPred,
                       .gHat = gHat,
                       .grounded = P.groundedLevel,
                       .asleep = ctx.sleepOn ? Kokkos::View<const unsigned char*, CpMem>(P.asleep)
                                             : Kokkos::View<const unsigned char*, CpMem>()},
      P.velPred, 8.0f * P.dt * gMagP, P.sideFlags, P.vn0, 8.0f * P.dt * gMagP,
      /*dedupTwins*/ !Hooks::distributed);
  // Arrest budget: 2x the main budget -- the pass must out-pace a violent collapse, and it
  // only ever runs when the residual says one is happening (adaptive stop ends it early).
  auto emitOsIter = [&] {
    Kokkos::deep_copy(space, P.maxApproach, 0.0f);
    solveVelocityPGS(
        makePGSManifoldSweep(
            P.manifolds, velocitySweepBodies(P, invMassVel, invInertiaVel, velOv), P.growthRate,
            P.restitutionNormal, vRestS, P.maxApproach, {}, P.lambdaAcc, P.vn0,
            Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
            P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
            ctx.poissonViews, P.allowedApproach),
        nm, velSched);
    foldVelocityCopies(space, P, ctx);
  };
  bool osLoopDone = false;
  if constexpr (!Hooks::distributed) {
    if (!velCopiesOn && velFusedP) {
      const FusedLoopSpec spec{2 * P.velocityIterations, stopsOn ? vRestS : fusedOff, false};
      osLoopDone = solveVelocityPGS(
          makePGSManifoldSweep(
              P.manifolds, velocitySweepBodies(P, P.invMass, P.invInertia), P.growthRate,
              P.restitutionNormal, vRestS, P.maxApproach, {}, P.lambdaAcc, P.vn0,
              Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
              P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
              ctx.poissonViews, P.allowedApproach),
          nm, velSched, &spec);
    }
  }
  bool graphOs = false;
  CudaIterGraph gOs;
  if (!osLoopDone) {
    PECLET_DEM_GRAPH_LOOP(graphOs, gOs, emitOsIter, P.graphCache[1])
  }
  if (velCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  for (int it = 0; !osLoopDone && it < 2 * P.velocityIterations; ++it) {
    if (graphOs)
      gOs.launch(space);
    else
      emitOsIter();
    const float osRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproach), velCons));
    if (stopsOn && osRes <= vRestS)
      break;
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncVelocityPhase(P, hooks, ctx);
    }
  }
}

/// The MULTILEVEL (GraphMG) stabilization pass (stabilization mode 2): fine sweeps plus a coarse
/// cycle over rigid aggregates of the quasi-static contact graph, to the adaptive stop.
/// The coarse vertices' inverse masses for the multilevel pass (P.invMass, or the rank-level-M
/// fraction when velM).
inline Kokkos::View<const float*, CpMem> coarseVertexInvMass(Particles& P, int nBodies, bool velM) {
  // Coarse vertex masses (docs/contact_solve_framework.md §13.2): after the fold the a(q)
  // active local copies of vertex q move together, so the coarse problem sees ONE vertex of
  // mass a m / k -- invMassCoarse = invMass k / a. On a single rank (and for WO-4's interim
  // rank-local hubs) a = k at every vertex, so invMassCoarse is P.invMass itself: the true
  // mass at a folded hub, not the solve view's m / k (which gained (1 - 1/s) m dV per
  // coarse cycle at a hub that aggregates).
  // Under rank-level M a rank-split vertex has a < k: invMassCoarse = invMass k / max(1, a).
#if defined(PECLET_DEM_TEST_MUTANT) && PECLET_DEM_TEST_MUTANT == 6
  Kokkos::View<const float*, CpMem> invMassCoarse = P.invMassSolve;  // G13 mutant 6
#else
  Kokkos::View<const float*, CpMem> invMassCoarse = P.invMass;
#endif
  if (velM) {
    growCopyView(P.invMassCoarse, static_cast<std::size_t>(nBodies), "peclet::dem::invMassCoarse");
    buildInvMassCoarse(P.invMass, Kokkos::View<const int*, CpMem>(P.kVel),
                       Kokkos::View<const int*, CpMem>(P.aVel), nBodies, P.invMassCoarse);
    invMassCoarse = P.invMassCoarse;
  }
  return invMassCoarse;
}

/// The coarse vertices' inverse inertias for the multilevel pass (the same fraction).
inline Kokkos::View<const float* [3], CpMem> coarseVertexInvInertia(Particles& P, int nBodies,
                                                                    bool velM) {
  // The coarse vertex's inverse inertia is the same fraction
  // (docs/contact_physics_followups.md §2.5): P.invInertia itself wherever invMassCoarse is
  // P.invMass.
  Kokkos::View<const float* [3], CpMem> invInertiaCoarse = P.invInertia;
  if (velM) {
    growCopyView(P.invInertiaCoarse, static_cast<std::size_t>(nBodies),
                 "peclet::dem::invInertiaCoarse");
    buildInvInertiaCoarse(P.invInertia, Kokkos::View<const int*, CpMem>(P.kVel),
                          Kokkos::View<const int*, CpMem>(P.aVel), nBodies, P.invInertiaCoarse);
    invInertiaCoarse = P.invInertiaCoarse;
  }
  return invInertiaCoarse;
}

/// The multilevel pass's rigid-aggregate pools and coarse accumulator, sized for nBodies.
inline void allocateMultilevelPools(Particles& P, int nBodies) {
  // Rigid-aggregate pools (§2.3), allocated on the first multilevel pass only.
  if (P.mlInvIG.extent(0) != P.mlInvMassG.extent(0)) {
    const std::size_t ng = P.mlInvMassG.extent(0);
    const auto wi = Kokkos::WithoutInitializing;
    P.mlOriginG = Kokkos::View<float* [3], CpMem>(Kokkos::view_alloc(wi, "mlOriginG"), ng);
    P.mlComOffG = Kokkos::View<float* [3], CpMem>(Kokkos::view_alloc(wi, "mlComOffG"), ng);
    P.mlAngG = Kokkos::View<float* [3], CpMem>(Kokkos::view_alloc(wi, "mlAngG"), ng);
    P.mlAngG0 = Kokkos::View<float* [3], CpMem>(Kokkos::view_alloc(wi, "mlAngG0"), ng);
    P.mlInvIG = Kokkos::View<float* [6], CpMem>(Kokkos::view_alloc(wi, "mlInvIG"), ng);
  }
  growCopyView(P.mlAccD, static_cast<std::size_t>(nBodies), "peclet::dem::mlAccD");
}

/// The multilevel hierarchy's diagnostics: the debug-build inactive-vertex check, the hub
/// aggregation count and the last hierarchy's shape (P.mlLast).
inline void recordMultilevelHierarchy(Particles& P, int nm, int nBodies, const ContactHierarchy& H,
                                      const MlScratch& S, bool velM, bool velCopiesOn) {
  P.mlLast.numLevels = H.numLevels;
#ifndef NDEBUG
  // Debug build (§13.5 WO-5 item 4): no multi-member coarse group holds an inactive vertex.
  if (velM && H.numLevels > 0 &&
      countInactiveAggregated(Kokkos::View<const int*, CpMem>(S.parent), H.parentOff[0], nBodies,
                              H.numGroups[0], Kokkos::View<const int*, CpMem>(P.aVel)) > 0)
    throw std::logic_error("rank-level M: a coarse group holds a vertex with a = 0");
#endif
  if (H.numLevels > 0 && (velCopiesOn || velM))  // §13.2's positive control (diagnostic)
    P.splitStats.mlHubAggregated =
        std::max(P.splitStats.mlHubAggregated,
                 countSplitAggregated(Kokkos::View<const int*, CpMem>(S.parent), H.parentOff[0],
                                      nBodies, H.numGroups[0],
                                      Kokkos::View<const unsigned char*, CpMem>(P.splitSlot)));
  P.mlLast.numManifolds = nm;
  P.mlLast.numBodies = nBodies;
  P.mlLast.parentOff = H.parentOff;
  P.mlLast.numGroups = H.numGroups;
}

#ifdef KOKKOS_ENABLE_CUDA
/// The multilevel pass as ONE device loop (CUDA, single-rank): fine sweep + coarse cycle +
/// adaptive stop, all iterations in one kernel (see demFusedMlLoopK). Returns whether it ran.
template <class Hooks>
inline bool launchFusedMultilevelLoop(Particles& P, int nm, CpExec& space,
                                      const VelocitySolveContext& ctx, const float vRestS,
                                      const ContactHierarchy& H, MlScratch& S,
                                      const MlBodyViews& mlBody, const MlFusedCtx* mlFusedP) {
  const auto& velSched = ctx.velSched;
  const auto& numColors = ctx.numColors;
  const auto& velPermC = ctx.velPermC;
  const auto& velFusedP = ctx.velFusedP;
  const auto& relV = ctx.poissonViews.rel;
  const auto& velCopiesOn = ctx.velCopiesOn;
  const auto& stopsOn = ctx.stopsOn;
  const auto& fusedOff = ctx.fusedOff;
  bool mlLoopDone = false;
  if constexpr (!Hooks::distributed) {
    if (!velCopiesOn && velFusedP) {
      if (H.numLevels > 0 && mlFusedP) {
        const PGSManifoldSweep fStab = makePGSManifoldSweep(
            P.manifolds, velocitySweepBodies(P, P.invMass, P.invInertia), P.growthRate,
            P.restitutionNormal, vRestS, P.maxApproach, P.maxApproachQS, P.lambdaAcc, P.vn0,
            Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
            P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
            ctx.poissonViews, P.allowedApproach);
        mlLoopDone = demLaunchFusedMlLoop(
            space, fStab, velPermC, *velFusedP, numColors,
            MlManifoldViews{P.manifolds, P.realIndices, P.lambdaAcc, P.maxApproachQS,
                            Kokkos::View<const float*, CpMem>(relV)},
            Kokkos::View<const float*, CpMem>(P.invMass), P.velPred, S,
            Kokkos::View<const int*, CpMem>(P.mlBucketPerm), *mlFusedP, 2 * P.velocityIterations,
            stopsOn ? vRestS : fusedOff, mlBody);
      } else if (H.numLevels == 0) {
        // aggregation found nothing: the loop is plain fine sweeps on the QS residual
        const FusedLoopSpec spec{2 * P.velocityIterations, stopsOn ? vRestS : fusedOff, false};
        mlLoopDone = solveVelocityPGS(
            makePGSManifoldSweep(P.manifolds, velocitySweepBodies(P, P.invMass, P.invInertia),
                                 P.growthRate, P.restitutionNormal, vRestS, P.maxApproach,
                                 P.maxApproachQS, P.lambdaAcc, P.vn0,
                                 Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT,
                                 P.frictionDynamic, P.vt0, P.restitutionTangent,
                                 Kokkos::View<const float*, CpMem>(P.posImpulse), ctx.poissonViews,
                                 P.allowedApproach),
            nm, velSched, &spec);
      }
    }
  }
  return mlLoopDone;
}
#endif

template <class Hooks>
inline void stabilizeMultilevel(Particles& P, int nm, int nBodies, const Hooks& hooks,
                                CpExec& space, const VelocitySolveContext& ctx,
                                const float vRestS) {
  PhaseCopies& vcs = P.velCopies;
  const auto& velSched = ctx.velSched;
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& relV = ctx.poissonViews.rel;
  const auto& gHat = ctx.gHat;
  const auto& gMagP = ctx.gMagP;
  const auto& sleepOn = ctx.sleepOn;
  const auto& wantFused = ctx.wantFused;
  const auto& velCopiesOn = ctx.velCopiesOn;
  const auto& velM = ctx.velM;
  const auto& velCons = ctx.velCons;
  const auto& stopsOn = ctx.stopsOn;
  // MULTILEVEL (GraphMG) pass: never deletes momentum, only accelerates its transport.
  // Greedy pairwise aggregation over the quasi-static contact graph builds super-bodies
  // (summed mass, momentum-weighted velocity); the fine manifolds crossing aggregate
  // boundaries are re-solved with the AGGREGATE masses -- the supported chain's genuinely
  // huge inertia plays the role the held lower side faked, so a wall contact drains a
  // whole column's momentum in one coarse impulse while every impulse stays symmetric.
  // Ballistic pairs (|vn0| > qsThr |Nsum|) never aggregate: an impactor keeps its fine-level,
  // momentum-conserving physics and its rebound. Coarse lambda shares the fine
  // accumulator, so crossing impulses enter the ledger; impulses internal to an aggregate
  // do not (R-A4), and the next warm start is an initial guess, not a consistent state. See
  // solver_multilevel.hpp. Distributed:
  // the hierarchy is built rank-locally over owned + ghost bodies (aggregates never cross
  // a rank boundary beyond the ghost band; the syncEvery refresh reconciles).
  const float qsThr = 8.0f * P.dt * gMagP;
  // Eligibility gates (mldetail::kGate*): slip keeps the pass off sustained shear (silo
  // bulk) without starving a crushing bed's aggregation. (The env A/B over the mask was
  // retired in 1.0.0; the measured-best mask is the only one that ships.)
  constexpr int mlGates = mldetail::kGateSlip;
  Kokkos::View<const float*, CpMem> invMassCoarse = coarseVertexInvMass(P, nBodies, velM);
  Kokkos::View<const float* [3], CpMem> invInertiaCoarse = coarseVertexInvInertia(P, nBodies, velM);
  allocateMultilevelPools(P, nBodies);
  MlScratch S{P.mlColorPacked, P.mlParent,  P.mlInvMassG, P.mlVelG, P.mlVelG0, P.mlMassG, P.mlGrp,
              P.mlMate,        P.mlOriginG, P.mlComOffG,  P.mlAngG, P.mlAngG0, P.mlInvIG, P.mlAccD};
  const MlBodyViews mlBody{Kokkos::View<const float* [3], CpMem>(P.posPred), P.angVelPred,
                           Kokkos::View<const float* [4], CpMem>(P.quat), invInertiaCoarse};
  const MlEligibility mlElig{P.manifolds,
                             nm,
                             Kokkos::View<const int*, CpMem>(P.manifoldColor),
                             Kokkos::View<const float*, CpMem>(P.vn0),
                             Kokkos::View<const float* [3], CpMem>(P.vt0),
                             Kokkos::View<const unsigned char*, CpMem>(P.manifoldPersistent),
                             P.posPred,
                             gHat,
                             qsThr,
                             mlGates};
  const ContactHierarchy H =
      buildContactHierarchy(mlElig, P.realIndices, invMassCoarse, nBodies, S, P.colorScratch(),
                            /*excludeImmovable*/ sleepOn,
                            sleepOn ? Kokkos::View<const unsigned char*, CpMem>(P.asleep)
                                    : Kokkos::View<const unsigned char*, CpMem>(),
                            mlBody);
  recordMultilevelHierarchy(P, nm, nBodies, H, S, velM, velCopiesOn);
  // Dense per-(level, colour) buckets, built once per hierarchy (see solver_multilevel.hpp).
  std::vector<std::vector<int>> mlOffs;
  if (H.numLevels > 0) {
    if (static_cast<int>(P.mlBucketPerm.extent(0)) < H.numLevels * nm)
      Kokkos::realloc(Kokkos::WithoutInitializing, P.mlBucketPerm, H.numLevels * nm);
    buildCoarseBuckets(H, S, nm, P.levelKey, P.mlBucketPerm, P.bucketCursor, mlOffs);
  }
  // Fused coarse cycle (CUDA): the whole per-iteration coarse leg as ONE kernel.
  const MlFusedCtx mlFused = (H.numLevels > 0 && wantFused)
                                 ? demMakeMlFusedCtx(space, H, mlOffs, nm, nBodies,
                                                     /*coarseSweeps*/ 2, P.mlOffsDev, P.fusedBar)
                                 : MlFusedCtx{};
  const MlFusedCtx* mlFusedP = mlFused.maxWork > 0 ? &mlFused : nullptr;
  // The loop's stop criterion is the QUASI-STATIC residual (fine corrections on contacts
  // with |vn0| <= 4 vRest, plus every coarse correction): the fine sweep's full residual
  // is dominated by ballistic contacts in flowing scenes (a discharging silo never gets
  // below vRest there), and gating on it burns the full budget of extra fine sweeps every
  // substep -- an over-convergence brake on discharge (the escalate effect, measured -7%).
  // The pass exists to converge the quasi-static network; once that is done, it is done.
  // One stabilization iteration (async QS-residual zero + fine sweep + coarse cycle),
  // graph-captured on the single-GPU path — this loop is THE launch storm (up to 16
  // iterations x [colour sweeps + per-(level, colour) coarse kernels] per substep).
  // With hub copies (§4.4): fold between the fine sweep and the coarse cycle (the coarse
  // leg reads the bases, [0, nBodies)), and re-seed the copies from the bases after it.
  auto emitMlIter = [&] {
    Kokkos::deep_copy(space, P.maxApproachQS, 0.0f);
    solveVelocityPGS(
        makePGSManifoldSweep(
            P.manifolds, velocitySweepBodies(P, invMassVel, invInertiaVel, velOv), P.growthRate,
            P.restitutionNormal, vRestS, P.maxApproach, P.maxApproachQS, P.lambdaAcc, P.vn0,
            Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
            P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
            ctx.poissonViews, P.allowedApproach),
        nm, velSched);
    foldVelocityCopies(space, P, ctx);
    if (H.numLevels > 0) {
      multilevelCoarseCycle(
          MlManifoldViews{P.manifolds, P.realIndices, P.lambdaAcc, P.maxApproachQS,
                          Kokkos::View<const float*, CpMem>(relV)},
          nm, invMassCoarse, P.velPred, nBodies, H, S,
          /*coarseSweeps*/ 2, mlBody, &mlOffs, Kokkos::View<const int*, CpMem>(P.mlBucketPerm),
          mlFusedP);
      if (velCopiesOn)
        reseedCopies(space, vcs, P.velPred, P.angVelPred);
    }
  };
  // Device-side stabilization loop (CUDA, single-rank): fine sweep + coarse cycle +
  // adaptive stop, all iterations in ONE kernel (see demFusedMlLoopK).
  bool mlLoopDone = false;
#ifdef KOKKOS_ENABLE_CUDA
  mlLoopDone = launchFusedMultilevelLoop<Hooks>(P, nm, space, ctx, vRestS, H, S, mlBody, mlFusedP);
#endif
  bool graphMl = false;
  CudaIterGraph gMl;
  if (!mlLoopDone) {
    PECLET_DEM_GRAPH_LOOP(graphMl, gMl, emitMlIter, P.graphCache[2])
  }
  if (velCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  for (int it = 0; !mlLoopDone && it < 2 * P.velocityIterations; ++it) {
    if (graphMl)
      gMl.launch(space);
    else
      emitMlIter();
    const float mlRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproachQS), velCons));
    if (stopsOn && mlRes <= vRestS)
      break;
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncVelocityPhase(P, hooks, ctx);
    }
  }
}

/// The ORDERED stabilization pass (stabilization mode 4, measurement mode): level-ordered
/// symmetric sweeps, to the adaptive stop.
template <class Hooks>
inline void stabilizeOrdered(Particles& P, int nm, int nBodies, const Hooks& hooks, CpExec& space,
                             const VelocitySolveContext& ctx, const float vRestS) {
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& bankV = ctx.poissonViews.bank;
  const auto& relV = ctx.poissonViews.rel;
  const auto& vpkC = ctx.poissonViews.vPeak;
  const auto& orphV = ctx.poissonViews.orphan;
  const Kokkos::View<const float*, CpMem> orphPk = ctx.poissonViews.orphanPeak;
  const auto& gHat = ctx.gHat;
  const auto& nmVisible = ctx.nmVisible;
  const auto& velCons = ctx.velCons;
  const auto& stopsOn = ctx.stopsOn;
  // ORDERED (level-ordered symmetric sweeps; measurement mode): fresh height-from-floor
  // BFS levels order the manifolds bottom-up + top-down. Fully symmetric, but a pairwise
  // inelastic impulse only EQUALIZES velocities, so a deep column still cools one halving
  // per cycle -- measured insufficient on the statics battery (kept for A/B comparison
  // against the multilevel pass).
  computeHeightLevels(P.manifolds, nmVisible, P.realIndices, P.posPred, gHat, P.heightLevel,
                      nBodies);
  std::vector<std::pair<int, int>> buckets;
  buildLevelColorBuckets(
      P.manifolds, nm, P.realIndices, Kokkos::View<const int*, CpMem>(P.manifoldColor),
      Kokkos::View<const int*, CpMem>(P.heightLevel), P.levelKey, P.levelPerm, buckets);
  const PGSManifoldSweep sweep{P.manifolds,
                               invMassVel,
                               invInertiaVel,
                               P.quat,
                               P.velPred,
                               P.angVelPred,
                               P.realIndices,
                               P.growthRate,
                               P.restitutionNormal,
                               vRestS,
                               P.maxApproach,
                               P.maxApproach,
                               P.lambdaAcc,
                               P.vn0,
                               Kokkos::View<const unsigned char*, CpMem>(P.sideFlags),
                               P.lambdaT,
                               P.frictionDynamic,
                               P.vt0,
                               P.restitutionTangent,
                               Kokkos::View<const float*, CpMem>(P.posImpulse),
                               bankV,
                               relV,
                               vpkC,
                               orphV,
                               orphPk,
                               velOv,
                               P.allowedApproach};
  if (velCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  for (int it = 0; it < 2 * P.velocityIterations; ++it) {
    Kokkos::deep_copy(P.maxApproach, 0.0f);
    solveVelocityPGSBuckets(sweep, Kokkos::View<const int*, CpMem>(P.levelPerm), buckets,
                            /*topDown*/ false);
    solveVelocityPGSBuckets(sweep, Kokkos::View<const int*, CpMem>(P.levelPerm), buckets,
                            /*topDown*/ true);
    foldVelocityCopies(space, P, ctx);
    const float orRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproach), velCons));
    if (stopsOn && orRes <= vRestS)
      break;
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncVelocityPhase(P, hooks, ctx);
    }
  }
}

/// The ESCALATION stabilization pass (stabilization mode 3, diagnostic/fallback): plain symmetric
/// coloured sweeps, to the adaptive stop or the 256-sweep cap.
template <class Hooks>
inline void stabilizeEscalation(Particles& P, int nm, const Hooks& hooks, CpExec& space,
                                const VelocitySolveContext& ctx, const float vRestS) {
  const auto& velSched = ctx.velSched;
  const auto& invMassVel = ctx.invMassVel;
  const auto& invInertiaVel = ctx.invInertiaVel;
  const auto& velOv = ctx.velOv;
  const auto& velCons = ctx.velCons;
  const auto& stopsOn = ctx.stopsOn;
  // ESCALATION (diagnostic/fallback): keep running plain symmetric colored sweeps until
  // the residual drains or the 256-sweep cap -- provably correct physics, and the sweep
  // count it needs bounds what the ordered pass must deliver.
  if (velCons)
    Kokkos::deep_copy(P.maxConsensus, 0.0f);
  for (int it = 0; it < 256; ++it) {
    Kokkos::deep_copy(P.maxApproach, 0.0f);
    solveVelocityPGS(
        makePGSManifoldSweep(
            P.manifolds, velocitySweepBodies(P, invMassVel, invInertiaVel, velOv), P.growthRate,
            P.restitutionNormal, vRestS, P.maxApproach, {}, P.lambdaAcc, P.vn0,
            Kokkos::View<const unsigned char*, CpMem>(P.sideFlags), P.lambdaT, P.frictionDynamic,
            P.vt0, P.restitutionTangent, Kokkos::View<const float*, CpMem>(P.posImpulse),
            ctx.poissonViews, P.allowedApproach),
        nm, velSched);
    foldVelocityCopies(space, P, ctx);
    const float esRes = hooks.allMax(withConsensus(P, readFloat(P.maxApproach), velCons));
    if (stopsOn && esRes <= vRestS)
      break;
    if constexpr (Hooks::distributed) {
      if (hooks.syncPoint(it))
        syncVelocityPhase(P, hooks, ctx);
    }
  }
}

/// The stabilization pass after the main velocity phase (Guendelman staging, Phase B): when the
/// symmetric sweeps leave a residual above 2 g dt, the one-sided grounded pass (default), the
/// multilevel (GraphMG) pass, the ordered or the escalation pass, each to its adaptive stop, and
/// the final owner->ghost refresh.
template <class Hooks>
inline void stabilizeVelocityPhase(Particles& P, int nm, int nBodies, const Hooks& hooks,
                                   CpExec& space, const VelocitySolveContext& ctx) {
  const auto& gMagP = ctx.gMagP;
  const auto& usePGS = ctx.usePGS;
  // STABILIZATION PASS: if the symmetric sweeps could not drain the residual (a collapsing
  // column needs ~one sweep per layer to carry its weight to the floor -- unaffordable), arrest
  // the remaining quasi-static approach with grounded one-sided sweeps. In dynamic scenes the
  // residual is below the threshold and this pass never runs, so impact/discharge/shear keep
  // pure momentum-conserving physics. (set_stabilization_mode('off') disables the pass.)
  if (usePGS) {
    const float vRestS = 2.0f * P.dt * gMagP;
    const int smode = P.stabilizationMode;
    if (smode != 0 && hooks.allMax(readFloat(P.maxApproach)) > vRestS) {
      if (smode == 1) {  // ONE-SIDED grounded pass (default): held-lower-side impulses
        stabilizeOneSided(P, nm, hooks, space, ctx, vRestS);
      } else if (smode == 2) {
        stabilizeMultilevel(P, nm, nBodies, hooks, space, ctx, vRestS);
      } else if (smode == 4) {
        stabilizeOrdered(P, nm, nBodies, hooks, space, ctx, vRestS);
      } else if (smode == 3) {
        stabilizeEscalation(P, nm, hooks, space, ctx, vRestS);
      }
      if constexpr (Hooks::distributed)
        syncVelocityPhase(P, hooks, ctx);  // final refresh of the stabilization phase
    }
  }
}

/// The close of the velocity phase (§13.3 step 8): the orphan accounts back to balances, the
/// event-level (Poisson) restitution bookkeeping on the final velocity state, and the converged
/// force network saved for the next substep's warm start.
template <class Hooks>
inline void closeVelocityPhase(Particles& P, int nm, const Hooks& hooks,
                               const VelocitySolveContext& ctx) {
  PhaseCopies& vcs = P.velCopies;
  const auto& orphV = ctx.poissonViews.orphan;
  const auto& gMagP = ctx.gMagP;
  const auto& usePGS = ctx.usePGS;
  const auto& poisson = ctx.poisson;
  const auto& velCopiesOn = ctx.velCopiesOn;
  const auto& velM = ctx.velM;
  // End of the velocity phase: the orphan accounts back to balances (the bookkeeping, the legacy
  // friction pass and the next substep read the bases; copy slots are dead from here on).
  // Under rank-level M the owner rows of k_vel > 1 bodies get their balance back (§13.3 step 8;
  // the copies' shares are dead from here on, the next gather forwards B again).
  if (velM) {
    if (poisson)
      hooks.restoreOrphanBalance(P);
  } else if (velCopiesOn) {
    unfoldOrphan(vcs, orphV);
  }
  // Poisson bookkeeping runs once per substep on the FINAL velocity state (after every phase and
  // ghost refresh): bank this substep's kinetic compression, deduct what was returned/released.
  if (poisson)
    updateRestitutionBank(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.growthRate,
                          P.restitutionNormal, 2.0f * P.dt * gMagP, P.vn0, P.pairLedger(),
                          Kokkos::View<const float*, CpMem>(P.restRel),
                          /*dedupTwins*/ !Hooks::distributed);
  if (usePGS) {  // save the converged force network for next substep's warm start
    commitPairKeysLambda(P.pairLedger(), P.prevPairLedger(), P.commitPerm, nm,
                         // Carry the per-manifold colour by pair key (single-GPU incremental
                         // colouring warm start; empty on the distributed path).
                         Hooks::distributed ? Kokkos::View<const int*, CpMem>()
                                            : Kokkos::View<const int*, CpMem>(P.manifoldColor),
                         Hooks::distributed ? Kokkos::View<int*, CpMem>() : P.prevManifoldColor);
    P.prevPairCount = nm;
  }
}

/// The warm start's inputs that demSolveContacts settles before it: the pair-key map, gravity, the
/// visible manifold count and the phase's switches. Host-side only: openVelocityWarmStart unpacks
/// it into locals before any kernel, so no device lambda names it.
struct WarmStartContext {
  Kokkos::View<const int*, CpMem> keyIdx;
  F3 gHat{0, 0, 0};
  float gMagP = 0.0f;
  int nmVisible = 0;
  bool usePGS = false;
  bool poisson = false;
  bool rankM = false;
};

/// The velocity phase's warm start and opening (docs/contact_solve_framework.md §13.3 step 5): on
/// the PGS path the gather of the previous substep's impulses by pair key, the Poisson orphan
/// transfer, the persistence and grounding marks, the pre-solve approach, the warm impulses and the
/// opening; on the g = 0 one-shot path the position-count opening.
template <class Hooks>
inline void openVelocityWarmStart(Particles& P, int nm, int nBodies, const Hooks& hooks,
                                  CpExec& space, const WarmStartContext& ws) {
  const auto& keyIdx = ws.keyIdx;
  const auto& gHat = ws.gHat;
  const auto& gMagP = ws.gMagP;
  const auto& nmVisible = ws.nmVisible;
  const auto& usePGS = ws.usePGS;
  const auto& poisson = ws.poisson;
  const auto& rankM = ws.rankM;
  if (usePGS) {
    if (poisson && P.prevPairCount > 0) {  // reset the prev-ledger survival flags for the gather
      auto mt = Kokkos::subview(P.prevMatched, Kokkos::pair<int, int>(0, P.prevPairCount));
      Kokkos::deep_copy(mt, static_cast<unsigned char>(0));
    }
    gatherWarmLambda(P.manifolds, nmVisible, P.realIndices, keyIdx, P.prevPairLedger(),
                     P.prevPosImpulse, P.prevPairCount, P.pairLedger(), P.posImpulse,
                     poisson ? P.prevMatched : Kokkos::View<unsigned char*, CpMem>(),
                     /*dedupTwins*/ !Hooks::distributed);
    if (poisson) {
      {  // per-substep release accumulator starts from zero every substep
        auto rr = Kokkos::subview(P.restRel, Kokkos::pair<int, int>(0, nm));
        Kokkos::deep_copy(rr, 0.0f);
      }
      // Orphan transfer: age the body accounts (owned range; MPI ghosts are mirrored), then
      // settle dead pairs' remaining budgets onto their endpoint bodies. Under MPI the pair-key
      // identities are gids, so the scatter resolves them through a sorted gid -> slot map built
      // over owned + ghost slots (a ghost-side credit is delivered to the owner by the velocity
      // reverse at the next sync; the pair's bank lives only in its owning rank's ledger).
      decayBodyOrphan(P.bodyOrphan, P.bodyOrphanVPeak, P.numReal, 2.0f * P.dt * gMagP);
      if (P.prevPairCount > 0) {
        Kokkos::View<const int*, CpMem> gidSorted, slotSorted;
        if constexpr (Hooks::distributed) {
          Kokkos::View<int*, CpMem> gs(
              Kokkos::view_alloc(space, "peclet::dem::orphan_gids", Kokkos::WithoutInitializing),
              nBodies);
          Kokkos::View<int*, CpMem> ss(
              Kokkos::view_alloc(space, "peclet::dem::orphan_slots", Kokkos::WithoutInitializing),
              nBodies);
          auto gid = P.gid;
          Kokkos::parallel_for(
              "peclet::dem::orphan_gid_map", Kokkos::RangePolicy<CpExec>(space, 0, nBodies),
              KOKKOS_LAMBDA(int i) {
                gs(i) = gid(i);
                ss(i) = i;
              });
          Kokkos::Experimental::sort_by_key(space, gs, ss);
          gidSorted = gs;
          slotSorted = ss;
        }
        scatterOrphanBanks(
            P.prevPairLedger(), Kokkos::View<const unsigned char*, CpMem>(P.prevMatched),
            P.prevPairCount, Kokkos::View<const float*, CpMem>(P.invMass), P.bodyOrphan,
            P.bodyOrphanVPeak, gidSorted, slotSorted, Hooks::distributed ? P.numReal : -1);
      }
    }
    markPersistentManifolds(P.manifolds, nm, P.realIndices, keyIdx, P.prevPairKeys, P.prevPairCount,
                            P.pairKeys, P.manifoldPersistent);
    updateGroundedLevels(P.manifolds, nmVisible, P.realIndices, P.posPred, gHat, P.groundedLevel,
                         nBodies, /*sweeps*/ 8, /*decay*/ 8);
    // STAGED SOLVE (Guendelman): the main sweeps are fully momentum-conserving (side flags all
    // zero) -- ballistic impact, discharge and shear see correct physics. One-sided grounding is
    // reserved for the STABILIZATION pass below, which runs only if the main sweeps leave an
    // unconverged residual (a deep column mid-collapse that symmetric GS cannot arrest within the
    // iteration budget).
    {
      auto flags = Kokkos::subview(P.sideFlags, Kokkos::pair<int, int>(0, nm));
      Kokkos::deep_copy(flags, static_cast<unsigned char>(0));
    }
    computeVn0(P.manifolds, nm, P.bodyPred(), P.realIndices, P.growthRate, P.vn0, P.vt0,
               /*dedupTwins*/ !Hooks::distributed);
    boundOpenContacts(nm, velocityContactReach(P),
                      OpenContactViews{.manifolds = P.manifolds,
                                       .gap = P.manifoldGap,
                                       .vn0 = P.vn0,
                                       .lambda = P.lambdaAcc,
                                       .persistent = P.manifoldPersistent,
                                       .allowed = P.allowedApproach});
    warmStartApply(P.manifolds, nm, P.bodyState(), P.bodyPred(), P.realIndices, P.lambdaAcc,
                   P.lambdaT, /*dedupTwins*/ !Hooks::distributed);
    // The warm impulses just moved every owned AND ghost body: the opening (§13.3 step 5)
    // reconciles them raw (known impulses), makes the global k_vel / k_pos and forwards the
    // owners' state, balance and k, so the first sweep reads a consistent ghost state. (An
    // isolated rank: a no-op, as the sync it replaces.)
    if constexpr (Hooks::distributed)
      hooks.openVelocityPhase(P, poisson);
  } else if (P.velocityUseGS) {
    // The g = 0 one-shot path: the opening makes the position phase's k_pos (§13.3) and, in the
    // same round, the velocity activity masks of rank-level X (§1.4, WO-6). The velocity phase's
    // reconciliation stays c771e07's raw reverse + forward: under X at most one copy of a body
    // changes per sync interval, so the raw sum is exact.
    if constexpr (Hooks::distributed)
      hooks.openPositionCounts(P, /*velocityMask=*/rankM);
  }
}

/// Rank-level M's activity pass (docs/contact_solve_framework.md §13.3) on a rank that exchanges:
/// size the per-slot count views (and, on the g = 0 one-shot path, rank-level X's masks and
/// gates), then give each slot its local active copy count a per phase from the final colourings.
inline void countRankLevelActivity(Particles& P, int nm, bool usePersistPre,
                                   const PosUnits& posUnits, int numPosUnits) {
  PhaseCopies& vcs = P.velCopies;
  PhaseCopies& pcs = P.posCopies;
  const int nAll = P.numParticles + (vcs.nCopies > pcs.nCopies ? vcs.nCopies : pcs.nCopies);
  growCopyView(P.aVel, static_cast<std::size_t>(nAll), "peclet::dem::aVel");
  growCopyView(P.aPos, static_cast<std::size_t>(nAll), "peclet::dem::aPos");
  growCopyView(P.kVel, static_cast<std::size_t>(nAll), "peclet::dem::kVel");
  growCopyView(P.kPos, static_cast<std::size_t>(nAll), "peclet::dem::kPos");
  growCopyView(P.activityHit, static_cast<std::size_t>(nAll), "peclet::dem::activityHit");
  if (!usePersistPre) {  // rank-level X (§1.4): the g = 0 one-shot's masks and gates
    growCopyView(P.velMask, static_cast<std::size_t>(nAll), "peclet::dem::velMask");
    growCopyView(P.xGate, static_cast<std::size_t>(nm > 0 ? nm : 1), "peclet::dem::xGate");
  }
  const SlotOverride vOv =
      vcs.nHubs > 0 ? SlotOverride{vcs.slotA, vcs.slotB, {}, 1.0f} : SlotOverride{};
  activityHitVelocity(P.manifolds, nm, P.realIndices,
                      Kokkos::View<const int*, CpMem>(P.manifoldColor), vOv, P.activityHit,
                      P.numParticles + vcs.nCopies);
  finishActivity(Kokkos::View<const unsigned char*, CpMem>(P.activityHit), P.numParticles, vcs,
                 P.aVel);
  const SlotOverride pOv =
      pcs.nHubs > 0 ? SlotOverride{pcs.slotA, pcs.slotB, {}, 1.0f} : SlotOverride{};
  activityHitPosition(P.contacts, posUnits, numPosUnits,
                      Kokkos::View<const int*, CpMem>(P.unitColor), pOv, P.activityHit,
                      P.numParticles + pcs.nCopies);
  finishActivity(Kokkos::View<const unsigned char*, CpMem>(P.activityHit), P.numParticles, pcs,
                 P.aPos);
}

/// One coloured phase's sweep plan: owns the dense-bucket offsets and the fused context that its
/// ColorSchedule points at, so it is built in place and never copied or moved.
struct SweepPlan {
  std::vector<int> offs;
  FusedSweepCtx fused{};
  ColorSchedule sched{};
  SweepPlan() = default;
  SweepPlan(const SweepPlan&) = delete;
  SweepPlan& operator=(const SweepPlan&) = delete;
};

/// Dense colour buckets for one phase's PGS sweeps (bit-identical: colour classes are
/// body-disjoint) over its n items, the fused context where wanted, and the schedule over both.
inline void planColorSweeps(SweepPlan& plan, CpExec& space, Particles& P,
                            Kokkos::View<int*, CpMem> color, int n, int numColors,
                            Kokkos::View<int*, CpMem> perm, Kokkos::View<int*, CpMem> offsDev,
                            bool wantFused) {
  const bool dense = P.velocityUseGS && n > 0 && numColors > 0;
  if (dense)
    buildColorBuckets(Kokkos::View<const int*, CpMem>(color), n, numColors, perm, P.bucketCursor,
                      plan.offs);
  const Kokkos::View<const int*, CpMem> permC(perm);
  plan.fused = (dense && wantFused) ? demMakeFusedCtx(space, plan.offs, offsDev, P.fusedBar)
                                    : FusedSweepCtx{};
  plan.sched = ColorSchedule{color, numColors, permC, dense ? &plan.offs : nullptr,
                             plan.fused.maxBucket > 0 ? &plan.fused : nullptr};
}

/// The velocity phase's solve views and slot override: true masses; the hub copies' split masses;
/// or each slot's global k_vel (rank-level M). Seeds the copy slots where copies exist.
struct VelocitySolveViews {
  Kokkos::View<const float*, CpMem> invMass;
  Kokkos::View<const float* [3], CpMem> invInertia;
  SlotOverride ov;
};

inline VelocitySolveViews openVelocityCopies(Particles& P, int slotBase, bool velM,
                                             bool velCopiesOn, const PoissonBankViews& pv) {
  PhaseCopies& vcs = P.velCopies;
  Kokkos::View<const float*, CpMem> invMassVel = P.invMass;
  Kokkos::View<const float* [3], CpMem> invInertiaVel = P.invInertia;
  SlotOverride velOv{};
  if (velM) {
    buildSolveViewsRankK(P, vcs, slotBase + (velCopiesOn ? vcs.nCopies : 0), P.invMass,
                         P.invInertia, Kokkos::View<const int*, CpMem>(P.kVel));
    invMassVel = P.invMassSolve;
    invInertiaVel = P.invInertiaSolve;
    velOv = velCopiesOn ? SlotOverride{vcs.slotA, vcs.slotB, P.splitSlot, kSplitOmegaVelocity}
                        : SlotOverride{{}, {}, P.splitSlot, kSplitOmegaVelocity};
    if (velCopiesOn) {
      seedCopySlotState(P, vcs);
      markCopySeeds(vcs, P.velPred, P.angVelPred, pv.orphan, pv.orphanPeak, /*shareFromBase*/ true);
    }
  } else if (velCopiesOn) {
    buildSolveViews(P, vcs, slotBase + vcs.nCopies, P.invMass, P.invInertia);
    seedCopySlotState(P, vcs);
    markCopySeeds(vcs, P.velPred, P.angVelPred, pv.orphan, pv.orphanPeak);
    invMassVel = P.invMassSolve;
    invInertiaVel = P.invInertiaSolve;
    velOv = SlotOverride{vcs.slotA, vcs.slotB, P.splitSlot, kSplitOmegaVelocity};
  }
  return VelocitySolveViews{.invMass = invMassVel, .invInertia = invInertiaVel, .ov = velOv};
}

/// Wake every sleeper and restart the low-motion counters. Costs nothing when no substep has run
/// with sleeping since the last call.
inline void wakeAll(Particles& P) {
  P.sleepStep = false;
  P.wakeRequested = false;
  if (!P.mayHaveSleepers)
    return;
  Kokkos::deep_copy(CpExec{}, P.asleep, static_cast<unsigned char>(0));
  Kokkos::deep_copy(CpExec{}, P.sleepCounter, static_cast<unsigned char>(0));
  P.mayHaveSleepers = false;
}

/// What the caller did to the bodies since the last substep, as bits.
enum OutsideChange : int {
  kLoaded = 1,  ///< a body carries an external force or torque
  kMoved = 2,   ///< a body's position, orientation, velocity or spin was written
};

/// Read the outside changes from the data, not from flags of the setters: the forces, positions and
/// velocities can also be written through the zero-copy views. The predicted state of a body holds
/// its committed state of the last substep (recordBody, sleeping.hpp) if that ran with sleeping, so
/// any difference is a write. All bodies count, also the awake ones: a sleeper may rest on one.
inline int outsideChanges(const Particles& P) {
  const Kokkos::View<const float* [3], CpMem> force = P.extForce, torque = P.extTorque;
  const Kokkos::View<const float* [3], CpMem> pos = P.pos, vel = P.vel, spin = P.angVel;
  const Kokkos::View<const float* [3], CpMem> pos0 = P.posPred, vel0 = P.velPred,
                                              spin0 = P.angVelPred;
  const Kokkos::View<const float* [4], CpMem> quat = P.quat, quat0 = P.quatPred;
  int bits = 0;
  Kokkos::parallel_reduce(
      "peclet::dem::outside_changes", Kokkos::RangePolicy<CpExec>(0, P.numReal),
      KOKKOS_LAMBDA(int i, int& acc) {
        if (differs(ldF3(force, i), F3{}) || differs(ldF3(torque, i), F3{}))
          acc |= kLoaded;
        if (differs(ldF3(pos, i), ldF3(pos0, i)) || differs(ldF3(vel, i), ldF3(vel0, i)) ||
            differs(ldF3(spin, i), ldF3(spin0, i)) || differs(ldF4(quat, i), ldF4(quat0, i)))
          acc |= kMoved;
      },
      Kokkos::BOr<int>(bits));
  return bits;
}

/// Whether the settings allow island sleeping: enabled, gravity on, no external torques and no wall
/// with a surface velocity. A moving wall is a load on the whole bed: the grains it drives carry
/// the ones above them, often slower than the speed that wakes a sleeper.
inline bool sleepingWanted(const Particles& P) {
  return P.sleepingEnabled && gravityOn(P) && !P.extTorqueActive && !P.wallMoves;
}

/// Decide, before the predictor, whether this single-rank substep runs with island sleeping
/// (P.sleepStep): wanted, and no body carries an external force or torque. Every sleeper wakes
/// first when the caller moved one or changed what they rest on, and when the substep runs without
/// sleeping: that moves every body, and a flag kept through it would freeze a body wherever it is
/// when sleeping resumes.
inline void beginSleepStep(Particles& P) {
  const bool wanted = sleepingWanted(P);
  const int changes = wanted ? outsideChanges(P) : 0;
  const bool sleeps = wanted && !(changes & kLoaded);
  if (!sleeps || P.wakeRequested || (changes & kMoved))
    wakeAll(P);
  P.sleepStep = sleeps;
  P.mayHaveSleepers = P.mayHaveSleepers || sleeps;
}

/// Friction of the count-averaged pass: a frictional wall drives it even when the body-body
/// material is frictionless.
inline bool frictionOn(const Particles& P) {
  return P.frictionDynamic > 0.0f || P.wallFrictionMax > 0.0f;
}

/// One full velocity + position contact solve over the already-built contacts/manifolds (see file
/// comment). Runs between the narrow phase and finalCommit; the caller owns ghost construction,
/// broad/narrow phase and the commit.
template <class Hooks>
inline void demSolveContacts(Particles& P, int nc, int nm, int nBodies,
                             Kokkos::View<const int*, CpMem> keyIdx, const Hooks& hooks) {
  CpExec space;
  hooks.beginSolve(P);
  // Rank-level X (§1.4): identical on every rank; each substep starts the holder cycle one step
  // later, so no rank is systematically first. Incremented on every rank and every call (np 1
  // included, where it is read by nothing).
  ++P.solveEpoch;
  Kokkos::Profiling::pushRegion("dem::solve::prep");
  const int nmVisible = hooks.visibleManifolds(nm);

  const bool usePersistPre = gravityOn(P);
  // Incremental (warm-started) colouring (set_incremental_coloring, default on; single-GPU PGS
  // path). Off forces the full per-substep recolour — the pre-incremental behaviour, kept for
  // validation. The colouring decides the Gauss-Seidel sweep order, so this DOES change results.
  const bool incrColorOff = !P.incrementalColoring;
  // Island sleeping (single-GPU statics, gravity on, no external drag): both-asleep manifolds /
  // contacts are excluded from the colouring / sweeps / multilevel hierarchy (their masks were
  // filled by the caller). Empty views leave every colouring bit-identical to the sleeping-off
  // path. The caller has already swapped P.invMass and P.invInertia to the effective ones (small
  // for a sleeper).
  const bool sleepOn = P.sleepStep;
  const Kokkos::View<const unsigned char*, CpMem> mSleep =
      sleepOn ? Kokkos::View<const unsigned char*, CpMem>(P.manifoldSleep)
              : Kokkos::View<const unsigned char*, CpMem>();
  const Kokkos::View<const unsigned char*, CpMem> cSleep =
      sleepOn ? Kokkos::View<const unsigned char*, CpMem>(P.contactSleep)
              : Kokkos::View<const unsigned char*, CpMem>();
  // The count-averaged friction pass serves the Jacobi velocity solve only: both Gauss-Seidel
  // solves carry their friction themselves (the cone under gravity, ImpulseFriction without).
  const bool legacyFriction = frictionOn(P) && !P.velocityUseGS;
  if (legacyFriction)
    computePlaneLoad(P.contacts, nc, P.bodyState(), P.bodyPred(), P.planeFriction);

  // Colour the manifold graph ONCE (topology-only; reused across the sweeps), then normal
  // restitution as colored Gauss–Seidel: correct multi-contact dissipation with no count-averaging
  // (see solver_velocity.hpp). count==1 binary collisions are identical to the old Jacobi path.
  int numColors = 0;
  // Complete colourings (docs/contact_solve_framework.md §4.2 item 4): colour each phase graph
  // once; if an edge found no free colour, split every vertex above kHubEdgeBudget edges into hub
  // copies (§4.4) and recolour that phase from scratch on the copy vertices -- guaranteed to
  // succeed (§1.6). Anything still uncoloured violates the colouring invariant (§12 S3): a single
  // rank throws here, the distributed step votes it in its first stop Allreduce and every rank
  // throws. Copy slots are appended at [slotBase, slotBase + nCopies); both phases reuse the range.
  PhaseCopies& vcs = P.velCopies;
  PhaseCopies& pcs = P.posCopies;
  vcs.nHubs = vcs.nCopies = vcs.nGroups = 0;
  pcs.nHubs = pcs.nCopies = pcs.nGroups = 0;
  const int slotBase = P.numParticles;
  vcs.slotBase = pcs.slotBase = slotBase;
  {  // mlHubAggregated is the max over the step call's substeps (reset by the step entry points)
    const int mlAgg = P.splitStats.mlHubAggregated;
    const long long drift = P.splitStats.driftMigrations;  // cumulative (the drift vote, §5.1)
    P.splitStats = SplitStats{};
    P.splitStats.mlHubAggregated = mlAgg;
    P.splitStats.driftMigrations = drift;
  }
  P.mlLast.numLevels = 0;
  ColoringInvariant inv;
  if (P.velocityUseGS)
    numColors = colorVelocityPhase<Hooks>(P, nm, nBodies, usePersistPre, incrColorOff, mSleep, vcs,
                                          slotBase, inv);
  // Fused colour sweeps (CUDA): the whole PGS sweep — and where eligible the whole adaptive
  // iteration loop — as ONE kernel iterating device-side (see solver_fused.hpp); same colour
  // ordering, bit-identical. Default policy ("auto"): on exactly where CUDA-graph replay is
  // unavailable — the distributed step, or set_cuda_graphs(False); set_fused_sweeps("on"/"off")
  // forces either way.
  const bool wantFused = demFusedWanted(!Hooks::distributed && P.cudaGraphs, P.fusedSweeps);
  // Dense colour buckets + fused sweep for the velocity sweeps.
  SweepPlan velPlan;
  planColorSweeps(velPlan, space, P, P.manifoldColor, nm, numColors, P.velPerm, P.velOffsDev,
                  wantFused);
  // Position colouring, moved here from after the velocity phase (docs/contact_solve_framework.md
  // §4.2 item 3): both phases are coloured at the top of the solve. Its inputs (contacts, sleep
  // masks, the previous substep's ledger) do not change in between, so the move is byte-identical.
  // The overlap projection is coloured and swept per position UNIT (§4.3): all contacts of one
  // body pair (or of one body and one wall, §12 S6) in one work item, in ascending contact order.
  // A one-point unit is exactly the old per-contact edge, key and arithmetic.
  int numPosColors = 0;
  int numPosUnits = 0;
  PosUnits posUnits;
  P.numPosUnits = 0;
  if (P.velocityUseGS)
    numPosColors = colorPositionPhase<Hooks>(P, nc, nm, usePersistPre, incrColorOff, cSleep, pcs,
                                             slotBase, inv, numPosUnits, posUnits);
  // Rank-level M (docs/contact_solve_framework.md §13.3): on a rank that exchanges with a
  // neighbour, every body touched through a ghost is a mass-split copy set across ranks. The
  // activity pass gives each slot its local active copy count a per phase (0 or 1 outside a hub
  // group, the group's count at a hub base) from the final colourings; the openings make the
  // global k. A rank that neither sends nor receives (np 1 closed, an isolated block) keeps WO-4's
  // single-rank path (k = groupK), bit for bit: §13.3 "step 0".
  const bool rankM = Hooks::distributed && hooks.rankK().exchanges;
  if (rankM && P.velocityUseGS)
    countRankLevelActivity(P, nm, usePersistPre, posUnits, numPosUnits);
  P.splitStats.velHubCopies = vcs.nCopies;
  P.splitStats.posHubCopies = pcs.nCopies;
  P.splitStats.splitBodiesVel = countSplitBodies(vcs);
  P.splitStats.splitBodiesPos = countSplitBodies(pcs);
  inv.seal<Hooks>();
  // Dense colour buckets + fused sweep for the position projection (same precedent as the
  // velocity sweeps: colour classes are body-disjoint => bit-identical). The buckets list unit
  // indices.
  SweepPlan posPlan;
  planColorSweeps(posPlan, space, P, P.unitColor, numPosUnits, numPosColors, P.posPerm,
                  P.posOffsDev, wantFused);
  // Persistent-contact restitution, gravity-gated (|g| = 0 leaves behaviour untouched: growth
  // packing / HCS bit-identical). A pair already in contact LAST substep is loaded, not impacting:
  // it gets e = 0 (the impulse still cancels the approach — pure inelastic support), so the
  // velocity solve carries a pile's static weight through impulse chains and a settling column
  // actually cools; material/wall restitution stays reserved for newly formed contacts.
  // Warm-started PGS velocity solve (|g| > 0): gather each manifold's previous-substep converged
  // push impulse by pair key, record the pre-solve approach (restitution bias), and apply the warm
  // impulses up front -- a static pile's force network is re-established in ~one sweep. g = 0
  // keeps the original one-shot colored-GS path (HCS, growth packing), without friction
  // bit-identical.
  const bool usePGS = usePersistPre && P.velocityUseGS;
  // The g = 0 one-shot fires ONE impulse per manifold: give each grid-SDF manifold one refined
  // contact point (the deepest point of the probe body's surface in its target) instead of the
  // centroid of its active shell points (docs/impulse_contact_point.md; contact_point.hpp). The
  // friction of the one-shot acts there too (ImpulseFriction); the PGS path with its friction and
  // the per-contact position phase are untouched (D4).
  if (P.velocityUseGS && !usePGS && P.velocityIterations > 0)
    refineOneShotContactPoints(P, nc, nm);
  // Rank-level X (§1.4, WO-6): the g = 0 one-shot on a rank that exchanges, when the rank graph
  // has more than one colour (with one colour no two ranks are adjacent, so no body is split
  // across ranks and every contact fires).
  const RankK rk = hooks.rankK();
#if defined(PECLET_DEM_TEST_MUTANT) && PECLET_DEM_TEST_MUTANT == 4
  const bool xOn = false;  // G13 mutant 4: every rank fires every contact
#else
  const bool xOn = rankM && !usePGS && P.velocityUseGS && rk.numColors > 1;
#endif
  const float gMagP = Kokkos::sqrt(P.gravity.x * P.gravity.x + P.gravity.y * P.gravity.y +
                                   P.gravity.z * P.gravity.z);
  const F3 gHat = usePersistPre ? F3{P.gravity.x / gMagP, P.gravity.y / gMagP, P.gravity.z / gMagP}
                                : F3{0, 0, 0};
  // Event-level (Poisson) restitution: per-pair banked compression budget, released as a
  // budget-capped separation-velocity target during unloading (see updateRestitutionBank /
  // PGSManifoldSweep). Off (empty views) the sweeps run the per-substep Newton path verbatim.
  const bool poisson = usePGS && P.restitutionModel == 1;
  const PoissonBankViews pv = poissonBankViews(P, poisson);
  const WarmStartContext warmCtx{.keyIdx = keyIdx,
                                 .gHat = gHat,
                                 .gMagP = gMagP,
                                 .nmVisible = nmVisible,
                                 .usePGS = usePGS,
                                 .poisson = poisson,
                                 .rankM = rankM};
  openVelocityWarmStart(P, nm, nBodies, hooks, space, warmCtx);
  // Velocity-phase copies (§4.4 step 6, §4.5): seeded once the warm start -- known impulses on
  // true masses -- has been applied (and, under MPI, published). The sweeps, the stabilization
  // passes and the multilevel cycle take the solve views and the slot overrides; the fold runs in
  // every iteration after the sweep; every rank sync re-marks the seeds (syncVelocityPhase).
  const bool velCopiesOn = vcs.nGroups > 0;
  // Rank-level M in the velocity phase (§13.3): the PGS path on an exchanging rank. The solve
  // views carry each slot's global k_vel (a hub copy its base's); the local fold still divides by
  // the local count a (groupK); the orphan shares B / k are already set by the opening.
  const bool velM = rankM && usePGS;
  const VelocitySolveViews sv = openVelocityCopies(P, slotBase, velM, velCopiesOn, pv);
  // §12 S14: a velocity phase with copies (local hub copies, or rank-level M) has not converged
  // while copies of one body disagree. Its stop votes fold in the largest consensus correction
  // since the previous vote (the local folds and the M syncs atomic-max it into P.maxConsensus),
  // through the SAME Allreduce-MAX; it is zeroed after each read. Without copies nothing is read
  // or written (np 1 without copies stays byte-identical).
  const bool velCons = velCopiesOn || velM;
  // §12 S13 (test-only): with P.noAdaptiveStop every loop runs its cap; the votes still run.
  const bool stopsOn = !P.noAdaptiveStop;
  const float fusedOff = -1.0f;  // a fused device loop's tolerance that never stops
  const VelocitySolveContext velCtx{.velSched = velPlan.sched,
                                    .numColors = numColors,
                                    .velPermC = velPlan.sched.perm,
                                    .velFusedP = velPlan.sched.fused,
                                    .invMassVel = sv.invMass,
                                    .invInertiaVel = sv.invInertia,
                                    .velOv = sv.ov,
                                    .poissonViews = pv,
                                    .rk = rk,
                                    .gHat = gHat,
                                    .gMagP = gMagP,
                                    .nmVisible = nmVisible,
                                    .usePGS = usePGS,
                                    .poisson = poisson,
                                    .legacyFriction = legacyFriction,
                                    .sleepOn = sleepOn,
                                    .wantFused = wantFused,
                                    .xOn = xOn,
                                    .velCopiesOn = velCopiesOn,
                                    .velM = velM,
                                    .velCons = velCons,
                                    .stopsOn = stopsOn,
                                    .fusedOff = fusedOff};
  solveVelocityPhase(P, nc, nm, hooks, space, velCtx, inv);
  Kokkos::Profiling::popRegion();
  Kokkos::Profiling::pushRegion("dem::solve::stab_fric");
  stabilizeVelocityPhase(P, nm, nBodies, hooks, space, velCtx);
  closeVelocityPhase(P, nm, hooks, velCtx);
  if (legacyFriction) {
    countFrictionContacts(P.contacts, nc, P.realIndices, P.planeFriction);
    hooks.syncFrictionCounts(P);
    // World-frame inverse inertia at the phase's frozen orientation P.quat (§12 S15).
    solveContactFriction(P.contacts, nc, P.bodyState(), P.bodyPred(), P.realIndices,
                         P.planeFriction, P.frictionDynamic, P.bodyDelta());
    applyVelocityDeltas(P.numParticles, P.velPred, P.angVelPred, P.deltaVel, P.deltaAngVel);
    if constexpr (Hooks::distributed)
      hooks.syncVelocities(P);  // publish the friction velocity update to the ghosts
  }

  applyVelocityAndPredictPosition(P.numParticles, P.bodyState(), P.bodyPred(), P.dt);
  if constexpr (Hooks::distributed)
    hooks.publishPositions(P);

  solvePositionPhase(P, nc, nm, hooks, space, pcs, slotBase, rankM, usePGS, posUnits, numPosUnits,
                     posPlan.sched, stopsOn, fusedOff, inv);
  (void)space;
}

}  // namespace peclet::dem

#endif  // DEM_SOLVE_DRIVER_HPP
