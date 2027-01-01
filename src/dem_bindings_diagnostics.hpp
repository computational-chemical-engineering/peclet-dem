/// @file
/// @brief The developer tier of the `peclet.dem` Python binding: the `Diagnostics` class behind
/// `Simulation.diagnostics` (instruments to inspect, ablate and profile the solver).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <stdexcept>
#include <string>

#include "dem_bindings_arrays.hpp"
#include "sim.hpp"

namespace peclet::dem::bindings {

/// The developer tier: a view onto one Simulation (no state of its own). Bound as
/// `Simulation.diagnostics`; the property keeps the Simulation alive.
struct Diagnostics {
  Simulation* s;
};

/// Ablation and execution-policy switches of the contact solves.
inline void bindSolverSwitches(nb::class_<Diagnostics>& cls) {
  cls.def(
         "set_stabilization",
         [](Diagnostics& d, const std::string& mode) { d.s->setStabilizationMode(mode); },
         nb::arg("mode"),
         "The full stabilization mode set: the three production modes of "
         "Simulation.set_stabilization plus the two measurement modes -- 'escalate' (extra "
         "symmetric sweeps up to 256; diagnostic/fallback) and 'ordered' (level-ordered symmetric "
         "sweeps; known insufficient for deep columns).")
      .def(
          "set_velocity_solver",
          [](Diagnostics& d, const std::string& name) {
            if (name == "gauss_seidel")
              d.s->setVelocityUseGS(true);
            else if (name == "jacobi")
              d.s->setVelocityUseGS(false);
            else
              throw std::invalid_argument(
                  "set_velocity_solver: expected 'gauss_seidel' or 'jacobi', got '" + name + "'");
          },
          nb::arg("name"),
          "A/B switch of the collision solves: 'gauss_seidel' (default; colored Gauss-Seidel, "
          "correct multi-contact dissipation) or 'jacobi' (mass-split Jacobi: every contact is "
          "its own copy, solved against masses m/count, true-mass deltas summed -- conservative, "
          "and at a fixed iteration budget more dissipative than Gauss-Seidel). With 'jacobi' the "
          "friction is a separate, count-averaged pass whose strength depends on the gap at the "
          "start of the step: do not use it where the friction matters. CHANGES RESULTS.")
      .def_prop_ro(
          "velocity_solver",
          [](Diagnostics& d) {
            return std::string(d.s->velocityUseGS() ? "gauss_seidel" : "jacobi");
          },
          "'gauss_seidel' or 'jacobi'.")
      .def(
          "set_cuda_graphs", [](Diagnostics& d, bool on) { d.s->setCudaGraphs(on); },
          nb::arg("enabled"),
          "CUDA-graph replay of the solver's iteration loops (default True): capture collapses "
          "each iteration's launch storm into one replay. Results are bit-identical either way; "
          "inert on non-CUDA backends and on the distributed step.")
      .def_prop_ro(
          "cuda_graphs", [](Diagnostics& d) { return d.s->cudaGraphs(); },
          "Whether CUDA-graph replay of the solver loops is enabled.")
      .def(
          "set_fused_sweeps",
          [](Diagnostics& d, const std::string& mode) { d.s->setFusedSweeps(mode); },
          nb::arg("mode"),
          "Fused color sweeps (CUDA): a whole sweep -- and where eligible the whole adaptive "
          "iteration loop -- as ONE kernel behind software grid barriers. 'auto' (default) uses "
          "them exactly where graph replay is unavailable (the distributed step, or "
          "set_cuda_graphs(False)); 'on'/'off' force. Bit-identical results either way.")
      .def_prop_ro(
          "fused_sweeps", [](Diagnostics& d) { return d.s->fusedSweeps(); },
          "Fused-sweep policy: 'auto', 'on' or 'off'.");
}

/// What the last solve did: graph colorings, body copies, restitution banks.
inline void bindSolveChecks(nb::class_<Diagnostics>& cls) {
  cls.def(
         "coloring_conflicts", [](Diagnostics& d) { return d.s->debugColoringConflicts(); },
         "(velocity, position) graph-coloring-invariant violations in the last substep; a valid "
         "coloring returns (0, 0). Test hook for the incremental warm-start path.")
      .def(
          "coloring_leftovers", [](Diagnostics& d) { return d.s->debugColoringLeftovers(); },
          "(velocity, position) edges -- manifolds, position units -- the last substep's "
          "colourings left uncoloured (single-rank). Non-zero means a colouring exhausted its "
          "arbitration rounds or palette.")
      .def(
          "multilevel_coloring_conflicts",
          [](Diagnostics& d) { return d.s->debugMultilevelColoringConflicts(); },
          "Same-colour pairs at an aggregate of the last multilevel hierarchy, summed over its "
          "levels; a valid coarse colouring returns 0 (0 also when no hierarchy was built).")
      .def(
          "split_stats",
          [](Diagnostics& d) {
            const auto st = d.s->debugSplitStats();
            nb::dict r;
            r["vel_hub_copies"] = st.velHubCopies;
            r["pos_hub_copies"] = st.posHubCopies;
            r["light_hubs"] = st.lightHubs;
            r["split_bodies_vel"] = st.splitBodiesVel;
            r["split_bodies_pos"] = st.splitBodiesPos;
            r["unfired_split_contacts"] = st.unfiredSplitContacts;
            r["drift_migrations"] = st.driftMigrations;
            r["ml_hub_aggregated"] = st.mlHubAggregated;
            r["vel_iters_used"] = st.velItersUsed;
            r["pos_iters_used"] = st.posItersUsed;
            r["orphan_clamps"] = st.orphanClamps;
            r["contact_points_refined"] = st.contactPointsRefined;
            r["contact_points_kept"] = st.contactPointsKept;
            return r;
          },
          "Dict of the last substep's body copies (docs/contact_solve_framework.md §4.4): hub "
          "copy slots per phase, light hubs (hub mass < 10x its partners' mean), bodies solved "
          "through more than one slot per phase (hubs; periodic images in the single-rank "
          "position phase), and (0 until implemented) unfired split contacts and drift "
          "migrations; ml_hub_aggregated: split velocity vertices in a multi-member level-1 "
          "multilevel group (max over the last step call's substeps); vel_iters_used / "
          "pos_iters_used: iterations of the last substep's main velocity and position loops "
          "(-1: a device-side loop, whose count is read back only with the C++ diagnostics "
          "switch debugIterationCounters); orphan_clamps: clamp hits of the distributed Poisson "
          "orphan balance over the last step_mpi call (must stay 0); contact_points_refined / "
          "contact_points_kept: grid-SDF manifolds of the last g = 0 one-shot substep whose "
          "impulse point was refined to the deepest surface point / kept at the centroid of the "
          "active shell points (docs/impulse_contact_point.md).")
      .def(
          "rest_orphan_stats", [](Diagnostics& d) { return d.s->restOrphanStats(); },
          "Poisson-restitution instrument: (sum, max, n_bodies>0) of the per-body orphaned event "
          "budget (physical impulse units).")
      .def(
          "rest_bank_stats", [](Diagnostics& d) { return d.s->restBankStats(); },
          "Poisson-restitution instrument: (sum, max, n_pairs>0) of the per-pair owed separation "
          "impulse committed last substep (physical impulse units).");
}

/// Walls and particle state as the narrow phase and the halo see them.
inline void bindStateReads(nb::class_<Diagnostics>& cls) {
  cls.def(
         "wall_sdf_at",
         [](Diagnostics& d, int wall_index, nb::ndarray<float, nb::c_contig> pts) {
           if (pts.ndim() != 2 || pts.shape(1) != 3)
             throw std::invalid_argument("wall_sdf_at: points must be an (M, 3) array");
           return flat(d.s->wallSdfAt(wall_index, to_vec(pts)));
         },
         nb::arg("wall_index"), nb::arg("points"),
         "The wall's signed distance at world points: (M,3) in -> (M,) out, POSITIVE in the void "
         "where the grains live -- exactly what the narrow phase reads, so it is the honest check "
         "of a set_wall_transform placement and the way to draw a stirrer.")
      .def(
          "profiling_info",
          [](Diagnostics& d) {
            nb::dict r;
            r["num_particles"] = d.s->numParticles();
            const bool old = d.s->contactReadoutOld();
            r["num_contacts"] = old ? nb::none() : nb::cast(d.s->numContacts());
            r["num_manifolds"] =
                d.s->manifoldReadoutOld() ? nb::none() : nb::cast(d.s->numManifolds());
            r["max_overlap"] = old ? nb::none() : nb::cast(d.s->maxOverlap());
            return r;
          },
          "Dict of the particle / broad-phase pair / manifold counts and the last-step max "
          "overlap (the same four values the Simulation properties carry); after step_hertz, which "
          "does not produce them, the last three are None (after compute_overlaps() only "
          "num_manifolds).")
#ifdef PECLET_DEM_MPI
      .def_prop_ro(
          "mpi_rebuilds", [](Diagnostics& d) { return d.s->mpiRebuilds(); },
          "Cumulative halo topology-rebuild count (Verlet-skin path); with mpi_gathers this is "
          "the ghost-reuse ratio.")
      .def_prop_ro(
          "mpi_gathers", [](Diagnostics& d) { return d.s->mpiGathers(); },
          "Cumulative ghost gather() count across distributed steps.")
#endif
      ;
}

inline void bindDiagnostics(nb::module_& m) {
  nb::class_<Diagnostics> cls(
      m, "Diagnostics",
      "Developer tier of a Simulation, reached as `sim.diagnostics`: instruments, ablations and "
      "execution-policy switches. Nothing here is needed to set up, run or read out a "
      "simulation; the setters that CHANGE RESULTS say so in their docstring.");
  bindSolverSwitches(cls);
  bindSolveChecks(cls);
  bindStateReads(cls);
}

}  // namespace peclet::dem::bindings
