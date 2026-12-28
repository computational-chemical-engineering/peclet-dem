/// @file
/// @brief Array conversions of the `peclet.dem` Python binding: NumPy input to flat host vectors
/// (with the row count checked against the particle set) and host vectors to NumPy output.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "peclet/core/python/ndarray_interop.hpp"
#include "sim.hpp"

namespace peclet::dem::bindings {

namespace nb = nanobind;

/// A grid SDF: ONE 3-D `(nx, ny, nz)` array indexed `[x, y, z]` (Fortran order = x-fastest, the
/// suite's grid layout, CONVENTIONS.md §6); nanobind converts a C-order input. Never a flat
/// buffer plus `nx, ny, nz`.
using Grid3 = nb::ndarray<float, nb::ndim<3>, nb::f_contig>;

// A contiguous numpy array -> flat C-order host vector (the bridge handles host copy / device
// wrap).
inline std::vector<float> to_vec(nb::ndarray<float, nb::c_contig> a) {
  return peclet::core::python::ndarray_to_vector<float>(nb::ndarray<>(a));
}
inline std::vector<float> grid_to_vec(Grid3 g) {
  return peclet::core::python::ndarray_to_vector<float>(nb::ndarray<>(g));
}

/// Per-particle `(N, cols)` input: the shape is checked against the particle set `set_positions`
/// sized, so a wrong shape or a call before `set_positions` raises instead of silently writing a
/// prefix (the sim.hpp setters clamp to the shorter of the two).
inline std::vector<float> rows_of(nb::ndarray<float, nb::c_contig> a, int cols, const Simulation& s,
                                  const char* who) {
  if (a.ndim() != 2 || static_cast<int>(a.shape(1)) != cols)
    throw std::invalid_argument(std::string(who) + ": expected an (N, " + std::to_string(cols) +
                                ") array");
  if (static_cast<int>(a.shape(0)) != s.numParticles())
    throw std::invalid_argument(std::string(who) + ": " + std::to_string(a.shape(0)) +
                                " rows but num_particles = " + std::to_string(s.numParticles()) +
                                " (set_positions sizes the particle set; call it first)");
  return to_vec(a);
}
inline std::vector<float> flat_of(nb::ndarray<float, nb::c_contig> a, const Simulation& s,
                                  const char* who) {
  if (a.ndim() != 1)
    throw std::invalid_argument(std::string(who) + ": expected an (N,) array");
  if (static_cast<int>(a.shape(0)) != s.numParticles())
    throw std::invalid_argument(std::string(who) + ": " + std::to_string(a.shape(0)) +
                                " entries but num_particles = " + std::to_string(s.numParticles()) +
                                " (set_positions sizes the particle set; call it first)");
  return to_vec(a);
}

// A flat C-order vector -> (N,cols) numpy array, moved into the array's backing store (no extra
// copy).
inline nb::ndarray<nb::numpy, float> rows(std::vector<float>&& v, int cols) {
  const std::size_t n = v.size() / static_cast<std::size_t>(cols);
  return peclet::core::python::vector_to_ndarray(std::move(v), {n, (std::size_t)cols},
                                                 {(std::int64_t)cols, 1});
}
inline nb::ndarray<nb::numpy, float> flat(std::vector<float>&& v) {
  const std::size_t n = v.size();
  return peclet::core::python::vector_to_ndarray(std::move(v), {n}, {1});
}

}  // namespace peclet::dem::bindings
