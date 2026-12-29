/// @file
/// @brief dem — portable (CUDA-free) I/O helpers for the Kokkos dem module: a LAMMPS dump writer
/// and a scalar-SDF VTI writer. Operate on flat std::vector<float> host arrays (no CUDA
/// vector_types), so they compile on every Kokkos backend. Faithful to the CUDA io/Exporter.cpp
/// LAMMPS format and Simulation:: export_sdf VTI convention.
#ifndef DEM_IO_HPP
#define DEM_IO_HPP

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace peclet::dem {

// Contents of one LAMMPS "dump custom" file (Ovito): id type x y z radius vx vy vz qw qx qy qz.
// pos/vel are flat [n*3]; quat is flat [n*4] in (x,y,z,w) order; radii is [n]; types is [n],
// counting from 1 (empty: every row is type 1). periodic: one flag per axis. boxMin/boxMax: the
// bounds (null: from the particle AABBs + a 5% margin, as io/Exporter.cpp::compute_bounds).
struct LammpsDump {
  int step;
  std::vector<float> pos, vel, quat, radii;
  std::vector<int> types;
  const float* boxMin;
  const float* boxMax;
  std::array<bool, 3> periodic;
};

struct DumpBounds {
  std::array<float, 3> lo{}, hi{};
};

/// The particle AABBs (radius 0 where none is given) + a 5% margin; zero without particles.
inline DumpBounds particleBounds(const std::vector<float>& pos, const std::vector<float>& radii) {
  const std::size_t n = pos.size() / 3;
  DumpBounds b;
  if (n == 0)
    return b;
  b.lo.fill(std::numeric_limits<float>::max());
  b.hi.fill(-std::numeric_limits<float>::max());
  for (std::size_t i = 0; i < n; ++i) {
    const float r = (i < radii.size()) ? radii[i] : 0.0f;
    for (int d = 0; d < 3; ++d) {
      b.lo[d] = std::min(b.lo[d], pos[3 * i + d] - r);
      b.hi[d] = std::max(b.hi[d], pos[3 * i + d] + r);
    }
  }
  for (int d = 0; d < 3; ++d) {
    const float m = 0.05f * (b.hi[d] - b.lo[d]);
    b.lo[d] -= m;
    b.hi[d] += m;
  }
  return b;
}

inline DumpBounds dumpBounds(const LammpsDump& d) {
  if (!d.boxMin || !d.boxMax)
    return particleBounds(d.pos, d.radii);
  return DumpBounds{{d.boxMin[0], d.boxMin[1], d.boxMin[2]},
                    {d.boxMax[0], d.boxMax[1], d.boxMax[2]}};
}

/// Row i of the atom section. Missing entries: radius 1, velocity 0, unit quaternion, type 1.
inline void writeDumpRow(std::ofstream& file, const LammpsDump& d, std::size_t i) {
  const float r = (i < d.radii.size()) ? d.radii[i] : 1.0f;
  std::array<float, 3> v{};
  if (3 * i + 2 < d.vel.size())
    v = {d.vel[3 * i], d.vel[3 * i + 1], d.vel[3 * i + 2]};
  std::array<float, 4> q{0, 0, 0, 1};  // (x,y,z,w) input
  if (4 * i + 3 < d.quat.size())
    q = {d.quat[4 * i], d.quat[4 * i + 1], d.quat[4 * i + 2], d.quat[4 * i + 3]};
  const int type = (i < d.types.size()) ? d.types[i] : 1;
  file << (i + 1) << " " << type << " " << d.pos[3 * i] << " " << d.pos[3 * i + 1] << " "
       << d.pos[3 * i + 2] << " " << r << " " << v[0] << " " << v[1] << " " << v[2] << " " << q[3]
       << " " << q[0] << " " << q[1] << " " << q[2] << "\n";
}

inline void writeLammpsDump(const std::string& filename, const LammpsDump& d) {
  const std::size_t n = d.pos.size() / 3;
  const DumpBounds box = dumpBounds(d);
  std::ofstream file(filename);
  if (!file)
    throw std::runtime_error("Could not open file for writing: " + filename);
  // Nine significant digits return every float exactly; a fixed number of decimals lost those of a
  // length in meters.
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  file << "ITEM: TIMESTEP\n" << d.step << "\n";
  file << "ITEM: NUMBER OF ATOMS\n" << n << "\n";
  file << "ITEM: BOX BOUNDS";
  for (const bool p : d.periodic)
    file << (p ? " pp" : " ff");
  file << "\n";
  for (int k = 0; k < 3; ++k)
    file << box.lo[k] << " " << box.hi[k] << "\n";
  file << "ITEM: ATOMS id type x y z radius vx vy vz qw qx qy qz\n";
  for (std::size_t i = 0; i < n; ++i)
    writeDumpRow(file, d, i);
}

// Scalar-SDF ImageData VTI (ParaView), x-fastest grid [rx*ry*rz] of the samples generateSdf takes
// at the CELL CENTRES of [minB, maxB]: point data with spacing h = extent/res and origin = minB +
// h/2.
inline void writeSdfVti(const std::string& filename, const std::vector<float>& grid, int rx, int ry,
                        int rz, const float* minB, const float* maxB) {
  const double sx = (double(maxB[0]) - minB[0]) / rx;
  const double sy = (double(maxB[1]) - minB[1]) / ry;
  const double sz = (double(maxB[2]) - minB[2]) / rz;
  std::ofstream out(filename);
  if (!out)
    throw std::runtime_error("Could not open file for writing: " + filename);
  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out << "  <ImageData WholeExtent=\"0 " << (rx - 1) << " 0 " << (ry - 1) << " 0 " << (rz - 1)
      << "\" Origin=\"" << std::setprecision(std::numeric_limits<double>::max_digits10)
      << minB[0] + 0.5 * sx << " " << minB[1] + 0.5 * sy << " " << minB[2] + 0.5 * sz
      << "\" Spacing=\"" << sx << " " << sy << " " << sz << "\">\n"
      << std::setprecision(6);  // the samples keep the stream's default precision
  out << "    <Piece Extent=\"0 " << (rx - 1) << " 0 " << (ry - 1) << " 0 " << (rz - 1) << "\">\n";
  out << "      <PointData Scalars=\"sdf\">\n";
  out << "        <DataArray type=\"Float32\" Name=\"sdf\" format=\"ascii\">\n";
  for (float v : grid)
    out << v << " ";
  out << "\n        </DataArray>\n";
  out << "      </PointData>\n";
  out << "    </Piece>\n";
  out << "  </ImageData>\n";
  out << "</VTKFile>\n";
  std::printf("Exported SDF VTI: %s\n", filename.c_str());
}

}  // namespace peclet::dem

#endif  // DEM_IO_HPP
