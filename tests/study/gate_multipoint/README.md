# Ballistic gate for contacts with several points: study drivers

Instruments, not gates of the test battery. Results and limits: `docs/gate_multipoint_2026-12.md`.
The kernel test of the two gates is `tests/kokkos/test_ballistic_gate.cpp`.

| file | what |
|---|---|
| `grains.py` | shapes, box, kinetic energy, geometric overlaps (own surface points against exact SDFs) |
| `gate_probe.cpp`, `CMakeLists.txt` | host-only module that reads the last substep's manifolds: wall impulses, points per pair, contacts whose gate decision depends on `|Nsum|` |
| `spheres.py` | G2: state hashes of three sphere beds |
| `bed.py` | G4: 400 grains dropped into a box |
| `impact.py` | G5: a grain hits a settled bed; needs the probe |
| `hopper.py` | G6: discharge of cylinders or cubes through a square opening of 5 d |
| `cost.py` | G7: time per step, 4000 cubes |
| `summary.py` | tables from the JSON files |

Every driver compares two builds by running once with each on `PYTHONPATH` and a `TAG` (`old`,
`new`). `PYTHONPATH` holds the dem build, the probe's build and a `peclet.geom` build (the cylinder
and the trilobe are exact CSG trees). Run host cases at `OMP_NUM_THREADS=1`: only then is a run
bitwise reproducible.
