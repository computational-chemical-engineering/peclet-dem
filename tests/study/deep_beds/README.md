# Deep beds and dense flow under gravity: study drivers

Instruments, not gates of the test battery (the gates are `tests/python/test_deep_bed.py`). Results
and limits: `docs/deep_beds.md`. Arguments are `key=value`; `hertz=5e6` runs the same scene with
`step_hertz` as the check from outside, `seed=1..3` are the three starts.

| file | what |
|---|---|
| `scene.py` | the scene: spheres in a container given as a signed distance, both engines |
| `column.py` | a loose lattice falls into a bed: height, packing, overlap, rest |
| `hopper.py` | grains per time through a square opening in the floor |
| `drum.py` | a drum one third full: slope and speed; `ribs=24 turns=gravity` for a ribbed one |
