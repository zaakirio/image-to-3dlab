# Character verification

The entry point is `python -m image_to_3dlab.character RECIPE --out DIRECTORY`.
Run the skill command to exercise the following paths with a new animated triangle fixture and a local licence record.

| Control in tests/test_character.py | Expected observation | Evidence |
| --- | --- | --- |
| test_retry_and_isolation | Reject a flip, choose candidate 1, keep the last good export on failure, then replace only the tip | CLI subprocess and file hashes |
| test_guardrails and test_busy_output | Empty view, invalid key, missing history and overlapping writer fail before publication | CLI subprocess |
| test_smoothing_and_cache_integrity and test_pinned_smoothing | Move the tip, pin unsafe triangles and reject an edited report | CLI and mesh checks |
| test_reuse_without_resculpting and test_overlapping_tints | Reuse frozen edits, match the GLB bytes, reject broken cache data and combine colour factors | CLI and Python checks |
| test_studio_once | Request the model, finish, rig and animation once for two runs | Real client with simulated Studio HTTP responses |

A Studio run with weights needs a separate check on the machine with Pixal3D and animation installed.
The test fixture cannot prove GPU inference, joint placement or face quality.
For a visual review compare the same character at rest with the same view centre and width at -45, 0 and 60 degrees.
Check the animation separately in the target viewer.
