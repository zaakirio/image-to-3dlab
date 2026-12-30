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

## Reference fitting

The same skill command runs the following controls in `tests/test_face_fit.py`.

| Control | Expected observation | Evidence |
| --- | --- | --- |
| test_landmarks_and_bad_pair and test_picture_cli_rejects_bad_reference | Reject misaligned eyes and a blank photo before reading a GLB | Python and CLI subprocess |
| test_profile_uses_both_sides and test_multi_view_input_and_wrong_direction | Match mirrored contours and reject reversed or missing sides | Python with synthetic cutouts |
| test_profile_depth_changes_real_geometry | Reduce profile error and change depth without flipped triangles | Skinned grid |
| test_export_scored_and_preserved | Lower image error on a reloaded GLB, retain motion bytes and preserve the last export on failure | Python export with supplied eye boxes |
| test_bad_reference_cannot_start_studio and test_picture_uses_studio_and_rolls_back_no_improvement | Reject blank art before Studio, use the front image and keep the last selection on equal scores | Simulated Studio boundary |

The lighting control `test_reversed_winding_lights_both_sides` also checks the same triangle from both sides in the CPU renderer.
For a real CLI check, follow the existing rig commands in [the guide](../../../docs/character-recipes.md#fit-a-face-from-artwork) with private artwork and its animated GLB.
Use separate output directories for the front picture alone and for the aligned profiles.
Inspect the raw detection on the images, the before and after score, the selected mesh in motion and the file hashes in current.json.
Check that a turned or blank picture with no eye pair leaves the pointer byte-identical.
Record the source revision, rig, triangle count, clips and GLB validator result alongside the proof.
A front-view score is a measurement against the input artwork and cannot prove artistic quality.

## Game characters

Run the same skill command for these controls.

| Control | Expected observation |
| --- | --- |
| test_packed_game_character | Read interleaved, normalized positions and an embedded WebP texture |
| test_single_roll_solution and test_lower_vote_second_face_and_nose_shadow | Require one tilt solution, reject two faces and skip nose shadows |
| test_sideways_rig_does_not_rotate_skeleton | Find eyes along +X and leave mesh positions unchanged |
| test_face_atlas_keeps_detail_maps, test_occluded_skin_keeps_its_material and test_shallow_overlap_does_not_punch_holes_in_feature | Keep existing UVs and distinguish shallow folds from hidden triangles |
| test_motion_cli and test_frozen_walk | Accept the edit, detect one centimetre of changed motion and reject a frozen clip |

Run [the movement check](../../../docs/character-recipes.md#verify-game-movement) for each private pair.
Compare the two file hashes with the original and exported GLBs.
Inspect walk and idle from matching angles and phases when both clips exist.
Record sampled body drift and any visible artefacts separately.
