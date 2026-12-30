# Character recipes

Run a character recipe to sculpt an animated GLB and inspect three views.
Each named feature has a brush and an ordered list of candidates.
You can try new eyes without repeating generation, rigging or any other brush.

## Start with a rig

Use Linux or macOS and the project's Python 3.11 environment.
From the project root, run these commands with a recipe and its input files in a private folder.

```sh
uv run python -m image_to_3dlab.character characters/demo/recipe.json --out output/demo
uv run python -m image_to_3dlab.character characters/demo/recipe.json --out output/demo --only eyes
```

The first command prints the path to the exported GLB.
Change the eye candidates in the original recipe before running the second command.
Keep the same output directory to reuse the accepted edits.
The input paths below are relative to the recipe file.

```json
{
  "base": "actor.glb",
  "view": {"center": [0, 0.9, 0], "width": 2},
  "features": {
    "eyes": {
      "primitive": 0,
      "center": [0.04, 1.65, 0.08],
      "radii": [0.03, 0.02, 0.03],
      "mirror": true,
      "min_vertices": 20,
      "max_shift": 0.003,
      "candidates": [
        {"offset": [0, 0, 0.004]},
        {"offset": [0, 0, 0.002], "scale": [1.05, 1.1, 1]}
      ]
    }
  }
}
```

The example dimensions illustrate a metre-scale character.
Start with an empty `features` object to check the crop and find the brush positions on your own mesh.
Use an animated GLB with one skinned mesh, indexed triangles, normals, float positions, plain separate attribute buffers and embedded images.
The renderer uses mesh space with Y up and Z toward the front.
Supply `actor.provenance.json` beside the base or list the licence records in `"sources": ["body.provenance.json", "head.provenance.json"]`.
All source terms still apply to the export.

## Start with pictures

For a private experiment, replace `base` and `sources` with the following field.

```json
"studio": {"image": "front.png", "back": "back.png", "move": "walk_woman"}
```

The back picture is optional.
Use a move ID available in your local Studio.
Install Pixal3D, rigging and animation in Studio first, including the multi-view weights when you supply a back picture.
Run in the same checkout as Studio so the command can read its output files.
Studio builds, finishes, rigs and animates the character.
The command caches the animated base by image content and move, even if a later sculpt fails.
Use a fresh output directory to request another generation.
A new mesh needs its own brush positions.
This command does not rent hardware or call a paid image service.

## Tune the features

Give each feature a distinct name and select its zero-based mesh primitive.
Set the centre and radii of an ellipsoid in mesh units.
The effect fades to zero at the boundary.
For paired features, put the centre on the positive X side and set `mirror` to true.
Use a separate brush for each eyelid, brow, lip, hair or garment detail you want to control independently.

Each candidate can combine a three-axis `offset`, positive `scale`, 0 to 100 `smooth` passes and an RGB `tint` multiplier from 0 to 1.
Smoothing keeps vertices fixed where a change would damage a triangle.
The first candidate that passes wins.
The checks cover the vertex count, optional movement limit, flipped triangles and triangle areas below a quarter or above four times the original.
They cannot judge likeness, expression or self-intersections.

## Inspect a run

Open `angles.png` next to the GLB for a shaded rest pose at -45, 0 and 60 degrees.
The preview approximates materials and omits animation and lighting effects.
Use a GLB viewer to inspect motion.
The exporter appends edited attributes to preserve the original rig and motion bytes.
A validator may report unused original attributes.

The run also contains the recipe snapshot, source licences, accepted vertex edits and a report with zero-based choices and rejection reasons.
The working recipe stays beside the original inputs.
The `current.json` file points to the last complete run and records its file hashes.
A failed attempt leaves that selection unchanged.
With `--only`, keep the base, feature order, primitive assignments and other settings fixed.
The command reuses saved edits in order and checks the combined shape where brushes overlap.
Keep the current directory and its patch file for future edits.
Older runs remain on disk until you remove them.
