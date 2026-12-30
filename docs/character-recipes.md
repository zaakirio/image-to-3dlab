# Character recipes

Run a character recipe to sculpt an animated GLB and inspect three views.
Each named feature has a brush and an ordered list of candidates.
You can try new eyes without repeating generation, rigging or any other brush.

## Fit a face from artwork

Start with one upright, front-facing picture of one character.
Use a full-body picture if you need Studio to build the rig.
For an existing rig, a detailed portrait also works.

```sh
# Generate a new character using local Studio and an installed move.
uv run python -m image_to_3dlab.character hero.png --move walk_woman --out output/new

# Fit a portrait to an existing animated GLB and its hero.provenance.json.
uv run python -m image_to_3dlab.character front.png --base hero.glb --out output/fit

# Add two profile silhouettes for nose and lip depth.
uv run python -m image_to_3dlab.character front.png --base hero.glb \
  --left left.png --right right.png --out output/profiles
```

The first command requires the [local Studio setup](#start-with-pictures).
The other commands use CPU processing and the eye detector bundled with OpenCV.
No command provisions a cloud GPU.
The GLB requirements are under [Start with a rig](#start-with-a-rig).

Use transparent PNGs with the nose pointing left in the left picture and right in the right picture.
Match the front picture's canvas, scale and eye height.
Keep hair, hands and accessories clear of the nose outline.
The profile fit uses the average of both outlines from the bridge to below the lips.
The front picture provides colour and feature detail.

You can also add a face pass to a JSON recipe.
With a Studio input, use an empty `face` object to reuse the front picture.
For an existing rig, use the following format.

```json
{
  "base": "actor.glb",
  "face": {"front": "front.png", "left": "left.png", "right": "right.png"}
}
```

Omit both profile fields for a front-only fit.
The command looks for an eye pair and a mouth on the artwork before starting Studio.
It then searches the top of the mesh for the same landmarks and locates the nose surface.
For a tall hat or a cropped mesh, supply a `view` centred on the face to change the search area.
Keep the central facial features on one continuous skinned primitive with Y up.
The fitter tries cameras on +Z, +X, -X and -Z in order until it finds an eye pair.
The skeleton stays in game coordinates.
For one portrait without profiles, it also tries to correct a tilt by 20 degrees in either direction when the upright search finds no pair.
It requires one clear result and rejects competing pairs.
Turned poses, unusual eye shapes, multiple faces and an indistinct mouth can prevent detection.
Try a clear frontal drawing if the fit fails.

The command tests four mesh adjustments for mouth height and optional profile depth.
It rejects unsafe triangles and keeps the best measured shape, including the original if needed.
It maps the artwork onto existing triangles and renders two texture strengths from the exported GLBs.
The output retains the original skin and animation.
The face has a fixed expression.
The face material adds a base colour atlas and keeps the existing UVs for normal and roughness maps.
The fitter leaves hidden triangles on their original material and fades the paint near occlusion boundaries.
Inspect hair, glasses and the corners of the mouth at close range.
A drawing can still cast markings onto visible surfaces that do not match the outline.

Open `comparison.png` to see the aligned drawing, previous render and selected render from left to right.
Check the textured result from other directions in `angles.png` and in a moving GLB viewer.
The face section of `report.json` records rejected shapes and trial scores.
Shape error measures mouth height and optional profile differences in eye separations.
Image error measures mean absolute RGB differences in the aligned front view, weighted toward the centre of facial features.
Lower is better for both.
The comparison uses the same drawing that supplies texture, so it cannot independently measure identity or animation quality.

If neither candidate improves on the input render, the current selection stays unchanged.
The face pass runs after any manual brushes.
Run manual `--only` edits in their own output directory and use the accepted GLB as the input for a separate automatic fit.

## Verify game movement

Use the exact original rig and the fitted GLB whose path the command printed.

```sh
uv run python -m image_to_3dlab.motion_check hero.glb output/fit/RUN_ID/character.glb > motion.json
```

The check compares triangles, skin weights, joints, inverse bind matrices and animation data.
It samples edited vertices and unchanged vertices across the skeleton at the union of each clip's key times.
It fails on a frozen sample, a changed animation or drift of at least one micrometre on an unchanged sample.
Check the vertex counts, clip duration and endpoint offset in the JSON report.
For joints named LeftFoot, RightFoot or corresponding toe joints, the contact estimate uses horizontal travel of vertices close to the floor.
Use this estimate to inspect an in-place walk with the game controller.
It cannot measure foot sliding in the game without the controller speed and terrain.

Use a single skin with at most four influences, distinct clip names, and STEP or LINEAR translation, rotation and scale tracks.
The check assumes glTF metres and Y up.
It does not evaluate morph targets, judge gait quality or create new moves.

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
Use an animated GLB with one skinned mesh, indexed triangles, normals and embedded images.
The fitter reads separate or interleaved attributes, float or normalized integer positions and embedded WebP textures.
Unpack compressed geometry and expand sparse attributes before use.
Brush centres use mesh coordinates and mirror across X.
The manual preview faces +Z.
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
