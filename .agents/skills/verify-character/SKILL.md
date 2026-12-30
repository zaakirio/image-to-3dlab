---
name: verify-character
description: Verify character recipe retries, isolated edits, and animated GLB export on Linux or macOS.
---

Read [FEATURES.md](FEATURES.md) and run from the project root.
Use the project Python 3.11 environment with development dependencies.
A clean checkout can use `uv sync --frozen` first.
The test command itself needs no model weights, credentials, Studio process or GPU.

```sh
set -eu
proof=$(mktemp -d)
printf 'Proof directory %s\n' "$proof"
git rev-parse HEAD > "$proof/revision"
git status --short >> "$proof/revision"
.venv/bin/python -m pytest -q -s --basetemp="$proof/fixture" tests/test_character.py tests/test_face_fit.py tests/test_motion_check.py > "$proof/result.txt" 2>&1 || { cat "$proof/result.txt" && exit 1; }
tail -1 "$proof/result.txt"
rm -r "$proof/fixture"
test -s "$proof/result.txt"
```

Expect all tests to pass and the output to contain a run ID and file hashes for each successful CLI invocation.
Keep the revision and result files together outside the checkout.
The CLI tests wait for each child to exit and use a 30 second timeout.
For real face fitting, follow the front picture and profile controls in FEATURES.md.
For a real asset, record the recipe, base and GLB hashes plus comparable views with the same crop and lighting.
