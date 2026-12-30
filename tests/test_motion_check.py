import json
import struct
import subprocess
import sys

import pytest
from test_face_fit import head

from image_to_3dlab.character_mesh import Character
from image_to_3dlab.glb_turn import build_glb


def test_motion_cli(tmp_path):
    path = tmp_path / "base.glb"
    head(path)
    model = Character(path.read_bytes())
    model.parts[0].points[100, 2] += 0.01
    out = tmp_path / "fit.glb"
    out.write_bytes(model.export())
    cmd = [sys.executable, "-m", "image_to_3dlab.motion_check", str(path), str(out)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["changed_vertices"] == 1
    assert report["clips"]["walk"]["max_body_drift_m"] == 0
    assert report["clips"]["walk"]["max_edited_travel_m"] == 1
    model = Character(out.read_bytes())
    item = model.doc["animations"][0]["samplers"][0]["output"]
    offset = model.doc["bufferViews"][model.doc["accessors"][item]["bufferView"]][
        "byteOffset"
    ]
    binary = bytearray(model.binary)

    struct.pack_into("<f", binary, offset, 0.01)
    out.write_bytes(build_glb(model.doc, bytes(binary)))
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert run.returncode == 2 and "animation differs" in run.stderr


def test_frozen_walk(tmp_path):
    from image_to_3dlab.motion_check import audit

    path = tmp_path / "base.glb"
    head(path)
    model = Character(path.read_bytes())
    sampler = model.doc["animations"][0]["samplers"][0]
    target = model.doc["accessors"][sampler["output"]]
    offset = model.doc["bufferViews"][target["bufferView"]]["byteOffset"]
    binary = bytearray(model.binary)
    binary[offset : offset + 24] = bytes(24)
    path.write_bytes(build_glb(model.doc, bytes(binary)))
    with pytest.raises(ValueError, match="frozen"):
        audit(path, path)
