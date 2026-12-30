"""Exercise the real recipe CLI using a tiny animated mesh and no model weights."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_to_3dlab.glb_turn import build_glb, parse_glb
from image_to_3dlab.roblox_export import _append


@pytest.fixture
def recipe(tmp_path):
    doc = dict(
        asset={"version": "2.0"},
        accessors=[],
        bufferViews=[],
        scene=0,
        scenes=[{"nodes": [0, 1]}],
        nodes=[{"mesh": 0, "skin": 0}, {}],
        skins=[{"joints": [1]}],
    )
    data = bytearray()

    def add(rows, kind="VEC3"):
        return _append(doc, data, np.array(rows), kind)

    attr = {
        "POSITION": add([[-1, -1, 0], [1, -1, 0], [0, 1, 0]]),
        "NORMAL": add([[0, 0, 1]] * 3),
        "WEIGHTS_0": add([[1, 0, 0, 0]] * 3, "VEC4"),
    }
    for label, raw, kind, component in [
        ("JOINTS_0", bytes(12), "VEC4", 5121),
        ("indices", bytes([0, 1, 2]), "SCALAR", 5121),
    ]:
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(data), byteLength=len(raw))
        )
        data.extend(raw)
        doc["accessors"].append(
            dict(
                bufferView=len(doc["bufferViews"]) - 1,
                componentType=component,
                count=3,
                type=kind,
            )
        )
        attr[label] = len(doc["accessors"]) - 1
    doc["meshes"] = [
        {"primitives": [{"attributes": attr, "indices": attr.pop("indices")}]}
    ]
    doc["animations"] = [
        dict(
            name="step",
            channels=[dict(sampler=0, target=dict(node=1, path="translation"))],
            samplers=[
                dict(input=add([0, 1], "SCALAR"), output=add([[0, 0, 0], [0, 1, 0]]))
            ],
        )
    ]
    doc["buffers"] = [{"byteLength": len(data)}]
    (tmp_path / "base.glb").write_bytes(build_glb(doc, data))
    (tmp_path / "base.provenance.json").write_text(
        json.dumps({"license": {"name": "Fixture"}})
    )
    return dict(
        base="base.glb",
        view=dict(center=[0, 0, 0], width=3),
        features={
            "tip": dict(
                center=[0, 1, 0],
                radii=[1, 1, 1],
                candidates=[dict(offset=[0, -3, 0]), dict(offset=[0, 0.1, 0])],
            ),
            "corners": dict(
                center=[1, -1, 0],
                radii=[0.5, 0.5, 0.5],
                mirror=True,
                candidates=[dict(tint=[1, 0.5, 0.25])],
            ),
        },
    )


def invoke(root, recipe, *args, error=None):
    path = root / "input.json"
    path.write_text(json.dumps(recipe))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "image_to_3dlab.character",
            str(path),
            "--out",
            str(root / "output"),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if error:
        assert result.returncode and error in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    current = json.loads((root / "output/current.json").read_text())
    folder = root / "output" / current["run"]
    assert Path(result.stdout.strip()) == folder / "character.glb"
    for name, digest in current["files"].items():
        assert sha256((folder / name).read_bytes()).hexdigest() == digest
    print(json.dumps(current))
    return folder, json.loads((folder / "report.json").read_text())


def test_retry_and_isolation(tmp_path, recipe):
    first, report = invoke(tmp_path, recipe)
    assert report["features"]["tip"]["choice"] == 1
    assert "flip" in report["features"]["tip"]["rejected"][0]
    assert report["features"]["corners"]["vertices"] == 2
    assert (
        json.loads((first / "character.provenance.json").read_text())["sources"][0][
            "license"
        ]["name"]
        == "Fixture"
    )
    image = np.asarray(Image.open(first / "angles.png"))
    assert all(part.std() > 5 for part in np.split(image, 3, axis=1))
    original = (tmp_path / "base.glb").read_bytes()
    doc, data = parse_glb(original)
    previous = (first / "character.glb").read_bytes()
    changed, binary = parse_glb(previous)
    for key in ["skins", "animations", "nodes"]:
        assert changed[key] == doc[key]
    assert binary.startswith(data)
    recipe["features"]["tip"]["candidates"] = [dict(offset=[0, -3, 0])]
    invoke(tmp_path, recipe, "--only", "tip", error="tip")
    assert (
        json.loads((tmp_path / "output/current.json").read_text())["run"] == first.name
    )
    recipe["features"]["tip"]["candidates"] = [dict(offset=[0, 0.22, 0])]
    second, report = invoke(tmp_path, recipe, "--only", "tip")
    assert report["features"]["corners"]["reused"]
    assert (second / "character.glb").read_bytes() != previous
    assert (first / "character.glb").read_bytes() == previous
    assert (tmp_path / "base.glb").read_bytes() == original
    recipe["features"]["corners"]["mirror"] = False
    invoke(tmp_path, recipe, "--only", "tip", error="corners")


def test_guardrails(tmp_path, recipe):
    invoke(tmp_path, recipe, "--only", "tip", error="current")
    recipe["view"]["center"] = [20, 10, 20]
    invoke(tmp_path, recipe, error="empty view")
    assert not (tmp_path / "output/current.json").exists()
    recipe["features"]["tip"]["raduis"] = 1
    invoke(tmp_path, recipe, error="raduis")


def test_studio_once(tmp_path, recipe, monkeypatch):
    from image_to_3dlab import character, mcp_server

    calls = []

    def post(studio, endpoint, data, files):
        assert endpoint == "api/chains"
        assert set(files) == {"file", "back_file"}
        calls.append(data)
        return {"id": "test"}

    def get(studio, endpoint):
        return {
            "api/catalog": {
                "backends": [{"kind": "3d", "id": "pixal3d", "state": "ready"}],
                "front_back": {"shape_ready": True},
            },
            "api/animate/models": {"installed": True, "presets": [{"id": "walk"}]},
            "api/chains/test": {"status": "done", "made": {"animated": "base.glb"}},
            "api/assets": {"assets": []},
        }[endpoint]

    monkeypatch.setattr(mcp_server.Studio, "get", get)
    monkeypatch.setattr(mcp_server.Studio, "post", post)
    monkeypatch.setattr(character, "__file__", str(tmp_path / "lab/character.py"))
    (tmp_path / "output").mkdir()
    for name in ("base.glb", "base.provenance.json"):
        (tmp_path / name).rename(tmp_path / "output" / name)
    recipe.pop("base")
    recipe["studio"] = dict(image="front.png", back="back.png", move="walk")
    for side in ["front.png", "back.png"]:
        Image.new("RGB", (4, 4)).save(tmp_path / side)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(recipe))
    for _ in range(2):
        character.run(path, tmp_path / "output")
    assert len(calls) == 1 and calls[0]["want"] == "character"
    assert calls[0]["engine"] == "pixal3d" and calls[0]["first_move"] == "walk"
    assert json.loads(calls[0]["steps"]) == ["model", "finished", "rigged", "animated"]
    next((tmp_path / "output").glob("studio-*/base.glb")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        character.run(path, tmp_path / "output")
    assert len(calls) == 1


def test_smoothing_and_cache_integrity(tmp_path, recipe):
    recipe["features"]["tip"]["candidates"] = [{"smooth": 1, "scale": [1, 1, 1]}]
    first, report = invoke(tmp_path, recipe)
    assert report["features"]["tip"]["shift"] == pytest.approx(1)
    (first / "report.json").write_text("{}")
    invoke(tmp_path, recipe, "--only", "tip", error="hash mismatch")


def test_busy_output(tmp_path, recipe):
    import fcntl

    out = tmp_path / "output"
    out.mkdir()
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        invoke(tmp_path, recipe, error="busy")
        assert not (out / "current.json").exists()
    invoke(tmp_path, recipe)


def test_pinned_smoothing(tmp_path, recipe):
    from image_to_3dlab.character import Candidate, Character, Feature

    part = Character((tmp_path / "base.glb").read_bytes()).parts[0]
    part.base = np.array(
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [-0.01, 0.99, 0], [0.01, 0.99, 0]],
        dtype="f",
    )
    part.points = part.base.copy()
    part.faces = np.array([[0, 1, 2], [2, 3, 4]])
    spec = Feature(
        center=(0.0, 1.0, 0.0), radii=(2.0, 3.0, 1.0), candidates=[Candidate(smooth=1)]
    )
    reason, shift = part.attempt(part.brush(spec), spec.candidates[0], None)
    assert not reason and shift > 0
    np.testing.assert_array_equal(part.points[2], part.base[2])
    assert part.points[0, 1] > -1


def test_reuse_without_resculpting(tmp_path, recipe, monkeypatch):
    from image_to_3dlab.character import run
    from image_to_3dlab.character_mesh import Surface

    first, _ = invoke(tmp_path, recipe)
    attempt = Surface.attempt

    def eyes_only(self, brush, option, limit):
        assert not option.smooth and option.tint == (1, 1, 1)
        return attempt(self, brush, option, limit)

    monkeypatch.setattr(Surface, "attempt", eyes_only)
    second = run(tmp_path / "input.json", tmp_path / "output", "tip")
    assert second.read_bytes() == (first / "character.glb").read_bytes()
    (second.parent / "patches.npz").write_bytes(b"corrupt")
    invoke(tmp_path, recipe, "--only", "tip", error="hash mismatch")


def test_overlapping_tints(tmp_path, recipe):
    from image_to_3dlab.character_mesh import Character

    recipe["features"]["shade"] = dict(
        center=[1, -1, 0], radii=[0.5] * 3, candidates=[dict(tint=[1, 0.5, 0.5])]
    )
    invoke(tmp_path, recipe)
    recipe["features"]["corners"]["candidates"] = [dict(tint=[1, 0, 1])]
    second, _ = invoke(tmp_path, recipe, "--only", "corners")
    result = Character((second / "character.glb").read_bytes())
    np.testing.assert_array_equal(result.parts[0].colors[1], [1, 0, 0.5])


def test_reversed_winding_lights_both_sides(tmp_path, recipe):
    from image_to_3dlab.character import View
    from image_to_3dlab.character_mesh import Character

    model = Character((tmp_path / "base.glb").read_bytes())
    model.doc["materials"] = [{"doubleSided": True}]
    part = model.parts[0]
    part.part["material"] = 0
    view = View.model_validate(recipe["view"], strict=False)
    first = np.asarray(model.angles(view, side=64))
    part.faces = part.faces[:, ::-1]
    part.normals *= -1
    second = np.asarray(model.angles(view, side=64))
    np.testing.assert_allclose(first, second, atol=1)


def test_packed_game_character(tmp_path, recipe):
    from io import BytesIO

    from image_to_3dlab.character_mesh import Character

    path = tmp_path / "base.glb"
    doc, binary = parse_glb(path.read_bytes())
    vertices = np.array(
        [
            [-32768, -32767, 0, 0, 0, 0, 32767, 0, 0, 0],
            [32767, -32767, 0, 0, 0, 0, 32767, 0, -1, 0],
            [0, 32767, 0, 0, 0, 0, 32767, 0, 0, -1],
        ],
        dtype="<i2",
    )
    part = doc["meshes"][0]["primitives"][0]
    doc["bufferViews"].append(
        {
            "buffer": 0,
            "byteOffset": len(binary),
            "byteLength": vertices.nbytes,
            "byteStride": 20,
        }
    )
    binary += vertices.tobytes()
    for name, offset, component, kind in [
        ("POSITION", 0, 5122, "VEC3"),
        ("NORMAL", 8, 5122, "VEC3"),
        ("TEXCOORD_0", 16, 5123, "VEC2"),
    ]:
        part["attributes"][name] = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": len(doc["bufferViews"]) - 1,
                "componentType": component,
                "type": kind,
                "count": 3,
                "normalized": True,
                "byteOffset": offset,
            }
        )
    buf = BytesIO()
    Image.new("RGB", (2, 2), (220, 88, 44)).save(buf, format="WEBP", lossless=True)
    doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(binary), "byteLength": len(buf.getvalue())}
    )
    binary += buf.getvalue()
    doc["images"] = [
        {"bufferView": len(doc["bufferViews"]) - 1, "mimeType": "image/webp"}
    ]
    doc["textures"] = [{"extensions": {"EXT_texture_webp": {"source": 0}}}]
    doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    part["material"] = 0
    doc["buffers"][0]["byteLength"] = len(binary)
    doc["extensionsUsed"] = doc["extensionsRequired"] = [
        "EXT_texture_webp",
        "KHR_mesh_quantization",
    ]
    path.write_bytes(build_glb(doc, binary))
    folder, _ = invoke(tmp_path, recipe)
    result = Character((folder / "character.glb").read_bytes())
    assert result.binary.startswith(binary)
    np.testing.assert_allclose(
        result.parts[0].points, [[-1, -1, 0], [1, -1, 0], [0, 1.1, 0]]
    )
    np.testing.assert_allclose(result.parts[0].uv, [[0, 0], [1, 0], [0, 1]])
    assert np.asarray(Image.open(folder / "angles.png"))[192, 576, 0] > 175
