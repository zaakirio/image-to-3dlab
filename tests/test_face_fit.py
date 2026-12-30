"""Public recipe behaviour on a procedural portrait, without game assets."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from image_to_3dlab.character import run
from image_to_3dlab.character_mesh import Character
from image_to_3dlab.glb_turn import build_glb
from image_to_3dlab.roblox_export import _append


def portrait():
    image = Image.new("RGB", (256, 256), (224, 166, 135))
    pen = ImageDraw.Draw(image)
    for x in (88, 168):
        pen.ellipse((x - 19, 87, x + 19, 110), fill="white", outline="black", width=2)
        pen.ellipse((x - 9, 90, x + 9, 108), fill="brown", outline="black", width=3)
    pen.ellipse((108, 158, 148, 171), fill="maroon")
    pen.line((116, 163, 140, 163), fill="white", width=4)
    return image


def test_landmarks_and_bad_pair():
    from image_to_3dlab.face_fit import landmarks

    art = np.asarray(portrait())
    result = landmarks(art, [(88, 98, 36, 9), (168, 98, 36, 10), (30, 148, 12, 4)])
    np.testing.assert_allclose(result.eyes, [[88, 98], [168, 98]], atol=4)
    assert 155 < result.mouth[1] < 175
    with pytest.raises(ValueError, match="eye"):
        landmarks(art, [(88, 98, 36, 9), (90, 160, 40, 9)])


def test_profile_uses_both_sides():
    from image_to_3dlab.face_fit import profile

    alpha = np.zeros((160, 160), np.uint8)
    alpha[:, 20:100] = 255
    alpha[75:89, 100:114] = 255
    rows = np.arange(50, 110)
    z = profile(alpha, alpha[:, ::-1], rows)
    assert z[32] - z[0] == pytest.approx(14, abs=1)
    with pytest.raises(ValueError, match="profile"):
        profile(alpha, np.zeros_like(alpha), rows)


def test_bad_reference_cannot_start_studio(tmp_path, monkeypatch):
    from image_to_3dlab import character

    monkeypatch.setattr(
        character, "studio_base", lambda *a: pytest.fail("started Studio")
    )
    Image.new("RGB", (150, 150)).save(tmp_path / "blank.png")
    path = tmp_path / "input.json"
    path.write_text(
        json.dumps({"studio": {"image": "blank.png", "move": "walk"}, "face": {}})
    )
    with pytest.raises(ValueError, match="eye"):
        run(path, tmp_path / "output")
    assert not (tmp_path / "output/current.json").exists()


def head(path):
    # A curved skinned grid. The reference differs from its dull vertex colours.
    n = 65
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    positions = np.stack(
        [x - 0.5, 1 - y, 0.15 - 0.36 * (x - 0.5) ** 2], axis=2
    ).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = (i[:, None] + np.array([0, n, 1, 1, n, n + 1])).reshape(-1, 3)
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [],
        "bufferViews": [],
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"skin": 0, "mesh": 0}, {}],
        "skins": [{"joints": [1]}],
    }
    data = bytearray()

    def add(a, kind="VEC3"):
        return _append(doc, data, np.asarray(a), kind)

    def integers(a, kind):
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(data), "byteLength": a.nbytes}
        )
        data.extend(a.tobytes())
        doc["accessors"].append(
            {
                "bufferView": len(doc["bufferViews"]) - 1,
                "componentType": 5123,
                "count": len(a),
                "type": kind,
            }
        )
        return len(doc["accessors"]) - 1

    colors = np.asarray(portrait().resize((n, n))).reshape(-1, 3) / 255
    attr = {
        "POSITION": add(positions),
        "COLOR_0": add((0.55 * colors + 0.45 * np.array([0.88, 0.65, 0.53])) ** 2.2),
        "NORMAL": add([[0, 0, 1]] * (n * n)),
        "WEIGHTS_0": add([[1, 0, 0, 0]] * (n * n), "VEC4"),
        "JOINTS_0": integers(np.zeros((n * n, 4), "<u2"), "VEC4"),
    }
    doc["meshes"] = [
        {
            "primitives": [
                {
                    "attributes": attr,
                    "indices": integers(faces.ravel().astype("<u2"), "SCALAR"),
                }
            ]
        }
    ]
    doc["animations"] = [
        {
            "name": "walk",
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
            "samplers": [
                {"input": add([0, 1], "SCALAR"), "output": add([[0, 0, 0], [0, 1, 0]])}
            ],
        }
    ]
    doc["buffers"] = [{"byteLength": len(data)}]
    path.write_bytes(build_glb(doc, data))
    path.with_suffix(".provenance.json").write_text('{"license":{"name":"Fixture"}}')


def test_export_scored_and_preserved(tmp_path, monkeypatch):
    from image_to_3dlab import face_fit

    base = tmp_path / "actor.glb"
    head(base)
    portrait().save(tmp_path / "front.png")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "base": "actor.glb",
                "face": {"front": "front.png"},
                "view": {"center": [0, 0.5, 0], "width": 1},
            }
        )
    )

    def boxes(rgb):
        size = len(rgb)
        return [
            (x * size / 256, 98 * size / 256, 36 * size / 256, 12) for x in [88, 168]
        ]

    monkeypatch.setattr(face_fit, "detect_eyes", boxes)
    out = tmp_path / "out"
    result = run(recipe, out)
    model = Character(result.read_bytes())
    original = Character(base.read_bytes())
    assert model.doc["animations"] == original.doc["animations"]
    assert model.doc["skins"] == original.doc["skins"]
    assert model.binary.startswith(original.binary)
    assert sum(len(s.faces) for s in model.parts) == len(original.parts[0].faces)
    report = json.loads((result.parent / "report.json").read_text())["face"]
    assert report["after"] < report["before"] and len(report["trials"]) >= 2
    assert (result.parent / "comparison.png").exists()
    current = (out / "current.json").read_bytes()
    monkeypatch.setattr(face_fit, "detect_eyes", lambda _: [])
    with pytest.raises(ValueError, match="eye"):
        run(recipe, out)
    assert (out / "current.json").read_bytes() == current


def test_picture_cli_rejects_bad_reference(tmp_path):
    import subprocess
    import sys

    blank = tmp_path / "blank.png"
    Image.new("RGB", (130, 130)).save(blank)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "image_to_3dlab.character",
            str(blank),
            "--base",
            str(tmp_path / "absent.glb"),
            "--out",
            str(tmp_path / "out"),
        ],
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert proc.returncode == 2 and "no reliable eye pair" in proc.stderr


def test_profile_depth_changes_real_geometry(tmp_path):
    from image_to_3dlab.face_fit import Frame, Marks, Reference, fit_shape

    path = tmp_path / "base.glb"
    head(path)
    model = Character(path.read_bytes())
    frame = Frame(np.array([0.0, 0.6, 0.15]), 0.31, 0.8, 0)
    target = 0.09 * np.exp(-(((np.linspace(0, 1.04, 101) - 0.47) / 0.17) ** 2))
    ref = Reference(
        np.asarray(portrait()),
        Marks(np.array([[88, 98], [168, 98]]), np.array([128, 162])),
        {},
        target,
    )
    part = model.parts[0]
    info = fit_shape(part, frame, ref)
    assert info["after"] < info["before"]
    assert np.max(part.points[:, 2] - part.base[:, 2]) > 0.01
    assert (part.points[:, :2] == part.base[:, :2]).all()
    assert not part.distortion(part.points, part.faces)[0].any()


def test_multi_view_input_and_wrong_direction(tmp_path, monkeypatch):
    from image_to_3dlab import face_fit

    monkeypatch.setattr(
        face_fit, "detect_eyes", lambda rgb: [(88, 98, 36, 9), (168, 98, 36, 10)]
    )
    portrait().save(tmp_path / "front.png")
    right = Image.new("RGBA", (256, 256))
    pen = ImageDraw.Draw(right)
    pen.rectangle((20, 0, 180, 255), fill="white")
    pen.ellipse((154, 125, 202, 150), fill="white")
    right.save(tmp_path / "right.png")
    right.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "left.png")
    ref = face_fit.read_reference(tmp_path, "front.png", "left.png", "right.png")
    assert 0.23 < ref.contour.max() < 0.32
    assert set(ref.hashes) == {"front", "left", "right"}
    with pytest.raises(ValueError, match="profile"):
        face_fit.read_reference(tmp_path, "front.png", "right.png", "left.png")
    with pytest.raises(ValueError, match="both profile"):
        face_fit.read_reference(tmp_path, "front.png", "left.png")


def test_picture_uses_studio_and_rolls_back_no_improvement(tmp_path, monkeypatch):
    from image_to_3dlab import character, face_fit

    model = tmp_path / "base.glb"
    head(model)
    front = tmp_path / "portrait.png"
    portrait().save(front)

    def create(spec, root, out, only):
        assert spec.image == str(front) and spec.move == "walk"
        return model.read_bytes(), [{"license": {"name": "Fixture"}}]

    monkeypatch.setattr(character, "studio_base", create)
    monkeypatch.setattr(
        face_fit, "detect_eyes", lambda rgb: [(88, 98, 36, 9), (168, 98, 36, 10)]
    )
    monkeypatch.setattr(
        face_fit,
        "head_view",
        lambda _: character.View(center=(0.0, 0.5, 0.0), width=1.0),
    )
    out = tmp_path / "run"
    result = run(front, out, move="walk")
    receipt = json.loads((result.parent / "character.provenance.json").read_text())
    assert receipt["components"][0]["component"] == "haarcascade_eye.xml"
    assert receipt["reference_sha256"]["front"] == character.digest(front.read_bytes())
    pointer = (out / "current.json").read_bytes()
    monkeypatch.setattr(face_fit, "error", lambda *a: 1.0)
    with pytest.raises(ValueError, match="no candidate improved"):
        run(front, out, move="walk")
    assert (out / "current.json").read_bytes() == pointer


def test_lower_vote_second_face_and_nose_shadow():
    from image_to_3dlab.face_fit import landmarks

    art = np.asarray(portrait()).copy()
    eyes = [(88, 98, 36, 90), (168, 98, 36, 80)]
    with pytest.raises(ValueError, match="ambiguous"):
        landmarks(art, eyes + [(300, 98, 36, 20), (380, 98, 36, 20)])
    art[145:150, 100:157] = 0
    assert landmarks(art, eyes).mouth[1] > 155


def test_sideways_rig_does_not_rotate_skeleton(tmp_path, monkeypatch):
    from image_to_3dlab import face_fit
    from image_to_3dlab.character import View

    path = tmp_path / "base.glb"
    head(path)
    model = Character(path.read_bytes())
    part = model.parts[0]
    part.points = part.base[:, [2, 1, 0]] * [1, 1, -1]
    part.points = part.points.astype("f")
    model = Character(model.export())
    points = model.parts[0].points.copy()
    view = View(center=(0.0, 0.5, 0.0), width=1.0)

    def boxes(rgb):
        if rgb[200, 180, 0] > 220:
            return []
        return [(176, 196, 72, 16), (336, 196, 72, 18)]

    monkeypatch.setattr(face_fit, "detect_eyes", boxes)
    frame = face_fit.locate(model, view)
    assert frame.yaw == 90
    np.testing.assert_array_equal(points, model.parts[0].points)
    np.testing.assert_allclose(
        frame.local(frame.origin + [0.0, 0.0, -frame.scale]), [1, 0, 0], atol=1e-6
    )


def test_single_roll_solution(tmp_path, monkeypatch):
    from image_to_3dlab import face_fit

    portrait().rotate(20).save(tmp_path / "tilted.png")
    pair = [(88, 98, 36, 16), (168, 98, 36, 16)]
    results = iter([[], pair, [], [], pair, pair])
    monkeypatch.setattr(face_fit, "detect_eyes", lambda _: next(results))
    assert face_fit.read_reference(tmp_path, "tilted.png").roll == -20
    with pytest.raises(face_fit.NoEyePair):
        face_fit.read_reference(tmp_path, "tilted.png")


def test_face_atlas_keeps_detail_maps(tmp_path):
    from image_to_3dlab import face_fit
    from image_to_3dlab.character import View

    path = tmp_path / "base.glb"
    head(path)
    model = Character(path.read_bytes())
    doc = model.doc
    part = model.parts[0]
    output = bytearray(model.binary)
    coords = part.points[:, :2] + [0.5, 0]
    uv = _append(doc, output, coords, "VEC2")
    part.part["attributes"]["TEXCOORD_0"] = uv
    part.part["material"] = 0
    doc["materials"] = [
        {
            "normalTexture": {"index": 0},
            "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 1}},
        }
    ]
    doc["textures"] = [{"source": 0}, {"source": 0}]
    doc["buffers"][0]["byteLength"] = len(output)
    frame = face_fit.Frame(np.array([0, 0.6, 0.15]), 0.31, 0.8, 0)
    data = build_glb(doc, bytes(output))
    projected, chosen, feather = face_fit.projection(
        Character(data), frame, View(center=(0, 0.5, 0), width=1), 256
    )
    assert feather.min() == 0 and feather.max() == 1
    data = face_fit.paint(data, frame, projected, chosen, np.asarray(portrait()))
    result = Character(data)
    mat = result.doc["materials"][-1]
    assert mat["normalTexture"] == {"index": 0}
    assert mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] == {"index": 1}
    assert mat["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] == 1
    assert result.parts[-1].part["attributes"]["TEXCOORD_0"] == uv
    assert not np.allclose(result.parts[-1].uv, coords)


def test_occluded_skin_keeps_its_material():
    from image_to_3dlab.face_fit import visible_triangles

    front = np.array([[0.15, 0.15, 1], [0.85, 0.15, 1], [0.5, 0.85, 1]])
    hidden = front - [0, 0, 0.4]
    triangles = np.stack([hidden, front])
    np.testing.assert_array_equal(visible_triangles(triangles, 128)[0], [False, True])


def test_shallow_overlap_does_not_punch_holes_in_feature():
    from image_to_3dlab.face_fit import visible_triangles

    front = np.array([[0.15, 0.15, 1], [0.85, 0.15, 1], [0.5, 0.85, 1]])
    overlap = front - [0, 0, 0.001]
    overlap[0, 0] -= 0.1
    triangles = np.stack([overlap, front])
    np.testing.assert_array_equal(visible_triangles(triangles, 128)[0], [True, True])
