"""Local sculpt brushes and orthographic proofs for animated GLBs."""

from functools import cached_property
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix

from .glb_turn import build_glb, parse_glb
from .photo_paint import rasterize
from .roblox_export import _append, _view_bytes


def vertex_array(doc, binary, index):
    """Read plain or interleaved glTF attributes within their declared buffer view."""
    spec = doc["accessors"][index]
    if "sparse" in spec:
        raise ValueError("sparse attributes are unsupported")
    view = doc["bufferViews"][spec["bufferView"]]
    if view.get("buffer", 0) != 0 or "EXT_meshopt_compression" in view.get(
        "extensions", {}
    ):
        raise ValueError("use an uncompressed embedded mesh")
    dtype = np.dtype(
        {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[
            spec["componentType"]
        ]
    )
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[spec["type"]]
    start = view.get("byteOffset", 0)
    stride = view.get("byteStride", width * dtype.itemsize)
    if start < 0 or stride < width * dtype.itemsize or spec["count"] <= 0:
        raise ValueError("invalid vertex layout")
    array = np.ndarray(
        (spec["count"], width),
        dtype,
        buffer=memoryview(binary)[start : start + view["byteLength"]],
        offset=spec.get("byteOffset", 0),
        strides=(stride, dtype.itemsize),
    )
    if spec.get("normalized"):
        return np.maximum(-1.0, array.astype("f") / np.iinfo(dtype).max)
    return array


def cross(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


class Surface:
    def __init__(self, doc, binary, part):
        self.part = part
        attr = part["attributes"]
        if (
            part.get("mode", 4) != 4
            or "indices" not in part
            or "WEIGHTS_0" not in attr
            or "JOINTS_0" not in attr
        ):
            raise ValueError("use indexed, skinned triangles")

        def read(index):
            return vertex_array(doc, binary, index)

        self.base = read(attr["POSITION"])
        if self.base.dtype != np.float32 or not np.isfinite(self.base).all():
            raise ValueError("positions must be finite floats")
        self.points = self.base.copy()
        self.faces = read(part["indices"]).reshape(-1, 3)
        self.normals = read(attr["NORMAL"]).copy()
        self.colors = (
            read(attr["COLOR_0"]).copy()
            if "COLOR_0" in attr
            else np.ones_like(self.base)
        )
        material = doc["materials"][part["material"]] if "material" in part else {}
        texture = material.get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
        coords = f"TEXCOORD_{texture.get('texCoord', 0)}"
        self.uv = read(attr[coords]) if coords in attr else None
        self.tinted = False

    @cached_property
    def welded(self):
        # UV islands split coincident vertices. Move them together to keep seams closed.
        return np.unique(self.base, axis=0, return_inverse=True)

    @cached_property
    def neighbours(self):
        points, inverse = self.welded
        faces = inverse[self.faces]
        i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
        matrix = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(points),) * 2)
        matrix = matrix + matrix.T
        return matrix.multiply(1 / np.maximum(matrix.sum(axis=1), 1)).tocsr()

    def brush(self, feature):
        sign = np.ones_like(self.base)
        if feature.mirror:
            sign[self.base[:, 0] < 0, 0] = -1
        local = self.base * sign - feature.center
        r2 = np.sum((local / feature.radii) ** 2, axis=1)
        mask = r2 < 1
        if not mask.any() or (feature.mirror and len(np.unique(sign[mask, 0])) < 2):
            raise ValueError("brush missed the surface or its mirrored half")
        faces = self.faces[mask[self.faces].any(axis=1)]
        return mask, local[mask], sign[mask], (1 - r2[mask, None]) ** 2, faces

    def distortion(self, trial, faces):
        before = cross(self.base, faces)
        area = np.linalg.norm(before, axis=1)
        valid = area > 0
        after = cross(trial, faces)
        flip = (((before * after).sum(axis=1) <= 0) & valid) | ~np.isfinite(after).all(
            axis=1
        )
        new_area = np.linalg.norm(after, axis=1)
        stretched = ((new_area < area * 0.25) | (new_area > area * 4)) & valid
        bad = flip | stretched
        reason = (
            "triangle flip or collapse"
            if flip.any()
            else "triangle area outside 0.25 to 4 times the original"
        )
        return bad, reason

    def attempt(self, brush, option, limit):
        mask, local, sign, weight, faces = brush
        delta = sign * (local * (np.array(option.scale) - 1) + option.offset) * weight
        trial = self.points.copy()
        trial[mask] += delta
        if option.smooth:
            points, inverse = self.welded
            active = inverse[mask]
            neighbours = self.neighbours[active]
            smoothed = points.copy()
            for _ in range(option.smooth):
                smoothed[active] += (
                    0.5 * weight * (neighbours @ smoothed - smoothed[active])
                )
            unsmoothed = trial.copy()
            trial[mask] += smoothed[active] - points[active]

        # When smoothing pin the full seam of each risky triangle and recheck
        # its neighbours. Reject if the underlying sculpt itself is unsafe.
        for _ in range(9):
            bad, reason = self.distortion(trial, faces)
            if not bad.any():
                break
            if not option.smooth:
                return reason, 0
            pins = np.isin(inverse, inverse[faces[bad]])
            trial[pins] = unsmoothed[pins]
        else:
            return reason, 0
        shift = float(np.linalg.norm(trial[mask] - self.points[mask], axis=1).max())
        if limit is not None and shift > limit:
            return f"shift {shift:.6g} exceeds {limit}", shift
        self.points = trial
        return None, shift

    def write(self, doc, output):
        attr = self.part["attributes"]

        def attribute(values):
            index = _append(doc, output, values, f"VEC{values.shape[1]}")
            doc["bufferViews"][-1]["target"] = 34962
            return index

        if self.tinted:
            attr["COLOR_0"] = attribute(self.colors)
        moved = (self.points != self.base).any(axis=1)
        if not moved.any():
            return
        _, inverse = self.welded
        faces = inverse[self.faces]
        affected = np.unique(faces[moved[self.faces].any(axis=1)])
        normals = np.zeros((inverse.max() + 1, 3))
        face_normal = cross(self.points, self.faces)
        for corner in faces.T:
            np.add.at(normals, corner, face_normal)
        length = np.linalg.norm(normals, axis=1)
        mask = np.isin(inverse, affected) & (length[inverse] > 0)
        ids = inverse[mask]
        self.normals[mask] = normals[ids] / length[ids, None]
        attr["POSITION"] = attribute(self.points)
        attr["NORMAL"] = attribute(self.normals)


class Character:
    def __init__(self, data):
        doc, binary = parse_glb(data)
        self.doc, self.binary = doc, binary
        if (
            len(doc["meshes"]) != 1
            or len(doc["buffers"]) != 1
            or "uri" in doc["buffers"][0]
        ):
            raise ValueError("use a single mesh with embedded buffers")
        if not doc.get("animations") or not doc.get("skins"):
            raise ValueError("expected an animated rig")
        nodes = [n for n in doc["nodes"] if n.get("mesh") == 0]
        if len(nodes) != 1 or "skin" not in nodes[0]:
            raise ValueError("expected one skinned mesh node")
        joints = set(doc["skins"][nodes[0]["skin"]]["joints"])
        self.clips = []
        for clip in doc["animations"]:
            if not any(c["target"].get("node") in joints for c in clip["channels"]):
                raise ValueError("clip does not animate the rig")
            self.clips.append(clip.get("name", ""))
        self.parts = [Surface(doc, binary, p) for p in doc["meshes"][0]["primitives"]]

    def export(self):
        output = bytearray(self.binary)
        for part in self.parts:
            part.write(self.doc, output)
        self.doc["buffers"][0]["byteLength"] = len(output)
        return build_glb(self.doc, bytes(output))

    def angles(self, view, side=384, *, degrees=(-45, 0, 60), lit=True):
        textures = {}
        photos = []
        for angle in degrees:
            a = np.radians(angle)
            rotation = np.array(
                [[np.cos(a), 0, np.sin(a)], [0, -1, 0], [-np.sin(a), 0, np.cos(a)]]
            )
            triangles = np.concatenate(
                [
                    ((part.points - view.center) @ rotation)[part.faces]
                    for part in self.parts
                ]
            )
            xy = side * (0.5 + triangles[:, :, :2] / view.width)
            face, bary = rasterize(xy, -triangles[:, :, 2], (side, side), chunk=128)
            if (face < 0).all():
                raise ValueError(f"empty view at {angle} degrees")
            image = np.full((side, side, 3), [242, 237, 226], dtype=np.uint8)
            start = 0
            for part in self.parts:
                pixels = (face >= start) & (face < start + len(part.faces))
                indices = part.faces[face[pixels] - start]
                start += len(part.faces)
                if not pixels.any():
                    continue

                def interpolate(values, weights=bary[pixels], corners=indices):
                    return np.einsum("ni,nij->nj", weights, values[corners])

                mat = (
                    self.doc["materials"][part.part["material"]]
                    if "material" in part.part
                    else {}
                )
                pbr = mat.get("pbrMetallicRoughness", {})
                color = (
                    interpolate(part.colors)[:, :3]
                    * pbr.get("baseColorFactor", [1] * 4)[:3]
                )
                if "baseColorTexture" in pbr:
                    texture = self.doc["textures"][pbr["baseColorTexture"]["index"]]
                    index = texture.get("extensions", {}).get(
                        "EXT_texture_webp", texture
                    )["source"]
                    if index not in textures:
                        data = _view_bytes(
                            self.doc,
                            self.binary,
                            self.doc["images"][index]["bufferView"],
                        )
                        textures[index] = np.asarray(
                            Image.open(BytesIO(data)).convert("RGB")
                        )
                    tex = textures[index]
                    uv = ((interpolate(part.uv) % 1) * tex.shape[1::-1]).astype(int)
                    color *= (tex[uv[:, 1], uv[:, 0]] / 255) ** 2.2
                if lit:
                    normals = interpolate(part.normals) @ rotation
                    if mat.get("doubleSided"):
                        # Pixel Y points down, so front triangles wind clockwise here.
                        a, b, c = triangles[face[pixels]].transpose(1, 0, 2)
                        back = np.cross(b - a, c - a)[:, 2] > 0
                        normals[back] *= -1
                    light = normals @ [-0.4, -0.55, 0.72]
                    color *= 0.57 + 0.55 * np.maximum(light[:, None], 0)
                image[pixels] = 255 * np.clip(color, 0, 1) ** (1 / 2.2)
            photos.append(image)
        return Image.fromarray(np.hstack(photos))
