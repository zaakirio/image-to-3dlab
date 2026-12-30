"""Fit portrait detail to the existing skinned surface in mesh space."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d

from .character_mesh import Character
from .glb_turn import build_glb
from .photo_paint import rasterize
from .roblox_export import _append


@dataclass
class Marks:
    eyes: np.ndarray
    mouth: np.ndarray

    @property
    def middle(self):
        return self.eyes.mean(axis=0)

    @property
    def span(self):
        return self.eyes[1, 0] - self.eyes[0, 0]


EYES = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"


def detect_eyes(rgb):
    cascade = cv2.CascadeClassifier(str(EYES))
    if cascade.empty():
        raise ValueError("install OpenCV with its bundled eye cascade")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes, weights = cascade.detectMultiScale2(
        gray, scaleFactor=1.07, minNeighbors=4, minSize=(14, 14)
    )
    return [
        (x + w / 2, y + h / 2, w, int(v))
        for (x, y, w, h), v in zip(boxes, weights, strict=True)
    ]


class NoEyePair(ValueError):
    """Only a missing pair warrants another camera angle."""


def landmarks(rgb, boxes):
    """Choose a supported pair, then search below it for a horizontal lip or tooth edge."""
    pairs = []
    for a, b in combinations(sorted(boxes), 2):
        span = b[0] - a[0]
        if (
            min(a[3], b[3]) >= 6
            and 0.65 < a[2] / b[2] < 1.55
            and 0.95 * max(a[2], b[2]) < span < 2.8 * min(a[2], b[2])
            and abs(a[1] - b[1]) < 0.18 * span
            and max(a[1], b[1]) + 1.08 * span < len(rgb)
        ):
            pairs.append((min(a[3], b[3]), a, b))
    if not pairs:
        raise NoEyePair(
            "no reliable eye pair, use one upright frontal picture with both eyes visible"
        )
    votes, a, b = max(pairs)
    if any(
        v >= min(12, votes * 0.6) and l not in (a, b) and r not in (a, b)
        for v, l, r in pairs
    ):
        raise ValueError("ambiguous eye pairs, crop to a single face")
    eyes = np.array([a[:2], b[:2]], float)
    mid = eyes.mean(0)
    span = b[0] - a[0]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    x, y = np.round(mid).astype(int)
    width = int(0.29 * span)
    lo, hi = int(y + 0.61 * span), int(y + 1.07 * span)
    strip = gray[lo:hi, x - width : x + width + 1]
    contrast = strip.std(axis=1) + abs(strip.mean(axis=1) - np.median(strip))
    contrast = gaussian_filter1d(contrast, max(1, 0.035 * span))
    if contrast.max() < 6:
        raise ValueError("no distinct mouth below the eye pair")
    row = lo + np.argmax(contrast)
    # A peak at the top of the strip can be the nose shadow. Look below
    # that peak for a narrow line of lip or tooth contrast instead.
    if row <= lo + 0.03 * span:
        stripe = gray[:, x - width : x + width + 1].mean(axis=1)
        smooth = gaussian_filter1d(stripe, max(1, 0.012 * span))
        step = max(1, round(0.04 * span))
        lo = round(y + 0.68 * span)
        hi = min(len(gray) - step, hi)
        line = np.abs(
            0.5 * (smooth[lo - step : hi - step] + smooth[lo + step : hi + step])
            - smooth[lo:hi]
        )
        line = gaussian_filter1d(line, 0.014 * span)
        if line.max() < 6:
            raise ValueError("no distinct lip line")
        row = lo + np.argmax(line)
    return Marks(eyes, np.array([mid[0], row], float))


def profile(right, left, rows):
    """Outermost opaque point by scanline, with the nose facing right on both sides."""
    curves = []
    for alpha in (right, left[:, ::-1]):
        mask = alpha[rows] > 127
        if not mask.any(1).all():
            raise ValueError("profile is missing part of the face")
        edge = mask.shape[1] - 1 - mask[:, ::-1].argmax(1)
        curves.append(edge - edge[0])
    if np.max(np.abs(curves[0] - curves[1])) > 0.2 * (rows[-1] - rows[0]):
        raise ValueError(
            "profile outlines disagree, check alignment and facing direction"
        )
    return gaussian_filter1d(np.mean(curves, axis=0), max(1, len(rows) * 0.012))


@dataclass
class Reference:
    image: np.ndarray
    marks: Marks
    hashes: dict
    contour: np.ndarray | None
    roll: int = 0

    @property
    def detector(self):
        return {
            "component": EYES.name,
            "purpose": "eye localisation",
            "sha256": sha256(EYES.read_bytes()).hexdigest(),
            "version": cv2.__version__,
            "license": "Intel License Agreement for Open Source Computer Vision Library",
            "url": "https://github.com/opencv/opencv/blob/4.x/data/haarcascades/haarcascade_eye.xml",
        }


def read_reference(root, front, left=None, right=None):
    hashes = {}

    def read(key, file):
        data = (root / file).read_bytes()
        hashes[key] = sha256(data).hexdigest()
        img = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGBA")
        img.thumbnail((1800, 1800))
        return img

    source = read("front", front)
    bg = Image.new("RGB", source.size, (242, 237, 226))
    bg.paste(source, mask=source.getchannel("A"))
    rgb = np.asarray(bg)
    roll = 0
    try:
        marks = landmarks(rgb, detect_eyes(rgb))
    except NoEyePair:
        if left or right:
            raise
        # A profile set already defines its orientation. For individual
        # drawings only, accept a roll correction with one strong solution.
        h, w = rgb.shape[:2]
        attempts = []
        for angle in (-20, 20):
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            upright = cv2.warpAffine(rgb, matrix, (w, h), borderValue=(242, 237, 226))
            try:
                result = landmarks(
                    upright, [b for b in detect_eyes(upright) if b[3] >= 12]
                )
            except NoEyePair:
                continue
            attempts.append((upright, result, angle))
        if len(attempts) != 1:
            raise
        rgb, marks, roll = attempts[0]
    contour = None
    if left or right:
        if not (left and right):
            raise ValueError("give both profile pictures")
        l, r = read("left", left), read("right", right)
        if l.size != source.size or r.size != source.size:
            raise ValueError("profile and front pictures need matching framing")
        rows = np.rint(marks.middle[1] + np.linspace(0, 1.04, 101) * marks.span).astype(
            int
        )
        contour = (
            profile(np.asarray(r)[:, :, 3], np.asarray(l)[:, :, 3], rows) / marks.span
        )
        if np.ptp(contour) < 0.06 or np.ptp(contour) > 0.8:
            raise ValueError("use transparent aligned profile cutouts")
    return Reference(rgb, marks, hashes, contour, roll)


def head_view(model):
    from .character import View

    p = np.concatenate([s.points for s in model.parts])
    height = np.ptp(p[:, 1])
    top = p[:, 1].max()
    crown = p[p[:, 1] > top - height * 0.26]
    center = np.median(crown, axis=0)
    center[1] = top - 0.14 * height
    return View(center=tuple(map(float, center)), width=float(height * 0.33))


def render(model, view, size, yaw=0):
    return np.asarray(model.angles(view, side=size, degrees=(yaw,), lit=False))


@dataclass
class Frame:
    # All local distances are measured in eye separations, with Y down.
    origin: np.ndarray
    scale: float
    mouth: float
    part: int
    yaw: int = 0

    @property
    def axes(self):
        # Rows are screen right, down and toward the camera. Leave the rig,
        # inverse bind matrices and original mesh coordinates in game space.
        s, c = np.rint([np.sin(np.radians(self.yaw)), np.cos(np.radians(self.yaw))])
        return np.array([[c, 0, -s], [0, -1, 0], [s, 0, c]])

    def local(self, points):
        return (points - self.origin) @ self.axes.T / self.scale


def locate(model, view):
    size = 512
    for yaw in (0, 90, -90, 180):
        rgb = render(model, view, size, yaw)
        try:
            marks = landmarks(rgb, detect_eyes(rgb))
        except NoEyePair:
            continue
        break
    else:
        raise ValueError("no reliable eye pair on the rig, try a tighter head view")
    scale = view.width * marks.span / size
    frame = Frame(
        np.array(view.center),
        scale,
        (marks.mouth[1] - marks.middle[1]) / marks.span,
        0,
        yaw,
    )
    frame.origin += (marks.middle / size - 0.5) @ frame.axes[:2] * view.width
    candidates = []
    for i, part in enumerate(model.parts):
        x, y, z = frame.local(part.points).T
        central = (abs(x) < 0.22) & (y > 0.18) & (y < 0.7)
        if central.any():
            candidates.append((z[central].max(), i))
    if not candidates:
        raise ValueError("no nose surface below eyes")
    depth, frame.part = max(candidates)
    frame.origin += depth * scale * frame.axes[2]
    return frame


def outline(local):
    x, y, z = local.T
    keep = (z > -0.95) & (abs(x) < 0.26) & (y >= -0.03) & (y < 1.07)
    bins = np.clip(np.rint(y[keep] * 100 / 1.04).astype(int), 0, 100)
    depths = np.full(101, -np.inf)
    np.maximum.at(depths, bins, z[keep])
    supported = np.flatnonzero(np.isfinite(depths))
    if len(supported) < 20 or supported[0] > 6 or supported[-1] < 94:
        raise ValueError("insufficient geometry from bridge to lips")
    smoothed = gaussian_filter1d(
        np.interp(np.arange(101), supported, depths[supported]), 2
    )
    return smoothed - smoothed[0]


def falloff(distance, inner, outer):
    u = np.clip((outer - distance) / (outer - inner), 0, 1)
    return u * u * (3 - 2 * u)


def fit_shape(part, frame, reference):
    """Try progressively smaller displacements and keep the best safe landmark fit."""
    local = frame.local(part.points)
    x, y, z = local.T
    target = (
        reference.marks.mouth[1] - reference.marks.middle[1]
    ) / reference.marks.span
    move = np.clip(target - frame.mouth, -0.1, 0.1)
    weight = falloff(np.hypot(x / 0.72, (y - frame.mouth) / 0.46), 0.19, 1) * falloff(
        abs(z), 0.38, 0.8
    )
    delta = np.zeros_like(local)
    delta[:, 1] = weight * move
    if reference.contour is not None:
        residual = gaussian_filter1d(reference.contour - outline(local), 5)
        depth = np.interp(y, np.linspace(0, 1.04, 101), np.clip(residual, -0.10, 0.10))
        delta[:, 2] = (
            depth
            * falloff(abs(x), 0.09, 0.60)
            * falloff(abs(z), 0.38, 0.8)
            * falloff(abs(y - 0.64), 0.33, 0.49)
        )
    faces = part.faces[(delta != 0).any(1)[part.faces].any(1)]

    lips = (np.abs(x) < 0.16) & (abs(y - frame.mouth) < 0.08) & (z > -0.6)
    if not lips.any():
        raise ValueError("no geometry under the mouth landmark")

    def error(points):
        shift = np.median((part.points[lips, 1] - points[lips, 1]) / frame.scale)
        value = abs(target - frame.mouth - shift)
        if reference.contour is not None:
            value += np.mean(abs(reference.contour - outline(frame.local(points))))
        return float(value)

    best = error(part.points)
    info = {"before": best, "factor": 0, "trials": []}
    accepted = part.points
    for factor in (1.0, 0.65, 0.35, 0.15):
        trial = (part.points + (delta @ frame.axes) * frame.scale * factor).astype("f")
        bad, why = part.distortion(trial, faces)
        if bad.any():
            info["trials"].append({"factor": factor, "rejected": why})
            continue
        score = error(trial)
        info["trials"].append({"factor": factor, "error": score})
        if score < best:
            best, accepted, info["factor"] = score, trial, factor
    info["after"] = best
    info["moved"] = int((part.points != accepted).any(axis=1).sum())
    part.points = accepted
    return info


def _buffer(doc, output, data, target=None):
    output.extend(b"\0" * (-len(output) % 4))
    view = {"buffer": 0, "byteOffset": len(output), "byteLength": len(data)}
    if target:
        view["target"] = target
    doc["bufferViews"].append(view)
    output.extend(data)
    return len(doc["bufferViews"]) - 1


def _indices(doc, output, faces):
    indices = faces.ravel().astype("<u4")
    view = _buffer(doc, output, indices.tobytes(), 34963)
    doc["accessors"].append(
        {
            "bufferView": view,
            "componentType": 5125,
            "type": "SCALAR",
            "count": len(indices),
        }
    )
    return len(doc["accessors"]) - 1


def visible_triangles(triangles, size):
    """Leave obscured triangles on their own UVs to avoid painting through hair."""
    xy = triangles[:, :, :2] * size
    face, weights = rasterize(xy, -triangles[:, :, 2], (size, size), chunk=128)
    depth = np.sum(triangles[face, :, 2] * weights, axis=2)
    depth[face < 0] = -np.inf
    # Pixel coverage misses tiny facets and shallow folds in the lips and eyes.
    # Compare depth at each corner and the centre in units of portrait width.
    points = np.concatenate([triangles, triangles.mean(axis=1, keepdims=True)], axis=1)
    u, v = np.clip((points[:, :, :2] * size).astype(int), 0, size - 1).transpose(
        2, 0, 1
    )
    behind = depth[v, u] - points[:, :, 2] > 0.04
    return ~behind[:, 3] & (behind[:, :3].sum(1) < 2), face


def projection(model, frame, view, size):
    part = model.parts[frame.part]
    x, y, z = frame.local(part.points).T
    eligible = (abs(x) < 1.07) & (y > -0.74) & (y < 1.25) & (z > -0.95) & (z < 0.22)
    chosen = eligible[part.faces].all(axis=1)
    projected = [
        (p.points - view.center) @ frame.axes.T / view.width + 0.5 for p in model.parts
    ]
    triangles = np.concatenate(
        [proj[p.faces] for p, proj in zip(model.parts, projected, strict=True)]
    )
    start = sum(len(p.faces) for p in model.parts[: frame.part])
    visible, pixels = visible_triangles(triangles, size)
    chosen &= visible[start : start + len(chosen)]
    if not chosen.any():
        raise ValueError("no face triangles under reference")
    # Fade into the original albedo on both sides of any occlusion boundary.
    region = np.zeros(len(triangles) + 1, np.uint8)
    region[start : start + len(chosen)] = chosen
    coverage = cv2.morphologyEx(
        region[pixels], cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    distance = cv2.distanceTransform(coverage, cv2.DIST_L2, 5)
    feather = 1 - falloff(distance, 1, size * 0.042)
    return projected[frame.part][:, :2], chosen, feather


def paint(data, frame, uv, chosen, texture):
    """Partition existing indices. Both draws share positions, normals and skin weights."""
    model = Character(data)
    doc = model.doc
    part = model.parts[frame.part]
    output = bytearray(model.binary)
    stream = BytesIO()
    Image.fromarray(texture).save(stream, format="PNG")
    doc.setdefault("images", []).append(
        {"mimeType": "image/png", "bufferView": _buffer(doc, output, stream.getvalue())}
    )
    doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1})
    source = part.part
    old = doc["materials"][source["material"]] if "material" in source else {}
    pbr = old.get("pbrMetallicRoughness", {})
    # Normal, occlusion and roughness maps still need their original UVs.
    attr = dict(source["attributes"])
    attr.pop("COLOR_0", None)
    channel = 0
    while f"TEXCOORD_{channel}" in attr:
        channel += 1
    atlas = {"index": len(doc["textures"]) - 1, "texCoord": channel}
    surface = dict(pbr, baseColorTexture=atlas)
    if "metallicRoughnessTexture" not in pbr:
        surface.setdefault("metallicFactor", 0)
    surface.pop("baseColorFactor", None)  # Already included in the atlas.
    material = dict(old, pbrMetallicRoughness=surface)
    if "emissiveTexture" in old and old["emissiveTexture"] == pbr.get(
        "baseColorTexture"
    ):
        material["emissiveTexture"] = atlas
    doc.setdefault("materials", []).append(material)
    attr[f"TEXCOORD_{channel}"] = _append(doc, output, uv, "VEC2")
    doc["bufferViews"][-1]["target"] = 34962
    face = {
        **source,
        "indices": _indices(doc, output, part.faces[chosen]),
        "attributes": attr,
        "material": len(doc["materials"]) - 1,
    }
    primitives = doc["meshes"][0]["primitives"]
    if chosen.all():
        primitives[frame.part] = face
    else:
        source["indices"] = _indices(doc, output, part.faces[~chosen])
        primitives.append(face)
    doc["buffers"][0]["byteLength"] = len(output)
    return build_glb(doc, bytes(output))


def align(reference, frame, view, size):
    axis = reference.marks.eyes[1] - reference.marks.eyes[0]
    px = (np.arange(size) + 0.5) / size - 0.5
    x, y = np.meshgrid(px, px)
    x *= view.width / frame.scale
    y = y * view.width / frame.scale + (frame.origin[1] - view.center[1]) / frame.scale
    u, v = reference.marks.middle
    target = cv2.remap(
        reference.image,
        (u + axis[0] * x - axis[1] * y).astype("f"),
        (v + axis[1] * x + axis[0] * y).astype("f"),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Keep sideburns, chin, hair and the boundary of the new UV chart untouched.
    if reference.contour is not None:
        # A registered three-view set can supply the full brow and lash outline.
        eyes = falloff(np.hypot((abs(x) - 0.48) / 0.54, (y + 0.11) / 0.55), 0.71, 1)
        center = falloff(np.hypot(x / 0.79, (y - 0.46) / 0.77), 0.79, 1)
        return target, np.maximum(eyes, center)
    eyes = falloff(np.hypot((abs(x) - 0.46) / 0.45, (y + 0.05) / 0.47), 0.53, 1)
    center = falloff(np.hypot(x / 0.67, (y - 0.44) / 0.78), 0.65, 1)
    mouth = (reference.marks.mouth[1] - v) / reference.marks.span
    lips = falloff(np.hypot(x / 0.66, (y - mouth) / 0.3), 0.6, 1)
    return target, np.maximum.reduce([eyes, center, lips]) * falloff(y, 1.10, 1.22)


def error(rgb, target, mask):
    """Mean absolute colour difference, in 8-bit levels, over a fixed face region."""
    return float(np.average(abs(rgb.astype(float) - target).mean(axis=2), weights=mask))


def fit(data, reference, view, folder):
    from .character import View

    model = Character(data)
    frame = locate(model, view or head_view(model))
    center = frame.origin + (0.25 * frame.axes[1] - 0.55 * frame.axes[2]) * frame.scale
    portrait = View(center=tuple(map(float, center)), width=float(frame.scale * 2.7))
    side = 384
    target, mask = align(reference, frame, portrait, side)
    baseline = render(model, portrait, side, frame.yaw)
    before = best = error(baseline, target, mask)
    shape = fit_shape(model.parts[frame.part], frame, reference)
    shaped = model.export()
    size = 768
    base = render(model, portrait, size, frame.yaw)
    uv, chosen, feather = projection(model, frame, portrait, size)
    detail, blend = align(reference, frame, portrait, size)
    # Match the local palette to avoid a band of different skin colour in profile.
    blend *= feather
    difference = base.astype("f") - detail
    # Keep broad shading from the sculpt under painted lines and highlights.
    shading = cv2.GaussianBlur(difference, (0, 0), size * 0.052)
    detail = np.clip(detail + 0.72 * shading, 0, 255)
    trials = []
    winner = None
    for amount in (0.65, 1.0):
        texture = np.clip(
            base + amount * blend[:, :, None] * (detail - base), 0, 255
        ).astype("uint8")
        candidate = paint(shaped, frame, uv, chosen, texture)
        image = render(Character(candidate), portrait, side, frame.yaw)
        score = error(image, target, mask)
        trials.append({"strength": amount, "error": score})
        if score < best:
            best = score
            winner = (candidate, image, amount)
    if winner is None:
        raise ValueError("no candidate improved on the original face")
    glb, image, strength = winner
    Image.fromarray(np.hstack([target, baseline, image])).save(
        folder / "comparison.png"
    )
    report = {
        "references": reference.hashes,
        "reference_roll": reference.roll,
        "camera_yaw": frame.yaw,
        "reference_size": list(reference.image.shape[1::-1]),
        "view": portrait.model_dump(mode="json"),
        "metric": "weighted mean absolute RGB error, 0 to 255, lower is better",
        "reference_eyes": reference.marks.eyes.tolist(),
        "reference_mouth": reference.marks.mouth.tolist(),
        "eye_span": float(frame.scale),
        "primitive": frame.part,
        "shape": shape,
        "before": before,
        "after": best,
        "strength": strength,
        "trials": trials,
    }
    return glb, portrait, report
