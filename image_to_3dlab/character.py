"""Build or refine an animated character from a front picture or JSON recipe."""

import argparse
import fcntl
import json
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from .character_mesh import Character
from .provenance import validate_run_policy, write_provenance

Vector = tuple[float, float, float]
Size = tuple[PositiveFloat, PositiveFloat, PositiveFloat]
Channel = Annotated[float, Field(ge=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Candidate(Settings):
    offset: Vector = (0, 0, 0)
    scale: Size = (1, 1, 1)
    smooth: int = Field(default=0, ge=0, le=100)
    tint: tuple[Channel, Channel, Channel] = (1, 1, 1)


class Feature(Settings):
    primitive: int = Field(default=0, ge=0)
    center: Vector
    radii: Size
    mirror: bool = False
    max_shift: PositiveFloat | None = None
    min_vertices: int = Field(default=1, ge=1)
    candidates: list[Candidate] = Field(min_length=1)


class View(Settings):
    center: Vector
    width: PositiveFloat


class StudioInput(Settings):
    image: str = Field(min_length=1)
    back: str | None = None
    move: str = Field(min_length=1)


class FaceInput(Settings):
    front: str | None = None
    left: str | None = None
    right: str | None = None


class Recipe(Settings):
    base: str | None = None
    sources: list[str] = Field(default_factory=list)
    studio: StudioInput | None = None
    face: FaceInput | None = None
    view: View | None = None
    features: dict[str, Feature] = Field(default_factory=dict)

    @model_validator(mode="after")
    def source(self):
        if bool(self.base) == bool(self.studio) or (self.studio and self.sources):
            raise ValueError("choose a base with its sources or a Studio input")
        if not self.view and not self.face:
            raise ValueError("provide a view or enable face fitting")
        if self.face and not self.face.front and not self.studio:
            raise ValueError("face fitting needs a front picture")
        return self


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(data):
    return sha256(data).hexdigest()


def studio_base(config, root, out, only):
    """Reuse the expensive step even when no brush candidate has passed yet."""
    from . import mcp_server as api

    validate_run_policy(
        "pixal3d",
        "showcase",
        "private",
        False,
        model_identity="raven38/pixal3d-sv-q8_0-v1",
    )
    front = root / config.image
    back = root / config.back if config.back else None
    key = digest(
        json.dumps(
            [
                config.move,
                digest(front.read_bytes()),
                digest(back.read_bytes()) if back else None,
            ]
        ).encode()
    )
    cache = out / f"studio-{key}"
    if cache.exists():
        record = json.loads((cache / "base.json").read_text())
        data = (cache / "base.glb").read_bytes()
        if record["sha256"] != digest(data):
            raise ValueError("Studio cache hash mismatch")
        return data, record["sources"]
    if only:
        raise ValueError("no matching Studio cache for --only")
    studio = api.Studio()
    job = api.create(
        studio,
        want="character",
        engine="pixal3d",
        move=config.move,
        image_path=str(front),
        back_image_path=str(back) if back else None,
        front_and_back=False,
    )
    deadline = time.monotonic() + 3600
    while True:
        result = api.run_status(studio, run_id=job["run_id"], wait_seconds=30)
        if result["status"] != "running":
            break
        if time.monotonic() >= deadline:
            api.cancel_run(studio, run_id=job["run_id"])
            raise ValueError("Studio run timed out")
    made = result.get("made", {})
    if result["status"] != "done" or not made.get("animated"):
        raise ValueError(
            result.get("error") or "Studio did not export an animated model"
        )
    project = Path(__file__).resolve().parents[1]
    data = (project / made["animated"]).read_bytes()
    Character(data)
    sources = []
    for name in dict.fromkeys(made.values()):
        path = (project / name).with_suffix(".provenance.json")
        if path.exists():
            sources.append(json.loads(path.read_text()))
    if not sources:
        raise ValueError("Studio produced no provenance")
    with TemporaryDirectory(dir=out) as folder:
        temp = Path(folder)
        (temp / "base.glb").write_bytes(data)
        save(
            temp / "base.json",
            {"sha256": digest(data), "sources": sources, "run_id": job["run_id"]},
        )
        temp.rename(cache)
    return data, sources


def sculpt(model, features, previous, patches, only):
    results = {}
    # Reapply accepted deltas in recipe order. A smoothing brush may have pinned
    # vertices shared with an earlier brush, so rerunning its settings is unsafe.
    for i, (name, spec) in enumerate(features.items()):
        fingerprint = digest(spec.model_dump_json().encode())
        locked = only is not None and name != only
        if only is not None and previous[name]["primitive"] != spec.primitive:
            raise ValueError(f"{name} moved to a different primitive")
        if locked and previous[name]["settings"] != fingerprint:
            raise ValueError(f"{name} changed outside --only")
        if spec.primitive >= len(model.parts):
            raise ValueError(f"{name} has no primitive {spec.primitive}")
        part = model.parts[spec.primitive]
        if locked:
            ids = patches[f"ids{i}"]
            part.points[ids] += patches[f"delta{i}"]
            part.colors[ids, :3] *= patches[f"rgb{i}"]
            part.tinted |= bool((patches[f"rgb{i}"] != 1).any())
            results[name] = {**previous[name], "reused": True}
            continue
        try:
            brush = part.brush(spec)
        except ValueError as exc:
            raise ValueError(f"{name} - {exc}") from exc
        ids = np.flatnonzero(brush[0])
        if len(ids) < spec.min_vertices:
            raise ValueError(f"{name} covers only {len(ids)} vertices")
        points = part.points[ids]
        rejected = []
        for index, option in enumerate(spec.candidates):
            reason, shift = part.attempt(brush, option, spec.max_shift)
            if not reason and only is not None:
                # A later locked brush may share triangles with this one.
                final = part.points.copy()
                for j, later in enumerate(features.values()):
                    if j > i and later.primitive == spec.primitive:
                        final[patches[f"ids{j}"]] += patches[f"delta{j}"]
                bad, why = part.distortion(final, part.faces)
                if bad.any():
                    reason = why
                    part.points[ids] = points
            if reason:
                rejected.append(reason)
                continue
            patches[f"ids{i}"] = ids
            # Float32 subtraction loses low bits where a point crosses zero.
            patches[f"delta{i}"] = part.points[ids].astype(float) - points
            weight = brush[3]
            patches[f"rgb{i}"] = 1 + weight * (np.array(option.tint) - 1)
            part.colors[ids, :3] *= patches[f"rgb{i}"]
            part.tinted |= option.tint != (1, 1, 1)
            results[name] = {
                "settings": fingerprint,
                "primitive": spec.primitive,
                "choice": index,
                "reused": False,
                "vertices": len(ids),
                "shift": shift,
                "rejected": rejected,
            }
            break
        else:
            raise ValueError(f"{name} rejected all candidates - {', '.join(rejected)}")
    return results


def run(path, out, only=None, *, base=None, move=None, left=None, right=None):
    if base or move:
        # CLI paths are relative to the caller, JSON paths to the recipe.
        path = path.absolute()
        face = FaceInput(
            front=str(path),
            left=str(left.absolute()) if left else None,
            right=str(right.absolute()) if right else None,
        )
        recipe = Recipe(
            base=str(base.absolute()) if base else None,
            studio=StudioInput(image=str(path), move=move) if move else None,
            face=face,
        )
    else:
        if left or right:
            raise ValueError(
                "use --left and --right with a front picture and --base or --move"
            )
        recipe = Recipe.model_validate_json(path.read_bytes())
    root = path.resolve().parent
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pointer = out / "current.json"
    with (out / ".lock").open("a") as lock, TemporaryDirectory(dir=out) as folder:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                "output busy, another recipe run owns this directory"
            ) from exc
        if only is not None and (only not in recipe.features or not pointer.exists()):
            raise ValueError("--only needs a known feature and a current export")
        reference = None
        if recipe.face:
            from .face_fit import fit, read_reference

            if only is not None:
                raise ValueError(
                    "--only cannot freeze an automatic face fit, edit the base recipe first"
                )
            reference = read_reference(
                root,
                recipe.face.front or recipe.studio.image,
                recipe.face.left,
                recipe.face.right,
            )
        if recipe.studio:
            data, sources = studio_base(recipe.studio, root, out, only)
        else:
            base = root / recipe.base
            data = base.read_bytes()
            paths = [root / p for p in recipe.sources] or [
                base.with_suffix(".provenance.json")
            ]
            sources = [json.loads(p.read_text()) for p in paths]
        base_hash = digest(data)
        previous = {}
        patches = {}
        if only is not None:
            current = json.loads(pointer.read_text())
            report = (out / current["run"] / "report.json").read_bytes()
            if digest(report) != current["files"]["report.json"]:
                raise ValueError("current report hash mismatch")
            raw = (out / current["run"] / "patches.npz").read_bytes()
            if digest(raw) != current["files"]["patches.npz"]:
                raise ValueError("current patches hash mismatch")
            with np.load(BytesIO(raw), allow_pickle=False) as archive:
                patches = dict(archive)
            prior = json.loads(report)
            if "face" in prior:
                raise ValueError(
                    "--only needs a previous run without automatic face fitting"
                )
            previous = prior["features"]
            if base_hash != prior["base"] or list(previous) != list(recipe.features):
                raise ValueError("--only needs the same base and ordered features")
        model = Character(data)
        features = sculpt(model, recipe.features, previous, patches, only)
        temp = Path(folder)
        np.savez_compressed(temp / "patches.npz", **patches)
        glb = model.export()
        view = recipe.view
        details = {}
        if reference:
            glb, view, details["face"] = fit(glb, reference, view, temp)
        (temp / "character.glb").write_bytes(glb)
        exported = Character(glb)
        yaw = details.get("face", {}).get("camera_yaw", 0)
        exported.angles(view, degrees=(yaw - 45, yaw, yaw + 60)).save(
            temp / "angles.png"
        )
        save(
            temp / "report.json",
            {
                "base": base_hash,
                "clips": exported.clips,
                "features": features,
                **details,
            },
        )
        save(temp / "recipe.json", recipe.model_dump(mode="json", exclude_unset=True))
        classes = {
            s.get("output", {}).get("classification") or s.get("classification")
            for s in sources
        }
        classification = classes.pop() if len(classes) == 1 else "mixed"
        write_provenance(
            temp / "character.provenance.json",
            {
                "schema_version": 1,
                "tool": "character recipe",
                "license": sources[0].get("license")
                if len(sources) == 1
                else {"name": "Multiple licenses, see sources"},
                **(
                    {
                        "reference_sha256": reference.hashes,
                        "components": [reference.detector],
                    }
                    if reference
                    else {}
                ),
                "base_sha256": base_hash,
                "sources": sources,
                "output": {
                    "sha256": digest(glb),
                    "path": "character.glb",
                    "classification": classification,
                },
            },
        )
        dest = out / uuid4().hex
        files = {p.name: digest(p.read_bytes()) for p in temp.iterdir()}
        save(temp / "pointer.json", {"run": dest.name, "files": files})
        temp.rename(dest)
        (dest / "pointer.json").replace(pointer)
        return dest / "character.glb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON recipe or upright front picture")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--base",
        type=Path,
        help="Fit the front picture to an animated GLB with a licence record",
    )
    source.add_argument(
        "--move",
        help="Build and animate the picture in local Pixal3D Studio with this installed move",
    )
    parser.add_argument(
        "--left", type=Path, help="Matching transparent left-facing profile"
    )
    parser.add_argument(
        "--right", type=Path, help="Matching transparent right-facing profile"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory for this character's runs"
    )
    parser.add_argument(
        "--only", help="Reopen one feature and keep the other chosen settings"
    )
    args = parser.parse_args()
    try:
        print(
            run(
                args.input,
                args.out,
                args.only,
                base=args.base,
                move=args.move,
                left=args.left,
                right=args.right,
            )
        )
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
