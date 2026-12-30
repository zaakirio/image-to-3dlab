"""GLB motion evidence for AssetFurnace's split-material face fit. Requires NumPy and SciPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .character_mesh import Character, vertex_array


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


class Asset:
    def __init__(self, path):
        data = Path(path).read_bytes()
        self.sha = hashlib.sha256(data).hexdigest()
        model = Character(data)
        self.d, self.b = model.doc, model.binary
        self.nodes = self.d["nodes"]
        self.parent = {
            k: i for i, n in enumerate(self.nodes) for k in n.get("children", [])
        }
        require(
            len(self.d["meshes"]) == len(self.d.get("skins", [])) == 1,
            "expected one skinned mesh",
        )
        self.skin = self.d["skins"][0]
        self.ids = self.skin["joints"]
        self.names = [self.nodes[i].get("name", "").split(":")[-1] for i in self.ids]
        self.ibms = (
            self.read(self.skin["inverseBindMatrices"])
            .reshape(-1, 4, 4)
            .transpose(0, 2, 1)
            if "inverseBindMatrices" in self.skin
            else np.tile(np.eye(4), (len(self.ids), 1, 1))
        )
        self.clips = self.d.get("animations", [])
        require(
            len({c.get("name") for c in self.clips}) == len(self.clips),
            "use distinct clip names",
        )
        self.groups = {}
        for p in self.d["meshes"][0]["primitives"]:
            a = p["attributes"]
            require(
                not p.get("targets") and "WEIGHTS_1" not in a,
                "unsupported morph targets or extra influences",
            )
            key = a["JOINTS_0"], a["WEIGHTS_0"]
            if key not in self.groups:
                self.groups[key] = [
                    self.read(a["POSITION"]),
                    self.read(key[0]),
                    self.read(key[1]),
                    [],
                ]
            pos, j, w, tri = self.groups[key]
            require(
                np.array_equal(pos, self.read(a["POSITION"])),
                "position mismatch across shared skin",
            )
            require(
                np.isfinite(pos).all()
                and np.isfinite(w).all()
                and (w >= 0).all()
                and np.allclose(w.sum(1), 1, atol=0.0002),
                "invalid skin weights or positions",
            )
            require(j.max() < len(self.ids), "out-of-range skin joint")
            tri.append(self.read(p["indices"]).reshape(-1, 3))
        self.pts = np.vstack([v[0] for v in self.groups.values()]).astype(float)
        self.joints = np.vstack([v[1] for v in self.groups.values()])
        self.weights = np.vstack([v[2] for v in self.groups.values()]).astype(float)

    def read(self, i):
        return vertex_array(self.d, self.b, i)

    def matrices(self, clip=None):
        times = (
            np.array([0.0])
            if clip is None
            else np.unique(
                np.concatenate([self.read(s["input"])[:, 0] for s in clip["samplers"]])
            ).astype(float)
        )
        tr = {}
        if clip is not None:
            for c in clip["channels"]:
                s = clip["samplers"][c["sampler"]]
                target = c["target"]
                path = target["path"]
                mode = s.get("interpolation", "LINEAR")
                require(
                    mode in ("STEP", "LINEAR")
                    and path in ("scale", "rotation", "translation"),
                    "unsupported interpolation or path",
                )
                keys = self.read(s["input"])[:, 0].astype(float)
                vals = self.read(s["output"]).astype(float)
                require(
                    len(keys) == len(vals)
                    and (np.diff(keys) > 0).all()
                    and np.isfinite(vals).all(),
                    "bad sampler",
                )
                ts = times.clip(keys[0], keys[-1])
                if mode == "STEP" or len(keys) == 1:
                    values = vals[np.searchsorted(keys, ts, side="right") - 1]
                elif path == "rotation":
                    values = Slerp(keys, Rotation.from_quat(vals))(ts).as_quat()
                else:
                    values = np.column_stack([np.interp(ts, keys, x) for x in vals.T])
                tr[target["node"], path] = values
        cache = {}

        def world(i):
            if i in cache:
                return cache[i]
            node = self.nodes[i]
            m = np.tile(np.eye(4), (len(times), 1, 1))
            if "matrix" in node:
                m[:] = np.array(node["matrix"]).reshape(4, 4).T
            else:
                q = tr.get((i, "rotation"), node.get("rotation", [0, 0, 0, 1]))
                scale = tr.get((i, "scale"), node.get("scale", [1, 1, 1]))
                m[:, :3, :3] = (
                    Rotation.from_quat(q).as_matrix() * np.asarray(scale)[..., None, :]
                )
                m[:, :3, 3] = tr.get(
                    (i, "translation"), node.get("translation", [0, 0, 0])
                )
            cache[i] = world(self.parent[i]) @ m if i in self.parent else m
            return cache[i]

        matrices = np.stack([world(i) for i in self.ids], axis=1) @ self.ibms
        require(np.isfinite(matrices).all(), "non-finite joint transform")
        return times, matrices

    def pose(self, ids, mats):
        p = np.column_stack((self.pts[ids], np.ones(len(ids))))
        j, w = self.joints[ids], self.weights[ids]
        # Pre-sum weighted positions per joint. Each joint acts on its own contribution.
        result = np.zeros((len(mats), len(ids), 3))
        for joint in np.unique(j):
            weight = np.sum((j == joint) * w, axis=1)
            use = weight > 0
            if use.any():
                result[:, use] += np.einsum(
                    "tij,kj->tki", mats[:, joint, :3, :], p[use] * weight[use, None]
                )
        return result


def sample(ids, n=160):
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids)), dtype=int)]


def contact(trajectory, indices, t, height):
    # Approximate constant world travel needed by an in-place animation. This is diagnostic only.
    floor = min(trajectory[:, foot, 1].min() for foot in indices)
    velocities = []
    for foot in indices:
        xyz = trajectory[:, foot]
        down = (xyz[:, :, 1] - floor) < height * 0.012
        for i, dt in enumerate(np.diff(t)):
            planted = down[i] & down[i + 1]
            if planted.any():
                velocities.append(
                    np.median(
                        (xyz[i + 1, planted] - xyz[i, planted])[:, [0, 2]], axis=0
                    )
                    / dt
                )
    if not velocities:
        return None
    v = np.stack(velocities)
    drift = np.median(v, axis=0)
    residual = np.linalg.norm(v - drift, axis=1)
    return {
        "near_ground_intervals": len(v),
        "inferred_travel_xz_mps": (-drift).round(5).tolist(),
        "residual_median_mps": round(float(np.median(residual)), 5),
        "residual_p90_mps": round(float(np.quantile(residual, 0.9)), 5),
    }


def audit(before, after):
    a, b = Asset(before), Asset(after)
    require(
        a.nodes == b.nodes and a.skin == b.skin and a.clips == b.clips,
        "skeleton or clip definitions changed",
    )
    require(np.array_equal(a.ibms, b.ibms), "inverse binds changed")
    require(
        list(a.groups) == list(b.groups)
        and np.array_equal(a.joints, b.joints)
        and np.array_equal(a.weights, b.weights),
        "skin changed",
    )
    for key in a.groups:

        def triangles(model, key=key):
            inds = np.vstack(model.groups[key][-1])
            return inds[np.lexsort(inds.T[::-1])]

        require(np.array_equal(triangles(a), triangles(b)), "triangles changed")
    changed = np.any(a.pts != b.pts, axis=1)
    dom = a.joints[np.arange(len(a.pts)), a.weights.argmax(1)]
    groups = [
        sample(np.flatnonzero((dom == i) & ~changed), 32) for i in range(len(a.ids))
    ]
    feet = []
    rest = a.pose(np.arange(len(a.pts)), a.matrices()[1])[0]
    height = np.ptp(rest[:, 1])
    for side in ["Left", "Right"]:
        foot_ids = [
            i
            for i, n in enumerate(a.names)
            if n.startswith((side + "Foot", side + "Toe"))
        ]
        ids = np.flatnonzero(np.isin(dom, foot_ids))
        if len(ids):
            feet.append(
                sample(ids[rest[ids, 1] < rest[ids, 1].min() + 0.055 * height], 240)
            )
    ids = np.unique(
        np.concatenate(groups + [sample(np.flatnonzero(changed), 256)] + feet)
    )
    require(len(ids) > 0 and (~changed[ids]).any(), "no matched vertices")
    report = {
        "base_sha256": a.sha,
        "fitted_sha256": b.sha,
        "joints": len(a.ids),
        "vertices": len(a.pts),
        "changed_vertices": int(changed.sum()),
        "sampled": len(ids),
        "sampled_changed": int(changed[ids].sum()),
        "rest_height_m": float(height),
        "clips": {},
    }
    for left, right in zip(a.clips, b.clips, strict=True):
        for sampler in left["samplers"]:
            for key in ("input", "output"):
                index = sampler[key]
                require(
                    np.array_equal(a.read(index), b.read(index)),
                    "joint animation differs",
                )
        t, ma = a.matrices(left)
        u, mb = b.matrices(right)
        require(
            np.array_equal(t, u) and np.array_equal(ma, mb), "joint animation differs"
        )
        va, vb = a.pose(ids, ma), b.pose(ids, mb)
        require(np.isfinite(vb).all() and len(t) > 1, "invalid animation")
        delta = np.linalg.norm(vb - va, axis=2)
        match = float(delta[:, ~changed[ids]].max())
        require(match < 1e-6, "unchanged vertices drifted")
        moved = np.linalg.norm(vb - vb[:1], axis=2).max(0)
        require(moved.max() > 1e-6, "frozen clip")
        stats = {
            "key_times": len(t),
            "seconds": round(t[-1] - t[0], 5),
            "max_body_drift_m": match,
            "max_travel_m": round(float(moved.max()), 6),
            "max_endpoint_offset_m": round(
                float(np.linalg.norm(vb[0] - vb[-1], axis=1).max()), 6
            ),
        }
        if changed[ids].any():
            stats["max_edited_travel_m"] = round(float(moved[changed[ids]].max()), 6)
            stats["max_edited_difference_m"] = round(
                float(delta[:, changed[ids]].max()), 6
            )
        if feet:
            stats["contact_proxy"] = contact(
                vb, [np.searchsorted(ids, ft) for ft in feet], t, height
            )
        report["clips"][left.get("name", "unnamed")] = stats
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("fitted")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.base, args.fitted), indent=2))
    except (ValueError, KeyError, OSError, IndexError) as exc:
        parser.error(str(exc))
