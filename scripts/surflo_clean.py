#!/usr/bin/env python
"""Remove mesh geometry that Surflo's own views do not place on the specimen.

Surflo has no mask input and leaves stray surfaces around the object. A mesh vertex is kept when the
views that see it (using the cameras Surflo estimated) put it inside the specimen mask in nearly all
cases; faces touching a dropped vertex are removed. This needs only the staged masks and the export,
no COLMAP model. It uses information (our masks) that Surflo itself does not receive, so report
filtered results as such.

Usage: surflo_clean.py --run <surflo_export dir> --masks <staged mask dir> [--out mesh_clean.ply]
Needs numpy, scipy, Pillow, trimesh (all in the Surflo env).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def _load(name, subdir):
    for base in (HERE, HERE.parent / "src/augenblick" / subdir):  # beside the script, or in the repo
        p = base / f"{name}.py"
        if p.exists():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(name)


diag = _load("surflo_diagnostics", "eval")


def views_and_masks(run: Path, mask_dir: Path):
    """Each exported camera with the staged mask resampled to exactly what Surflo saw."""
    views, masks = [], []
    for cam in json.loads((run / "cameras.json").read_text())["cameras"]:
        mask = Image.open(mask_dir / f"{cam['name']}.png").convert("L")
        if mask.height > mask.width:  # Surflo rotates portrait inputs to landscape
            mask = mask.transpose(Image.Transpose.ROTATE_90)
        left, top, w, h = diag.surflo_preprocess_box(mask.width, mask.height)
        region = (round(left), round(top), round(left + w), round(top + h))
        masks.append(np.asarray(mask.crop(region).resize((cam["width"], cam["height"]), Image.NEAREST)) > 127)
        views.append({"w2c": cam["w2c_refined"], "fovx": cam["fovx"], "fovy": cam["fovy"],
                      "width": cam["width"], "height": cam["height"]})
    return views, masks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", help="default: <run>/mesh_clean.ply")
    ap.add_argument("--min-support", type=float, default=0.9)
    a = ap.parse_args(argv)
    import trimesh

    run = Path(a.run)
    views, masks = views_and_masks(run, Path(a.masks))
    mesh = trimesh.load(run / "mesh.ply", process=False, force="mesh")
    keep = diag.filter_by_masks(np.asarray(mesh.vertices), views, masks, min_support=a.min_support)
    vertices, faces = diag.clean_mesh(mesh.vertices, mesh.faces, keep)
    if len(faces) == 0:
        raise SystemExit("the mask filter removed every face: check that the masks match the cameras")
    out = Path(a.out) if a.out else run / "mesh_clean.ply"
    colours = None
    if mesh.visual.kind == "vertex":
        used = np.unique(np.asarray(mesh.faces)[keep[np.asarray(mesh.faces)].all(1)])
        colours = np.asarray(mesh.visual.vertex_colors)[used]
    trimesh.Trimesh(vertices, faces, vertex_colors=colours, process=False).export(out)
    summary = {"faces_before": int(len(mesh.faces)), "faces_after": int(len(faces)),
               "min_support": a.min_support, "views": len(views)}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
