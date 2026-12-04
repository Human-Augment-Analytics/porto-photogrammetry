#!/usr/bin/env python3
"""Collect an SfM-arm benchmark tree into analysis/sfm_geometry.csv, one row per (specimen, arm).

Status is the first stage that has not produced its output: a stage whose timing record
shows a non-zero exit is `*_failed`; one with no record yet is `pending`.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
FIELDS = (
    "specimen", "arm", "backend", "status",
    "n_images", "n_registered", "sfm_seconds", "recon_seconds",
    "scale_mm_per_unit", "scale_relative_spread", "scale_spans", "scale_rings",
    "published_scale_ratio", "diag_mm",
    "sim_accuracy_pct", "sim_completeness_pct", "sim_chamfer_pct",
    "sim_f_0.5pct", "sim_f_1pct", "sim_f_seed_spread_0.5pct",
    "sim_fitted_scale", "residual_scale",
    "rigid_chamfer_mm", "rigid_f_0.25mm", "rigid_f_0.5mm", "rigid_f_1mm",
)


def load(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def stage_state(stamp: Path, timing: Path) -> str:
    """'ok' when stamped, 'failed' on a non-zero recorded exit, else 'pending'."""
    if stamp.is_file():
        return "ok"
    record = load(timing)
    return "failed" if record and record.get("exit_code") not in (0, None) else "pending"


def registered(model_dir: Path):
    if not model_dir.is_dir():
        return None
    try:
        import pycolmap
        return len(pycolmap.Reconstruction(str(model_dir)).images)
    except Exception:                                                # noqa: BLE001
        return None


def lineage_failures(tree: Path) -> set[str]:
    """mesh_mm.ply outputs whose metric_mesh job logged a lineage mismatch."""
    failed = set()
    for log in (tree / "work" / "logs").glob("metric_mesh-*.err"):
        text = log.read_text(errors="replace")
        if "lineage MISMATCH" in text:
            failed.update(line.split("output:", 1)[1].strip() for line in text.splitlines()
                          if line.strip().startswith("output:"))
    return failed


def row(tree: Path, conf: dict, specimen: str, arm: str, backend: str,
        mismatched: frozenset = frozenset()) -> dict:
    sfm = tree / "sfm" / arm / specimen
    run = tree / backend / arm / specimen
    evaluation = tree / "eval" / backend / arm / specimen
    images = tree / "inputs" / "images" / specimen
    out = {"specimen": specimen, "arm": arm, "backend": backend,
           "n_images": sum(p.suffix.lower() in IMAGE_SUFFIXES for p in images.iterdir())
           if images.is_dir() else None,
           "n_registered": registered(sfm / "sparse" / "0")}
    for key, directory in (("sfm_seconds", sfm), ("recon_seconds", run)):
        record = load(directory / "command_timing.json")
        out[key] = round(record["seconds"], 1) if record else None

    scale = load(tree / "scales" / arm / specimen / "scale.json") or {}
    factor = scale.get("scale_mm_per_model_unit")
    out.update(scale_mm_per_unit=factor, scale_relative_spread=scale.get("relative_spread"),
               scale_spans=(scale.get("support") or {}).get("spans"),
               scale_rings=(scale.get("support") or {}).get("rings"))
    published = load(Path(conf.get("sources", {}).get("published_scales", "/nonexistent"))
                     / specimen / "scale.json") or {}
    if arm == "colmap" and factor and published.get("scale_mm_per_model_unit"):
        out["published_scale_ratio"] = factor / published["scale_mm_per_model_unit"]

    similarity = load(evaluation / "geometry_similarity_scores.json") or {}
    if similarity:
        out.update({"diag_mm": similarity.get("diag"),
                    "sim_accuracy_pct": similarity.get("accuracy_mean_pct"),
                    "sim_completeness_pct": similarity.get("completeness_mean_pct"),
                    "sim_chamfer_pct": similarity.get("chamfer_mean_pct"),
                    "sim_f_0.5pct": similarity.get("fscore@0.5pct"),
                    "sim_f_1pct": similarity.get("fscore@1pct"),
                    "sim_f_seed_spread_0.5pct": similarity.get("fscore_seed_spread@0.5pct"),
                    "sim_fitted_scale": similarity.get("scale")})
        # The raw mesh's fitted similarity scale is the true mm per model unit, so its
        # ratio to the marker estimate is this arm's metric-scale error.
        if factor and similarity.get("scale"):
            out["residual_scale"] = similarity["scale"] / factor
    rigid = load(evaluation / "geometry_rigid_scores.json") or {}
    if rigid:
        out.update({"rigid_chamfer_mm": rigid.get("chamfer_mean_abs"),
                    "rigid_f_0.25mm": rigid.get("fscore@abs0.25"),
                    "rigid_f_0.5mm": rigid.get("fscore@abs0.5"),
                    "rigid_f_1mm": rigid.get("fscore@abs1")})

    sfm_state = stage_state(sfm / "sfm.stamp", sfm / "command_timing.json")
    recon_state = stage_state(run / "model.stamp", run / "command_timing.json")
    if sfm_state != "ok":
        out["status"] = "sfm_failed" if sfm_state == "failed" else "pending"
    elif recon_state != "ok":
        out["status"] = "recon_failed" if recon_state == "failed" else "pending"
    elif not similarity:
        out["status"] = "pending"
    elif not scale:
        out["status"] = "pending_scale"
    elif factor is None:
        out["status"] = "scale_rejected"
    elif not (evaluation / "mesh_mm.ply").is_file():
        # Missing because metric_mesh refused it, or because it has not run yet.
        mismatched_here = str(evaluation / "mesh_mm.ply") in mismatched
        out["status"] = "lineage_mismatch" if mismatched_here else "pending_rigid"
    elif not rigid:
        out["status"] = "pending_rigid"
    else:
        out["status"] = "ok"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="default: <tree>/analysis/sfm_geometry.csv")
    args = parser.parse_args()
    conf = json.loads((args.tree / "config.json").read_text())
    arms = conf.get("sfm_arms")
    if not arms:
        sys.exit("ERROR: not an SfM-arm tree (no sfm_arms in config.json)")
    mismatched = frozenset(lineage_failures(args.tree))
    rows = [row(args.tree, conf, s, arm, backend, mismatched)
            for backend in conf.get("backends", [])
            for s in conf["roster"]["keep"] for arm in arms]
    out = args.out or args.tree / "analysis" / "sfm_geometry.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for r in rows:
        counts[(r["arm"], r["status"])] = counts.get((r["arm"], r["status"]), 0) + 1
    for (arm, status), n in sorted(counts.items()):
        print(f"  {arm:<8} {status:<16} {n}")
    print(f"{len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
