#!/usr/bin/env python3
"""Create the SfM-arm geometry benchmark tree (see .claude/PLANS/sfm-geometry-benchmark.md).

Roster: every high-poly GT mesh whose specimen has a prepared scene (images + masks) and a
published scale whose recipe can be reused. Inputs are symlinks; markers are adopted from a
tree that already detected them, since detections are gauge-free 2D positions.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from instantiate_tree import adopt  # noqa: E402

DATA = Path("/blue/arthur.porto/data/datasets/photogrammetry")
GT_NAME = re.compile(r"UF_[Mm]ammals_(\d+)_(.*?)(?:_mesh)?_(high|low)_?poly$")
ARMS = {
    "colmap": {"method": "colmap", "args": []},
    "glomap": {"method": "glomap", "args": []},
    "vggt": {"method": "vggt", "args": []},
    "vggt_ba": {"method": "vggt", "args": ["--use_ba"]},
    "vggt_ba_masks": {"method": "vggt", "args": ["--use_ba", "--use_masks"]},
    "dvlt": {"method": "dvlt", "args": []},
    "gluemap_masks": {"method": "gluemap", "args": ["--use_masks"]},
    "blast3r_masks": {"method": "blast3r", "args": ["--use_masks", "--keep_far_kpts"]},
    "loopmap_masks": {"method": "loopmap",
                      "args": ["--use_masks", "--mask_input", "--mask_fill", "1.0"]},
}


def roster(gt_root: Path, prepared: Path, published: Path, resolution: str) -> dict:
    """Map specimen -> (GT mesh, recipe) for every usable specimen."""
    found = {}
    for gt_dir in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        match = GT_NAME.match(gt_dir.name)
        if not match or match.group(3) != resolution:
            continue
        specimen = f"UF_Mammals_{match.group(1)}_{match.group(2)}"
        mesh = gt_dir / "mesh.obj"            # never a glob: some GT dirs hold stray OBJs
        scale = published / specimen / "scale.json"
        scene = prepared / specimen
        reasons = [why for why, ok in (
            ("no mesh.obj", mesh.is_file()),
            ("no prepared images", (scene / "images").is_dir()),
            ("no prepared masks", (scene / "masks").is_dir()),
            ("no published scale", scale.is_file())) if not ok]
        if not reasons:
            record = json.loads(scale.read_text())
            if not isinstance(record.get("scale_mm_per_model_unit"), (int, float)):
                reasons.append("published scale has no estimate")
        if reasons:
            print(f"  skip {specimen}: {', '.join(reasons)}")
            continue
        found[specimen] = (mesh, record["predeclared"])
    return found


def link(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        sys.exit(f"ERROR: {link_path} exists and is not a symlink")
    link_path.symlink_to(target.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True,
                        help="checkout whose workflow and src/ the tree runs")
    parser.add_argument("--gt", type=Path, default=DATA / "neurips/gt_20261118")
    parser.add_argument("--prepared", type=Path, default=DATA / "neurips/prepared")
    parser.add_argument("--published", type=Path, default=DATA / "neurips_eval",
                        help="per-specimen scale.json whose predeclared recipe is reused")
    parser.add_argument("--markers-from", type=Path,
                        default=Path("/blue/arthur.porto/ivilkhovyi3.gatech/benchmark/geom_full"))
    parser.add_argument("--toolkit", type=Path,
                        default=Path("/blue/arthur.porto/ivilkhovyi3.gatech/tools/pgt-toolkit"))
    parser.add_argument("--resolution", choices=("high", "low"), default="high")
    parser.add_argument("--backend", default="gw")
    parser.add_argument("--slurm-extra",
                        default="--partition=hpg-b200 --gpus=1")
    parser.add_argument("--only", action="append", help="limit to these specimens")
    args = parser.parse_args()

    found = roster(args.gt, args.prepared, args.published, args.resolution)
    if args.only:
        missing = sorted(set(args.only) - set(found))
        if missing:
            sys.exit(f"ERROR: not in the usable roster: {missing}")
        found = {s: found[s] for s in args.only}
    specimens = sorted(found)

    tree = args.tree
    for specimen, (mesh, _) in found.items():
        link(args.prepared / specimen / "images", tree / "inputs/images" / specimen)
        link(args.prepared / specimen / "masks", tree / "inputs/masks" / specimen)
        link(mesh, tree / "inputs/gt_artec" / specimen / "mesh.obj")
    adopted = adopt(args.markers_from / "markers", tree / "markers", specimens, False)
    unadopted = [s for s in specimens if not (tree / "markers" / s).exists()]

    config = {
        "name": tree.name,
        "question": f"geometry reached by a fixed {args.backend} reconstruction, "
                    "varying only the SfM",
        "repo": str(args.repo.resolve()),
        "toolkit": str(args.toolkit),
        "sources": {"gt": str(args.gt), "prepared": str(args.prepared),
                    "published_scales": str(args.published),
                    "markers": str(args.markers_from / "markers")},
        "roster": {"keep": specimens, "discard": [],
                   "rule": f"{args.resolution}-poly GT with prepared scene and published scale"},
        "references": {s: "mesh.obj" for s in specimens},
        "sfm_arms": ARMS,
        "backends": [args.backend],
        "train": True,
        "split": None,
        "gpu_resources": {"cpus": 14, "mem_mb": 96000, "minutes": 480,
                          "slurm_extra": args.slurm_extra},
    }
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (tree / "recipes.json").write_text(
        json.dumps({s: found[s][1] for s in specimens}, indent=2, sort_keys=True) + "\n")
    for directory in ("work/logs", "analysis"):
        (tree / directory).mkdir(parents=True, exist_ok=True)

    print(f"{tree}: {len(specimens)} specimens, {len(ARMS)} arms, backend {args.backend}")
    print(f"  markers adopted: {adopted} newly linked; to detect: {unadopted or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
