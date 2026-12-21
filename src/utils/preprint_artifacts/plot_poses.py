"""Plot COLMAP camera poses for the five worst COLMAP arms in sfm_geometry.csv.

"Worst" means the highest sim_chamfer_pct, the scale-free Chamfer distance in
percent of the GT diagonal. Each specimen was shot with three cameras on a
turntable, so the poses are coloured by camera. The scene is rotated so that the
turntable axis (the mean normal of the three camera rings) points up.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycolmap
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[3]
CSV = REPO / "output/results/neurips_sfm_benchmarks/analysis/sfm_geometry.csv"
PREPARED = REPO / "data/photogrammetry/neurips/prepared"

# Categorical slots 1-3 of the dataviz default palette, light mode.
CAMERA_COLOURS = {"camera1": "#257de0", "camera2": "#f47230", "camera3": "#00b894"}
POINT_COLOUR = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def turntable_frame(centres, groups, downs):
    """Return a rotation whose third row is the turntable axis.

    Each camera can cover several parallel rings (the specimen is flipped between
    passes), so a plane fit per camera is wrong. Steps between consecutive views
    of one ring are tangent to it, so the axis is the direction they least span.
    """
    steps = []
    for g in np.unique(groups):
        c = centres[groups == g]
        d = np.diff(c, axis=0)
        n = np.linalg.norm(d, axis=1)
        steps.append(d[n < 3 * np.median(n)])
    steps = np.concatenate(steps)
    _, _, vt = np.linalg.svd(steps, full_matrices=False)
    up = vt[2]
    # Turntable cameras are upright: their image "down" axis points against up.
    if downs.mean(0) @ up > 0:
        up = -up
    x = np.cross(up, [1.0, 0, 0])
    if np.linalg.norm(x) < 1e-3:
        x = np.cross(up, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    return np.stack([x, y, up])


def ring_breaks(path):
    """Indices where consecutive views jump to another ring."""
    n = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.where(n > 3 * np.median(n))[0] + 1


def frustum_lines(image, camera, depth):
    """Line segments of a camera frustum in world coordinates."""
    f = camera.focal_length
    w, h = camera.width / (2 * f), camera.height / (2 * f)
    corners_cam = np.array([[-w, -h, 1], [w, -h, 1], [w, h, 1], [-w, h, 1]]) * depth
    world_from_cam = image.cam_from_world().inverse()
    corners = np.array([world_from_cam * c for c in corners_cam])
    centre = image.projection_center()
    segs = [(centre, c) for c in corners]
    segs += [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    return segs


def load(specimen):
    rec = pycolmap.Reconstruction(PREPARED / specimen / "sparse/0")
    images = sorted(rec.images.values(), key=lambda im: im.name)
    groups = np.array([im.name.split("_")[0] for im in images])
    centres = np.array([im.projection_center() for im in images])
    points = np.array([p.xyz for p in rec.points3D.values()])
    lo, hi = np.percentile(points, [1, 99], axis=0)
    points = points[np.all((points >= lo) & (points <= hi), axis=1)]

    downs = np.array([im.cam_from_world().rotation.matrix()[1] for im in images])
    R = turntable_frame(centres, groups, downs)
    origin = points.mean(0)
    centres_t = (centres - origin) @ R.T
    points_t = (points - origin) @ R.T
    depth = 0.07 * np.median(np.linalg.norm(centres_t, axis=1))
    frusta = [
        [((a - origin) @ R.T, (b - origin) @ R.T)
         for a, b in frustum_lines(im, rec.cameras[im.camera_id], depth)]
        for im in images
    ]
    return dict(images=images, groups=groups, centres=centres_t, points=points_t,
                frusta=frusta, rec=rec)


def style_3d(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.set_axis_off()


def draw_triad(ax, lim, axes):
    """Small labelled X/Y/Z arrows in the lower-left corner of the scene."""
    o = np.array([-0.85, -0.85, -0.85]) * lim
    L = 0.22 * lim
    for k, name in enumerate("XYZ"):
        if name not in axes:
            continue
        e = np.eye(3)[k] * L
        ax.quiver(*o, *e, color=TEXT_2, lw=1.1, arrow_length_ratio=0.25)
        ax.text(*(o + 1.3 * e), name, color=TEXT, fontsize=10, ha="center", va="center")


def draw_scene(ax, d, view):
    pts = d["points"]
    lim = np.abs(d["centres"][:, 2]).max() * 1.1
    cx, cy = d["centres"][:, :2].mean(0)
    ax.plot([cx, cx], [cy, cy], [-lim, lim], color=TEXT_2, lw=0.8, ls=(0, (4, 3)), alpha=0.6)
    ax.scatter(*pts.T, s=0.4, c=POINT_COLOUR, alpha=0.35, linewidths=0, depthshade=False)
    for g, colour in CAMERA_COLOURS.items():
        sel = np.where(d["groups"] == g)[0]
        if not len(sel):
            continue
        path = d["centres"][sel]
        for seg in np.split(path, ring_breaks(path)):
            ax.plot(*seg.T, color=colour, lw=0.6, alpha=0.45)
        for i in sel:
            for a, b in d["frusta"][i]:
                ax.plot(*np.stack([a, b]).T, color=colour, lw=0.7, alpha=0.9)
    ax.view_init(*view)


# name -> (panel title, (elevation, azimuth), axes drawn in the corner triad)
VIEWS = {
    "oblique": ("Oblique: elevation 22° above X–Y, azimuth −60° from X", (22, -60), "XYZ"),
    "xy": ("Projected on the X–Y plane (looking down Z)", (90, -90), "XY"),
    "yz": ("Projected on the Y–Z plane (looking along −X)", (0, 0), "YZ"),
    "xz": ("Projected on the X–Z plane (looking along +Y)", (0, -90), "XZ"),
}


def figure(specimen, row, out_dir, view_names):
    d = load(specimen)
    lim = 1.05 * np.abs(d["centres"]).max()
    fig = plt.figure(figsize=(15, 6), dpi=200, facecolor="white")
    for k, name in enumerate(view_names):
        title, view, axes = VIEWS[name]
        ax = fig.add_subplot(1, len(view_names), k + 1, projection="3d", computed_zorder=False)
        ax.set_proj_type("ortho")
        draw_scene(ax, d, view)
        style_3d(ax, lim)
        draw_triad(ax, lim, axes)
        ax.text2D(0.5, 0.97, title, transform=ax.transAxes, ha="center", va="top",
                  color=TEXT_2, fontsize=11)

    counts = {g: int((d["groups"] == g).sum()) for g in CAMERA_COLOURS}
    handles = [Line2D([], [], color=c, lw=2.2, label=f"{g}  ({counts[g]} views)")
               for g, c in CAMERA_COLOURS.items()]
    handles.append(Line2D([], [], color=TEXT_2, lw=0.8, ls=(0, (4, 3)),
                          label="turntable axis (Z)"))
    handles.append(Line2D([], [], color=POINT_COLOUR, marker="o", ls="", ms=4,
                          label=f"sparse points ({len(d['rec'].points3D):,})"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=10, labelcolor=TEXT)

    name = specimen.replace("UF_", "UF ").replace("_", " ")
    fig.text(0.02, 0.95, f"COLMAP camera poses for {name}", fontsize=16,
             color=TEXT, weight="bold", va="top")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.90, bottom=0.07, wspace=0.0)
    out = out_dir / f"{row['rank']}_{specimen}.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--views", default="oblique,xy,xz",
                    help=f"comma-separated panels, left to right, from: {', '.join(VIEWS)}")
    args = ap.parse_args()
    view_names = args.views.split(",")
    unknown = set(view_names) - set(VIEWS)
    if unknown:
        ap.error(f"unknown views: {', '.join(sorted(unknown))}")

    df = pd.read_csv(CSV)
    worst = (df[(df.arm == "colmap") & (df.status == "ok")]
             .sort_values("sim_chamfer_pct", ascending=False).head(args.n).reset_index(drop=True))
    worst["rank"] = worst.index + 1
    plt.rcParams["font.family"] = "DejaVu Sans"
    for _, row in worst.iterrows():
        print(figure(row.specimen, row, args.out, view_names))


if __name__ == "__main__":
    main()
