"""Compare SfM initialisations on the geometry of the meshes reconstructed from them.

    python src/utils/preprint_artifacts/sfm_benchmark.py \\
        --results ../output/fall_26_results/eval_results_20261213

Reads <results>/sfm_geometry.csv, one row per (specimen, SfM arm, backend) run, and
writes to <results>/analyses/sfm_benchmark/:

* summary.csv, table_summary.tex -- one row per arm: success counts, SfM time, mean rank,
  and median geometry scores.
* pairwise.csv, table_pairwise.tex -- specimens on which each arm beats each other arm.

Arms in EXCLUDED_ARMS are dropped. The rest are ranked within each specimen by
similarity-aligned F-score at RANK_METRIC; an arm with no mesh ties last. Medians cover only runs that produced a mesh (similarity scores)
or passed the scale check (rigid scores), so they flatter arms that fail often.
Tables need booktabs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

INPUT_FILE = "sfm_geometry.csv"
RANK_METRIC = "sim_f_1pct"
# Display names, in the order used to break ties in mean rank.
ARMS = {
    "colmap": "COLMAP",
    "glomap": "GLOMAP",
    "vggt": "VGGT",
    "vggt_ba": "VGGT + BA",
    "vggt_ba_masks": "VGGT + BA + masks",
    "dvlt": "DVLT",
    "blast3r_masks": "BLASt3R",
    "gluemap_masks": "GLUEMAP",
    "loopmap_masks": "LoopMap",
}
# Left out of every table, ranking and pairwise count.
EXCLUDED_ARMS = {"dvlt", "vggt_ba_masks"}
INCLUDED_ARMS = {k: v for k, v in ARMS.items() if k not in EXCLUDED_ARMS}
MESH_STATUSES = {"ok", "scale_rejected"}

# column: (header, format, +1 if higher is better else -1)
SUMMARY_COLUMNS = {
    "n_mesh": (r"Mesh", "{:.0f}", 1),
    "n_scaled": (r"Scaled", "{:.0f}", 1),
    "sim_chamfer_pct": (r"CD (\%) $\downarrow$", "{:.2f}", -1),
    "sim_f_0.5pct": (r"$F_{0.5\%}$ $\uparrow$", "{:.3f}", 1),
    "sim_f_1pct": (r"$F_{1\%}$ $\uparrow$", "{:.3f}", 1),
    "scale_error_pct": (r"Scale err. (\%) $\downarrow$", "{:.1f}", -1),
    "rigid_chamfer_mm": (r"CD (mm) $\downarrow$", "{:.2f}", -1),
    "rigid_f_0.5mm": (r"$F_{0.5\,\mathrm{mm}}$ $\uparrow$", "{:.3f}", 1),
    "rigid_f_1mm": (r"$F_{1\,\mathrm{mm}}$ $\uparrow$", "{:.3f}", 1),
}
SIM_COLUMNS = ["sim_chamfer_pct", "sim_f_0.5pct", "sim_f_1pct"]
RIGID_COLUMNS = ["scale_error_pct", "rigid_chamfer_mm", "rigid_f_0.5mm", "rigid_f_1mm"]


def load_runs(results: Path) -> pd.DataFrame:
    """Read the run table and check it holds one row per (specimen, arm)."""
    runs = pd.read_csv(results / INPUT_FILE)
    if runs["backend"].nunique() != 1:
        raise SystemExit(f"expected one backend, found {sorted(runs['backend'].unique())}")
    unknown = set(runs["arm"]) - set(ARMS)
    if unknown:
        raise SystemExit(f"no display name for arms {sorted(unknown)}; add them to ARMS")
    if runs.duplicated(["specimen", "arm"]).any():
        raise SystemExit("duplicate (specimen, arm) rows")
    runs = runs[~runs["arm"].isin(EXCLUDED_ARMS)].copy()
    counts = runs.groupby("specimen")["arm"].nunique()
    if counts.nunique() != 1:
        raise SystemExit(f"arms per specimen varies from {counts.min()} to {counts.max()}")
    runs["has_mesh"] = runs["status"].isin(MESH_STATUSES)
    runs["scale_error_pct"] = (runs["residual_scale"] - 1).abs() * 100
    return runs


def score_matrix(runs: pd.DataFrame) -> pd.DataFrame:
    """Return RANK_METRIC as specimen x arm, -inf where the arm produced no mesh."""
    scores = runs.assign(score=runs[RANK_METRIC].where(runs["has_mesh"], -np.inf))
    return scores.pivot(index="specimen", columns="arm", values="score")[list(INCLUDED_ARMS)]


def summarise(runs: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per arm, sorted by mean within-specimen rank."""
    ranks = pd.DataFrame(rankdata(-scores.to_numpy(), axis=1), index=scores.index,
                         columns=scores.columns)
    grouped = runs.groupby("arm")
    meshed = runs[runs["has_mesh"]].groupby("arm")
    scaled = runs[runs["status"] == "ok"].groupby("arm")
    summary = pd.DataFrame({
        "label": pd.Series(INCLUDED_ARMS),
        "n_specimens": grouped.size(),
        "n_mesh": grouped["has_mesh"].sum(),
        "n_scaled": grouped["status"].apply(lambda s: (s == "ok").sum()),
        "n_recon_failed": grouped["status"].apply(lambda s: (s == "recon_failed").sum()),
        "n_scale_rejected": grouped["status"].apply(lambda s: (s == "scale_rejected").sum()),
        "sfm_minutes": grouped["sfm_seconds"].median() / 60,
        "mean_rank": ranks.mean(),
        "wins": (ranks == 1).sum(),
        **{c: meshed[c].median() for c in SIM_COLUMNS},
        **{c: scaled[c].median() for c in RIGID_COLUMNS},
    })
    summary["order"] = range(len(summary))
    summary = summary.sort_values(["mean_rank", "order"]).drop(columns="order")
    summary.index.name = "arm"
    return summary


def pairwise(scores: pd.DataFrame) -> pd.DataFrame:
    """Count specimens on which the row arm scores strictly above the column arm."""
    values = scores.to_numpy()
    wins = (values[:, :, None] > values[:, None, :]).sum(axis=0)
    return pd.DataFrame(wins, index=scores.columns, columns=scores.columns)


def format_cell(value: float, fmt: str, best: bool) -> str:
    """Format one number for LaTeX, bold when best, a dash when missing."""
    if pd.isna(value):
        return "--"
    text = fmt.format(value)
    return rf"\textbf{{{text}}}" if best else text


def write_summary_table(summary: pd.DataFrame, output: Path) -> None:
    """Write the per-arm summary as a booktabs table, bolding the best value per column."""
    n_specimens = int(summary["n_specimens"].iloc[0])
    # Pick the best from printed values, so values that print the same are all bold.
    shown = {c: summary[c].map(lambda v, f=fmt: float(f.format(v)) if pd.notna(v) else np.nan)
             for c, (_, fmt, _) in SUMMARY_COLUMNS.items()}
    rows = []
    for arm, row in summary.iterrows():
        cells = [row["label"]]
        for column, (_, fmt, sign) in SUMMARY_COLUMNS.items():
            best = shown[column][arm] == (shown[column] * sign).max() * sign
            cells.append(format_cell(row[column], fmt, best))
        rows.append(" & ".join(cells) + r" \\")
    header = " & ".join(["Method", *(h for h, _, _ in SUMMARY_COLUMNS.values())]) + r" \\"
    body = "\n".join(rows)
    n_sim, n_rigid = len(SIM_COLUMNS), len(RIGID_COLUMNS)
    first_sim = 1 + 2 + 1
    (output / "table_summary.tex").write_text(rf"""\begin{{table*}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{l{"r" * len(SUMMARY_COLUMNS)}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Runs}} & \multicolumn{{{n_sim}}}{{c}}{{Similarity-aligned}} & \multicolumn{{{n_rigid}}}{{c}}{{Metric (rigid)}} \\
\cmidrule(lr){{2-3}} \cmidrule(lr){{{first_sim}-{first_sim + n_sim - 1}}} \cmidrule(lr){{{first_sim + n_sim}-{first_sim + n_sim + n_rigid - 1}}}
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{SfM initialisations compared over {n_specimens} specimens, each reconstructed
with the same surface backend. Mesh and Scaled count specimens that yielded a mesh and that
also passed the scale-bar check. Rows are sorted by mean within-specimen rank by
similarity-aligned $F_{{1\%}}$, with failed runs tied last. Other columns are medians: similarity-aligned
scores over runs with a mesh, as a percentage of the reference bounding-box diagonal;
metric scores over scaled runs, where scale error is $|s - 1|$ for the residual scale $s$
of the similarity fit. Medians exclude failed runs. Bold marks the best value in each
column.}}
\label{{tab:sfm-benchmark}}
\end{{table*}}
""")


def write_pairwise_table(wins: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    """Write the pairwise win counts, rows and columns in mean-rank order."""
    order = list(summary.index)
    wins = wins.loc[order, order]
    labels = summary["label"]
    n_specimens = int(summary["n_specimens"].iloc[0])
    rows = []
    for arm in order:
        cells = [labels[arm]]
        for other in order:
            if arm == other:
                cells.append("--")
            else:
                text = str(wins.loc[arm, other])
                cells.append(rf"\textbf{{{text}}}" if wins.loc[arm, other] > wins.loc[other, arm]
                             else text)
        rows.append(" & ".join(cells) + r" \\")
    header = " & ".join(["", *(rf"\rotatebox{{90}}{{{labels[a]}}}" for a in order)]) + r" \\"
    body = "\n".join(rows)
    (output / "table_pairwise.tex").write_text(rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{l{"r" * len(order)}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Pairwise comparison of SfM initialisations over {n_specimens} specimens. Each cell
counts the specimens on which the row method has a higher similarity-aligned $F_{{1\%}}$
than the column method; a run without a mesh loses to any run with one. Bold marks the
winner of each pair. Rows and columns are sorted by mean rank.}}
\label{{tab:sfm-pairwise}}
\end{{table}}
""")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: <results>/analyses/sfm_benchmark")
    args = parser.parse_args()

    runs = load_runs(args.results)
    scores = score_matrix(runs)
    summary = summarise(runs, scores)
    wins = pairwise(scores)

    output = args.output or args.results / "analyses" / "sfm_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv")
    wins.to_csv(output / "pairwise.csv")
    write_summary_table(summary, output)
    write_pairwise_table(wins, summary, output)
    print(f"{len(runs)} runs, {len(scores)} specimens, {len(INCLUDED_ARMS)} arms -> {output}")


if __name__ == "__main__":
    main()
