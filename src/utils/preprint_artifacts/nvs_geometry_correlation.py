"""Within-specimen Spearman and Kendall (tau-b) correlation of NVS and geometry metrics.

For each specimen, asks whether an NVS metric and a geometry metric rank the
reconstruction methods the same way.

    python src/utils/preprint_artifacts/nvs_geometry_correlation.py \\
        --results ../output/fall_26_results/eval_results_20261213

Uses each <specimen>/colmap-<method>/ holding both metric files, except
those in EXCLUDED_METHODS, and writes to
<results>/analyses/nvs_geometry_correlation/:

* metrics.csv -- the joined input table, one row per run.
* per_specimen.csv -- one row per specimen and metric pair, correlated across methods.
* within_specimen.csv -- those coefficients summarised over specimens, with bootstrap CIs.
* heatmap_spearman, heatmap_kendall (.pdf, .png) -- mean coefficients; bold marks those
  with the expected sign.
* table_spearman.tex, table_kendall.tex -- the heatmap values; need booktabs and float.

Coefficients are raw. ``expected_sign`` is the sign they take if the two metrics agree,
e.g. -1 for PSNR (higher is better) against Chamfer distance (lower is better).
Per-specimen p-values are exact but uncorrected, and weak with only a few methods.
Needs seaborn (``pip install --no-deps seaborn`` in the ``photogrammetry`` env).
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, rankdata

GEOMETRY_FILE = "geometry_similarity_unconfirmed_units.json"
NVS_FILE = "nvs_ring/nvs_metrics.json"
EXCLUDED_METHODS = {"meshroom"}

# +1 when higher is better, -1 when lower is better.
NVS = {"psnr": 1, "ssim": 1, "lpips": -1, "dists": -1}
GEOMETRY = {"chamfer_mean_pct": -1, "fscore@0.1pct": 1, "fscore@0.25pct": 1,
            "fscore@0.5pct": 1, "fscore@1pct": 1}
# Heatmap columns and rows, in display order; arrows give the better direction.
NVS_LABELS = {"psnr": r"PSNR $\uparrow$", "ssim": r"SSIM $\uparrow$",
              "lpips": r"LPIPS $\downarrow$", "dists": r"DISTS $\downarrow$"}
GEOMETRY_LABELS = {"chamfer_mean_pct": r"$CD\%$ $\downarrow$",
                   "fscore@0.1pct": r"$F_{0.1\%}$ $\uparrow$",
                   "fscore@0.5pct": r"$F_{0.5\%}$ $\uparrow$"}
COLOUR_LIMIT = 0.5
PAIRS = [(n, g) for n in NVS for g in GEOMETRY]


def load_runs(results: Path) -> pd.DataFrame:
    """Join both metric files into one row per (specimen, method) run."""
    rows = []
    for geometry_path in sorted(results.glob(f"*/colmap-*/{GEOMETRY_FILE}")):
        run = geometry_path.parent
        method = run.name.removeprefix("colmap-")
        if method in EXCLUDED_METHODS or not (run / NVS_FILE).is_file():
            continue
        geometry = json.loads(geometry_path.read_text())
        nvs = json.loads((run / NVS_FILE).read_text())
        rows.append({"specimen": run.parent.name, "method": method,
                     **{k: nvs[k] for k in NVS}, **{k: geometry[k] for k in GEOMETRY}})
    if not rows:
        raise SystemExit(f"no runs with both metric files under {results}")
    runs = pd.DataFrame(rows)
    if not np.isfinite(runs[[*NVS, *GEOMETRY]].to_numpy(dtype=float)).all():
        raise SystemExit("non-finite metric values; refusing to rank them")
    return runs


def spearman_exact(x: np.ndarray, y: np.ndarray, orders: np.ndarray) -> tuple[float, float]:
    """Return rho and its exact two-sided p-value over every ordering of y."""
    x, y = rankdata(x), rankdata(y)
    x, y = x - x.mean(), y - y.mean()
    scale = np.sqrt((x @ x) * (y @ y))
    if scale == 0:
        return np.nan, np.nan
    rho = x @ y / scale
    null = y[orders] @ x / scale
    return rho, (np.abs(null) >= abs(rho) - 1e-12).mean()


def correlate_specimens(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per specimen and metric pair, correlated across methods."""
    rows = []
    for specimen, group in runs.groupby("specimen"):
        # scipy's Spearman p-value is a large-sample approximation, so enumerate instead.
        orders = np.array(list(permutations(range(len(group)))))
        for nvs, geometry in PAIRS:
            x, y = group[nvs].to_numpy(), group[geometry].to_numpy()
            rho, rho_p = spearman_exact(x, y, orders)
            tau, tau_p = kendalltau(x, y)
            rows.append({"specimen": specimen, "nvs_metric": nvs, "geometry_metric": geometry,
                         "expected_sign": NVS[nvs] * GEOMETRY[geometry], "n_methods": len(group),
                         "spearman_rho": rho, "spearman_p": rho_p,
                         "kendall_tau": tau, "kendall_p": tau_p})
    return pd.DataFrame(rows)


def summarise_specimens(per_specimen: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Average per-specimen coefficients, with 95% CIs from resampling specimens."""
    n_specimens = per_specimen["specimen"].nunique()
    draws = np.random.default_rng(seed).integers(n_specimens, size=(n_boot, n_specimens))
    rows = []
    for (nvs, geometry), group in per_specimen.groupby(["nvs_metric", "geometry_metric"], sort=False):
        sign = NVS[nvs] * GEOMETRY[geometry]
        row = {"nvs_metric": nvs, "geometry_metric": geometry, "expected_sign": sign,
               "n_specimens": n_specimens}
        for column in ("spearman_rho", "kendall_tau"):
            values = group[column].to_numpy()
            # A constant metric within a specimen has no defined ranking.
            if np.isnan(values).any():
                raise SystemExit(f"undefined {column} for {nvs} vs {geometry}")
            low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
            row |= {f"{column}_mean": values.mean(), f"{column}_median": np.median(values),
                    f"{column}_ci_low": low, f"{column}_ci_high": high,
                    f"{column}_frac_expected_sign": (values * sign > 0).mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def plot_heatmaps(summary: pd.DataFrame, output: Path) -> None:
    """Draw one heatmap of mean coefficients per correlation measure, on a shared scale."""
    figures = {"spearman": ("spearman_rho_mean", r"Mean Spearman $\rho$"),
               "kendall": ("kendall_tau_mean", r"Mean Kendall $\tau$")}
    largest = max(summary[column].abs().max() for column, _ in figures.values())
    limit = max(COLOUR_LIMIT, np.ceil(largest * 10) / 10)
    cmap = sns.blend_palette(["#b3282d", "#efefef", "#1f5fa8"], as_cmap=True)
    style = {"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral"],
             "font.size": 11, "pdf.fonttype": 42}

    def grid(column: str) -> pd.DataFrame:
        table = summary.pivot(index="geometry_metric", columns="nvs_metric", values=column)
        return table.loc[list(GEOMETRY_LABELS), list(NVS_LABELS)]

    for name, (column, label) in figures.items():
        mean = grid(column)
        agrees = (mean * grid("expected_sign") > 0).to_numpy().ravel()
        text = mean.map(lambda v: f"{v:.2f}".replace("-", "\N{MINUS SIGN}"))
        with sns.axes_style("white"), plt.rc_context(style):
            fig, ax = plt.subplots(figsize=(4.2, 2.4), layout="constrained")
            sns.heatmap(mean, ax=ax, annot=text, fmt="", cmap=cmap, vmin=-limit, vmax=limit,
                        linewidths=2, linecolor="white", cbar=False,
                        xticklabels=list(NVS_LABELS.values()),
                        yticklabels=list(GEOMETRY_LABELS.values()))
            for annotation, bold in zip(ax.texts, agrees, strict=True):
                annotation.set_fontweight("bold" if bold else "normal")
            ax.set(xlabel="", ylabel="")
            ax.tick_params(length=0)
            ax.tick_params(axis="y", rotation=0)
            colourbar = fig.colorbar(ax.collections[0], ax=ax, ticks=[-limit, 0, limit],
                                     label=label, aspect=14, pad=0.02)
            colourbar.outline.set_visible(False)
            for suffix in ("pdf", "png"):
                fig.savefig(output / f"heatmap_{name}.{suffix}", dpi=300)
            plt.close(fig)


def write_tables(summary: pd.DataFrame, output: Path) -> None:
    """Write one LaTeX table per correlation measure, bold where the sign is as expected."""
    cells = summary.set_index(["geometry_metric", "nvs_metric"])
    n_specimens = summary["n_specimens"].iloc[0]
    tables = {"spearman": ("spearman_rho_mean", r"Spearman correlation ($\rho$)"),
              "kendall": ("kendall_tau_mean", r"Kendall correlation ($\tau$)")}
    for name, (column, description) in tables.items():
        lines = [" & ".join(["Metric", *NVS_LABELS.values()]) + r" \\", r"\midrule"]
        for geometry, geometry_label in GEOMETRY_LABELS.items():
            row = [geometry_label]
            for nvs in NVS_LABELS:
                cell = cells.loc[(geometry, nvs)]
                value = f"{cell[column]:.2f}"
                agrees = cell[column] * cell["expected_sign"] > 0
                row.append(rf"$\mathbf{{{value}}}$" if agrees else f"${value}$")
            lines.append(" & ".join(row) + r" \\")
        body = "\n".join(lines)
        (output / f"table_{name}.tex").write_text(rf"""\begin{{table}}[H]
\centering
\small
\setlength{{\tabcolsep}}{{7pt}}
\begin{{tabular}}{{lrrrr}}
\toprule
{body}
\bottomrule
\end{{tabular}}
\caption{{Mean within-specimen {description} between NVS and geometry metrics over
{n_specimens} specimens. Arrows indicate the better direction for each metric. Bold marks
correlations whose sign is consistent with agreement between the two metrics; it does not
indicate statistical significance.}}
\label{{tab:geom-nvs-correlation-{name}}}
\end{{table}}
""")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        help="default: <results>/analyses/nvs_geometry_correlation")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = load_runs(args.results)
    counts = runs.groupby("specimen").size()
    if counts.nunique() != 1:
        print(f"warning: methods per specimen varies from {counts.min()} to {counts.max()}")

    output = args.output or args.results / "analyses" / "nvs_geometry_correlation"
    output.mkdir(parents=True, exist_ok=True)
    per_specimen = correlate_specimens(runs)
    tables = {
        "metrics": runs,
        "per_specimen": per_specimen,
        "within_specimen": summarise_specimens(per_specimen, args.bootstrap, args.seed),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_heatmaps(tables["within_specimen"], output)
    write_tables(tables["within_specimen"], output)
    print(f"{len(runs)} runs, {len(counts)} specimens, {runs['method'].nunique()} methods, "
          f"{len(PAIRS)} metric pairs -> {output}")


if __name__ == "__main__":
    main()
