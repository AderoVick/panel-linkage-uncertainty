"""Summaries, tables and figures from the study's results/ directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_LABELS = {
    "oracle": "Oracle (true links)",
    "lsa_roster": "Assignment, roster order",
    "lsa_random": "Assignment, random tie-break",
    "forced_only": "Forced links only",
    "ties_mi": "MI over tied optima",
    "post_mi": "MI, identifier posterior",
    "joint_mi": "MI, joint model",
    "joint_pooled": "MI, joint model (pooled)",
}
PARAM_LABELS = {
    "churn": "Share changing state",
    "p_EU": "Employment to unemployment",
    "p_UE": "Unemployment to employment",
    "p_EN": "Employment to inactivity",
    "p_NE": "Inactivity to employment",
}
SCEN_SHORT = {
    "internal-light": "Names · light heaping",
    "internal-heavy": "Names · heavy heaping",
    "puf-light": "No names · light heaping",
    "puf-heavy": "No names · heavy heaping",
    "banded-light": "Age bands · light heaping",
    "banded-heavy": "Age bands · heavy heaping",
}

# Reference palette (light mode, static images): slot 1, chrome and inks.
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"


# --------------------------------------------------------------------------
# Summary statistics
# --------------------------------------------------------------------------


def summarise(out: Path) -> pd.DataFrame:
    out = Path(out)
    df = pd.read_csv(out / "replicates.csv.gz")
    g = df.groupby(["scenario", "method", "param"], sort=False)

    def agg(x: pd.DataFrame) -> pd.Series:
        R = len(x)
        err = x["est"] - x["truth"]
        cover = ((x["lo"] <= x["truth"]) & (x["truth"] <= x["hi"])).mean()
        truth = x["truth"].iloc[0]
        return pd.Series(dict(
            reps=R,
            truth=truth,
            mean_est=x["est"].mean(),
            bias=err.mean(),
            bias_mcse=err.std(ddof=1) / np.sqrt(R),
            rel_bias=err.mean() / truth,
            emp_se=x["est"].std(ddof=1),
            mean_se=x["se"].mean(),
            se_ratio=x["se"].mean() / x["est"].std(ddof=1),
            rmse=np.sqrt((err**2).mean()),
            coverage=cover,
            coverage_mcse=np.sqrt(cover * (1 - cover) / R),
            ci_width=(x["hi"] - x["lo"]).mean(),
        ))

    s = g.apply(agg).reset_index()
    oracle = s[s.method == "oracle"].set_index(["scenario", "param"])["rmse"]
    s["rmse_vs_oracle"] = s.apply(lambda r: r.rmse / oracle.loc[(r.scenario, r.param)], axis=1)
    s.to_csv(out / "summary.csv", index=False)

    diag = pd.read_csv(out / "diagnostics.csv")
    dsum = diag.drop(columns=["rep"]).groupby("scenario", sort=False).mean().reset_index()
    dsum.to_csv(out / "diagnostics_summary.csv", index=False)

    _write_markdown_tables(s, dsum, out)
    _key_numbers(s, dsum, out)
    return s


def _write_markdown_tables(s: pd.DataFrame, dsum: pd.DataFrame, out: Path) -> None:
    lines = []
    order = list(SCEN_SHORT)
    for p in ("churn", "p_EU", "p_UE"):
        lines.append(f"### {PARAM_LABELS[p]} (`{p}`)\n")
        lines.append("| Scenario | Method | Relative bias | RMSE ÷ oracle | 95% CI coverage | SE ratio |")
        lines.append("|---|---|---:|---:|---:|---:|")
        sp = s[s.param == p]
        for sc in order:
            for m in METHOD_LABELS:
                r = sp[(sp.scenario == sc) & (sp.method == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                lines.append(
                    f"| {SCEN_SHORT[sc]} | {METHOD_LABELS[m]} | {100 * r.rel_bias:+.1f}% | "
                    f"{r.rmse_vs_oracle:.2f} | {100 * r.coverage:.1f}% | {r.se_ratio:.2f} |"
                )
        lines.append("")
    lines.append("### Linkage diagnostics (working-age persons, mean over replicates)\n")
    lines.append("| Scenario | Households with tied optima | Persons with ambiguous status | "
                 "Correct link, roster order | Correct link, random tie-break | Correct link, joint MI |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for sc in order:
        r = dsum[dsum.scenario == sc]
        if r.empty:
            continue
        r = r.iloc[0]
        lines.append(
            f"| {SCEN_SHORT[sc]} | {100 * r.share_blocks_tied:.1f}% | {100 * r.share_domain_ambiguous:.2f}% | "
            f"{100 * r.acc_lsa_roster:.2f}% | {100 * r.acc_lsa_random:.2f}% | {100 * r.acc_joint:.2f}% |"
        )
    (out / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _key_numbers(s: pd.DataFrame, dsum: pd.DataFrame, out: Path) -> None:
    def get(sc, m, p, col):
        r = s[(s.scenario == sc) & (s.method == m) & (s.param == p)]
        return None if r.empty else float(r.iloc[0][col])

    k = {}
    for sc in SCEN_SHORT:
        for m in METHOD_LABELS:
            for p in ("churn", "p_EU", "p_UE"):
                for col in ("rel_bias", "coverage", "rmse_vs_oracle", "se_ratio"):
                    v = get(sc, m, p, col)
                    if v is not None:
                        k[f"{sc}/{m}/{p}/{col}"] = round(v, 4)
    for _, r in dsum.iterrows():
        for col in dsum.columns:
            if col != "scenario":
                k[f"{r.scenario}/diag/{col}"] = round(float(r[col]), 5)
    k["reps"] = int(s.reps.min())
    (out / "key_numbers.json").write_text(json.dumps(k, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 9.5,
        "axes.titleweight": "semibold",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def make_figures(out: Path, figdir: Path, models=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _style()
    out, figdir = Path(out), Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(out / "summary.csv")
    dsum = pd.read_csv(out / "diagnostics_summary.csv")
    _fig_ambiguity(dsum, figdir / "fig2_ambiguity.png")
    _fig_metric(s, "bias", figdir / "fig3_bias.png")
    _fig_metric(s, "coverage", figdir / "fig4_coverage.png")
    _fig_calibration(pd.read_csv(out / "calibration.csv"), figdir / "fig5_calibration.png")
    if models is not None:
        _fig_example(models, figdir / "fig1_example_household.png")


def _fig_ambiguity(dsum: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    order = [k for k in SCEN_SHORT if k in set(dsum.scenario)]
    d = dsum.set_index("scenario").loc[order]
    labels = [SCEN_SHORT[k] for k in order]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    panels = [
        ("share_domain_ambiguous", "Working-age people whose link differs\nacross minimum-cost matchings", 100),
        ("acc_lsa_random", "Working-age people given the wrong link\nby one assignment (random tie-break)", 100),
    ]
    y = np.arange(len(order))[::-1]
    for ax, (col, title, mult) in zip(axes, panels):
        v = (d[col] if col != "acc_lsa_random" else 1 - d[col]).to_numpy() * mult
        ax.barh(y, v, height=0.5, color=SERIES_1, zorder=3)
        for yi, vi in zip(y, v):
            ax.text(vi + v.max() * 0.02, yi, f"{vi:.2f}%", va="center", ha="left", color=INK, fontsize=8.5)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, v.max() * 1.25)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("percent")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, labels)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_metric(s: pd.DataFrame, metric: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    params = ["churn", "p_EU", "p_UE"]
    scen = [k for k in SCEN_SHORT if k in set(s.scenario)]
    methods = [m for m in METHOD_LABELS if m in set(s.method)]
    fig, axes = plt.subplots(len(params), len(scen), figsize=(2.05 * len(scen) + 1.6, 2.25 * len(params)),
                             sharey=True, squeeze=False)
    y = np.arange(len(methods))[::-1]
    for r, p in enumerate(params):
        sp = s[s.param == p]
        if metric == "bias":
            lim = np.nanmax(np.abs(sp.rel_bias) + 2 * sp.bias_mcse / sp.truth) * 100 * 1.15
        for c, sc in enumerate(scen):
            ax = axes[r, c]
            d = sp[sp.scenario == sc].set_index("method").reindex(methods)
            if metric == "bias":
                v = 100 * d.rel_bias.to_numpy()
                e = 100 * 2 * d.bias_mcse.to_numpy() / d.truth.to_numpy()
                ax.axvline(0, color=INK_2, lw=1.2, ls=(0, (6, 4)), zorder=2)
                ax.set_xlim(-lim, lim)
            else:
                v = 100 * d.coverage.to_numpy()
                e = 100 * 2 * d.coverage_mcse.to_numpy()
                ax.axvline(95, color=INK_2, lw=1.2, ls=(0, (6, 4)), zorder=2)
                ax.set_xlim(min(60, np.nanmin(v - e) - 3), 100)
            ax.hlines(y, v - e, v + e, color=SERIES_1, lw=2, zorder=3, alpha=0.45)
            ax.scatter(v, y, s=34, color=SERIES_1, edgecolor=SURFACE, linewidth=1.5, zorder=4)
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            if r == 0:
                ax.set_title(SCEN_SHORT[sc], loc="left", fontsize=8.8)
            if r == len(params) - 1:
                ax.set_xlabel("relative bias, %" if metric == "bias" else "coverage of 95% interval, %")
        axes[r, 0].set_yticks(y, [METHOD_LABELS[m] for m in methods])
        axes[r, 0].set_ylabel(PARAM_LABELS[p], color=INK, fontsize=9, fontweight="semibold", labelpad=8)
    note = ("Dots: mean over replicates; bars: ±2 Monte Carlo standard errors. Dashed line: "
            + ("no bias." if metric == "bias" else "nominal 95%."))
    fig.text(0.01, -0.01, note, color=INK_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_calibration(cal: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    scen = [k for k in SCEN_SHORT if k in set(cal.scenario)]
    fig, axes = plt.subplots(1, len(scen), figsize=(2.0 * len(scen) + 0.4, 2.55), sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scen):
        d = cal[(cal.scenario == sc) & (cal.n > 0)]
        mid = d.sum_prob / d.n
        obs = d.sum_true / d.n
        ax.plot([0, 1], [0, 1], color=INK_2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        keep = d.n >= 30
        ax.plot(mid[keep], obs[keep], color=SERIES_1, lw=2, zorder=3, solid_capstyle="round")
        ax.scatter(mid[keep], obs[keep], s=22, color=SERIES_1, edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(SCEN_SHORT[sc], loc="left", fontsize=8.3)
        ax.set_xlabel("posterior link probability")
        ax.set_aspect("equal")
    axes[0, 0].set_ylabel("share that are true links")
    fig.text(0.01, -0.04, "Candidate links of working-age people, binned in 0.05 steps (bins with 30+ links). "
             "Dashed line: perfect calibration.", color=INK_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def example_household(models):
    """An illustrative household with two brothers in the same age band."""
    from .exact import analyse_block
    from .survey import SCENARIO_BY_KEY, Reports, comparison_levels

    scen = SCENARIO_BY_KEY["banded-heavy"]
    m = models[scen.key]
    # wave 1: head 47 M, spouse 42 F, sons 23 and 21, daughter 16, grandmother 71 F
    w1 = dict(sex=[0, 1, 0, 0, 1, 1], age=[47, 42, 23, 21, 16, 71], rel=[0, 1, 2, 2, 2, 4])
    # wave 2: same people one quarter later (one birthday), grandmother has died, a grandchild born
    w2 = dict(sex=[0, 1, 0, 0, 1, 0], age=[47, 42, 24, 21, 16, 0], rel=[0, 1, 2, 2, 2, 3])
    r1 = Reports(np.array(w1["sex"]), np.array(w1["age"]) // 5, np.array(w1["rel"]), np.full(6, -1))
    r2 = Reports(np.array(w2["sex"]), np.array(w2["age"]) // 5, np.array(w2["rel"]), np.full(6, -1))
    i, j = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    C = m.link_cost(comparison_levels(r1, r2, i.ravel(), j.ravel(), scen)).reshape(6, 6)
    ba = analyse_block(C, scale=1000.0, rng=np.random.default_rng(0), n_draws=1)
    names1 = ["Head, M 47", "Spouse, F 42", "Son, M 23", "Son, M 21", "Daughter, F 16", "Mother, F 71"]
    names2 = ["Head, M 47", "Spouse, F 42", "Son, M 24", "Son, M 21", "Daughter, F 16", "Grandchild, M 0"]
    return ba, names1, names2


def _fig_example(models, path: Path) -> None:
    import matplotlib.pyplot as plt

    ba, n1, n2 = example_household(models)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axis("off")
    yl = np.arange(len(n1))[::-1]
    yr = np.arange(len(n2))[::-1]
    xl, xr = 0.0, 1.0
    forced = ba.link_count == ba.count
    for i in range(len(n1)):
        for j in range(len(n2)):
            p = ba.link_prob[i, j]
            if forced[i, j]:
                ax.plot([xl, xr], [yl[i], yr[j]], color=SERIES_1, lw=2, zorder=2, solid_capstyle="round")
            elif ba.link_count[i, j] > 0 or p > 0.05:
                ax.plot([xl, xr], [yl[i], yr[j]], color=SERIES_2, lw=2, zorder=2, solid_capstyle="round")
                # Straight links are labelled near the right end and crossing
                # links near the left end, so the labels never stack.
                t = 0.8 if yl[i] == yr[j] else 0.22
                xm, ym = xl + t * (xr - xl), yl[i] + t * (yr[j] - yl[i])
                ax.text(xm, ym, f"{p:.2f}", color=INK, fontsize=8, ha="center", va="center", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none"))
    for i, t in enumerate(n1):
        ax.scatter([xl], [yl[i]], s=60, color=INK_2, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(xl - 0.04, yl[i], t, ha="right", va="center", color=INK, fontsize=9)
        note = None
        if ba.row_free_count[i] == ba.count:
            note = "left the household (forced)"
        elif not forced[i].any():
            note = "link ambiguous"
        if note:
            ax.text(xl - 0.04, yl[i] - 0.36, note, ha="right", va="center", color=INK_2, fontsize=7.8)
    for j, t in enumerate(n2):
        ax.scatter([xr], [yr[j]], s=60, color=INK_2, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.text(xr + 0.04, yr[j], t, ha="left", va="center", color=INK, fontsize=9)
        if ba.col_free_count[j] == ba.count:
            ax.text(xr + 0.04, yr[j] - 0.36, "entrant (forced)", ha="left", va="center", color=INK_2, fontsize=7.8)
    ax.text(xl, len(n1) - 0.2, "Wave 1 roster", ha="center", color=INK, fontsize=9.5, fontweight="semibold")
    ax.text(xr, len(n2) - 0.2, "Wave 2 roster", ha="center", color=INK, fontsize=9.5, fontweight="semibold")
    ax.plot([], [], color=SERIES_1, lw=2, label="forced link (in every minimum-cost matching)")
    ax.plot([], [], color=SERIES_2, lw=2, label="possible link (in some), labelled with posterior probability")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1, fontsize=8.5,
              labelcolor=INK)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(-0.8, len(n1) + 0.2)
    fig.savefig(path)
    plt.close(fig)
