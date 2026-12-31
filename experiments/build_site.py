"""Build the GitHub Pages site in docs/ from the study's outputs.

    python experiments/build_site.py            # site and docs/paper.pdf
    python experiments/build_site.py --no-pdf   # site only

Reads results/ (written by run_study.py), figures/, paper/paper.md and the
templates in site/, and writes docs/.  Every number on the site comes from
results/, so the site cannot drift from the study.  Requires the optional
``markdown`` package (``pip install -e ".[site]"``).  The PDF is printed by
experiments/build_pdf.py with Edge or Chrome.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SITE = ROOT / "site"
BASE_URL = "https://aderovick.github.io/panel-linkage-uncertainty/"
REPO_URL = "https://github.com/AderoVick/panel-linkage-uncertainty"
PAPER_DESCRIPTION = (
    "How do tied record matches affect estimates of labour market transitions? A panel survey "
    "simulation compares tie-breaking rules and Bayesian linkage."
)

SCEN_LABEL = {
    "internal-light": "Names, single-year age, light heaping",
    "internal-heavy": "Names, single-year age, heavy heaping",
    "puf-light": "No names, single-year age, light heaping",
    "puf-heavy": "No names, single-year age, heavy heaping",
    "banded-light": "No names, 5-year age bands, light heaping",
    "banded-heavy": "No names, 5-year age bands, heavy heaping",
}


def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    text = f"{100 * x:+.{digits}f}%" if signed else f"{100 * x:.{digits}f}%"
    return text.replace("-", "\u2212")  # typographic minus sign


def model_json() -> dict:
    """Fitted field weights for the demo, from results/scoring_models.csv."""
    sm = pd.read_csv(RESULTS / "scoring_models.csv")
    out = {"default": "banded-heavy", "scenarios": {}}
    for key in ("banded-heavy", "puf-heavy", "banded-light", "puf-light"):
        d = sm[sm.scenario == key]
        weights = {}
        for f in ("sex", "age", "rel"):
            w = d[d.field == f].sort_values("level")["log_mu_nats"].to_numpy()
            weights[f] = [int(round(1000 * v)) for v in w]
        log_rho = float(d[(d.field == "prior") & (d.level == "log_rho")]["log_mu_nats"].iloc[0])
        out["scenarios"][key] = {
            "label": SCEN_LABEL[key],
            "banded": key.startswith("banded"),
            "log_rho": int(round(1000 * log_rho)),
            "weights": weights,
        }
    return out


def results_table(summary: pd.DataFrame, param: str) -> str:
    methods = ["lsa_roster", "lsa_random", "forced_only", "ties_mi", "post_mi", "joint_mi", "joint_pooled"]
    names = {
        "lsa_roster": "Assignment, roster order", "lsa_random": "Assignment, random tie-break",
        "forced_only": "Forced links only", "ties_mi": "MI over tied optima",
        "post_mi": "MI, identifier posterior", "joint_mi": "MI, joint model",
        "joint_pooled": "MI, joint model (pooled)", "oracle": "Oracle (true links)",
    }
    scen = ["puf-heavy", "banded-light", "banded-heavy"]
    head = "".join(f'<th class="num" colspan="2">{html.escape(SCEN_LABEL[s])}</th>' for s in scen)
    sub = "".join('<th class="num">Rel. bias</th><th class="num">Coverage</th>' for _ in scen)
    rows = []
    for m in ["oracle"] + methods:
        cells = []
        for s in scen:
            r = summary[(summary.scenario == s) & (summary.method == m) & (summary.param == param)]
            if r.empty:
                cells.append('<td class="num">–</td><td class="num">–</td>')
                continue
            r = r.iloc[0]
            cells.append(f'<td class="num">{pct(r.rel_bias, 1, True)}</td><td class="num">{pct(r.coverage, 1)}</td>')
        rows.append(f"<tr><th scope=\"row\">{names[m]}</th>{''.join(cells)}</tr>")
    return (
        '<div class="table-scroll"><table><thead><tr><th></th>' + head + "</tr><tr><th>Method</th>" + sub
        + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def protect_math(text: str):
    """Swap $...$ and $$...$$ for placeholders so markdown leaves them alone."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, text)
    return text, store


def restore_math(text: str, store) -> str:
    def put(m):
        s = store[int(m.group(1))]
        if s.startswith("$$"):
            return "\\[" + html.escape(s[2:-2], quote=False) + "\\]"
        return "\\(" + html.escape(s[1:-1], quote=False) + "\\)"

    return re.sub(r"@@MATH(\d+)@@", put, text)


def render_paper() -> str:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)  # front matter
    src = src.replace("](../figures/", "](figures/")
    body, store = protect_math(src)
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    out = restore_math(out, store)
    return out


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def main() -> None:
    summary = pd.read_csv(RESULTS / "summary.csv")
    diag = pd.read_csv(RESULTS / "diagnostics_summary.csv").set_index("scenario")
    truth = pd.read_csv(RESULTS / "truth.csv").set_index("param")["truth"]

    def val(s, m, p, col):
        return float(summary[(summary.scenario == s) & (summary.method == m) & (summary.param == p)][col].iloc[0])

    values = {
        "reps": int(summary.reps.min()),
        "truth_churn": f"{truth['churn']:.4f}",
        "tied_bh": pct(diag.loc["banded-heavy", "share_blocks_tied"]),
        "amb_bh": pct(diag.loc["banded-heavy", "share_domain_ambiguous"]),
        "amb_ph": pct(diag.loc["puf-heavy", "share_domain_ambiguous"]),
        "churn_bias_random_bh": pct(val("banded-heavy", "lsa_random", "churn", "rel_bias"), 1, True),
        "churn_bias_roster_bh": pct(val("banded-heavy", "lsa_roster", "churn", "rel_bias"), 1, True),
        "churn_bias_forced_bh": pct(val("banded-heavy", "forced_only", "churn", "rel_bias"), 1, True),
        "churn_bias_post_bh": pct(val("banded-heavy", "post_mi", "churn", "rel_bias"), 1, True),
        "churn_bias_joint_bh": pct(val("banded-heavy", "joint_mi", "churn", "rel_bias"), 1, True),
        "churn_cov_random_bh": pct(val("banded-heavy", "lsa_random", "churn", "coverage"), 0),
        "churn_cov_post_bh": pct(val("banded-heavy", "post_mi", "churn", "coverage"), 0),
        "churn_cov_joint_bh": pct(val("banded-heavy", "joint_mi", "churn", "coverage"), 0),
        "table_churn": results_table(summary, "churn"),
        "table_pue": results_table(summary, "p_UE"),
        "base_url": BASE_URL,
        "repo_url": REPO_URL,
        "bibtex": html.escape((ROOT / "CITATION.bib").read_text(encoding="utf-8").strip()),
    }
    # Narrative fragments (site/fragments/*.html) may quote the numbers above.
    for frag in sorted((SITE / "fragments").glob("*.html")):
        values[frag.stem + "_html"] = fill(frag.read_text(encoding="utf-8"), values)

    if DOCS.exists():
        shutil.rmtree(DOCS)
    (DOCS / "assets").mkdir(parents=True)
    shutil.copytree(ROOT / "figures", DOCS / "figures")
    shutil.copyfile(ROOT / "CITATION.bib", DOCS / "citation.bib")
    for f in (SITE / "assets").iterdir():
        shutil.copy(f, DOCS / "assets" / f.name)
    (DOCS / "assets" / "model.json").write_text(json.dumps(model_json(), indent=1), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    index = fill((SITE / "index.template.html").read_text(encoding="utf-8"), values)
    (DOCS / "index.html").write_text(index, encoding="utf-8", newline="\n")

    paper_html = render_paper()
    left = re.findall(r"\{\{\w+\}\}", paper_html)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    values_paper = dict(values, paper_body=paper_html, paper_description=html.escape(PAPER_DESCRIPTION, quote=True))
    paper = fill((SITE / "paper.template.html").read_text(encoding="utf-8"), values_paper)
    (DOCS / "paper.html").write_text(paper, encoding="utf-8", newline="\n")
    print("site written to", DOCS)

    if "--no-pdf" not in sys.argv:
        from build_pdf import print_pdf  # same folder; needs Edge or Chrome

        try:
            print("PDF written to", print_pdf(DOCS / "paper.html", DOCS / "paper.pdf"))
        except Exception as err:  # the HTML site is still complete without it
            print(f"warning: PDF not built ({err}); docs/paper.pdf is missing", file=sys.stderr)


if __name__ == "__main__":
    main()
