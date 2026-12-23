"""Run the full Monte Carlo study and write results/ and figures/.

    python experiments/run_study.py --reps 250 --workers 6

The run is checkpointed: completed replicates are appended to
``results/_checkpoint.jsonl`` and skipped when the command is repeated, so an
interrupted run resumes where it stopped.  Use ``--fresh`` to start over.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from linkflow.estimators import PARAMS, true_values  # noqa: E402
from linkflow.simulation import StudyDesign, anatomy, get_population, run_replicate  # noqa: E402
from linkflow.survey import SCENARIO_BY_KEY, SCENARIOS, train_scoring_model  # noqa: E402

BASE_SEED = 20261223
POP_PATH = ROOT / "cache" / "population.npz"

_G = {}


def _init(models, truth, design):
    _G["pop"] = get_population(POP_PATH)
    _G["models"] = models
    _G["truth"] = truth
    _G["design"] = design


def _task(args):
    key, rep = args
    scen = SCENARIO_BY_KEY[key]
    s_idx = [s.key for s in SCENARIOS].index(key)
    seed = np.random.SeedSequence([BASE_SEED, s_idx, rep])
    rows, diag, calib = run_replicate(_G["pop"], scen, _G["models"][key], seed, _G["design"], _G["truth"])
    for r in rows:
        r["rep"] = rep
    diag["rep"] = rep
    return dict(key=key, rep=rep, rows=rows, diag=diag, calib=calib.tolist())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=250)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--scenarios", nargs="*", default=[s.key for s in SCENARIOS])
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip-anatomy", action="store_true")
    args = ap.parse_args(argv)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    ckpt = out / "_checkpoint.jsonl"
    if args.fresh and ckpt.exists():
        ckpt.unlink()

    t0 = time.time()
    pop = get_population(POP_PATH)
    truth = true_values(pop)
    print(f"population: {pop.n_households:,} households, {pop.p1_sex.size:,} persons "
          f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame({"param": PARAMS, "truth": truth}).to_csv(out / "truth.csv", index=False)
    _population_profile(pop).to_csv(out / "population_profile.csv", index=False)

    design = StudyDesign()
    models, mrows = {}, []
    for i, scen in enumerate(SCENARIOS):
        m = train_scoring_model(pop, scen, seed=BASE_SEED + 1000 + i)
        models[scen.key] = m
        for r in m.describe():
            mrows.append(dict(scenario=scen.key, **r))
        mrows.append(dict(scenario=scen.key, field="prior", level="pi", m=m.pi, u=np.nan, log_mu_nats=np.nan))
        mrows.append(dict(scenario=scen.key, field="prior", level="lambda", m=m.lam, u=np.nan, log_mu_nats=np.nan))
        mrows.append(dict(scenario=scen.key, field="prior", level="log_rho", m=np.nan, u=np.nan,
                          log_mu_nats=m.log_rho / 1000))
    pd.DataFrame(mrows).to_csv(out / "scoring_models.csv", index=False)

    done = set()
    if ckpt.exists():
        with open(ckpt) as fh:
            for line in fh:
                rec = json.loads(line)
                done.add((rec["key"], rec["rep"]))
    tasks = [(k, r) for k in args.scenarios for r in range(args.reps) if (k, r) not in done]
    print(f"{len(done)} replicates already done, {len(tasks)} to run on {args.workers} workers", flush=True)

    if tasks:
        t1 = time.time()
        with open(ckpt, "a") as fh:
            if args.workers > 1:
                from multiprocessing import get_context

                with get_context("spawn").Pool(args.workers, initializer=_init,
                                               initargs=(models, truth, design)) as pool:
                    for n, rec in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        if n % 25 == 0 or n == len(tasks):
                            el = time.time() - t1
                            print(f"  {n}/{len(tasks)} replicates, {el / 60:.1f} min, "
                                  f"eta {(len(tasks) - n) * el / n / 60:.1f} min", flush=True)
            else:
                _init(models, truth, design)
                for n, t in enumerate(tasks, 1):
                    fh.write(json.dumps(_task(t)) + "\n")
                    fh.flush()
                    if n % 10 == 0:
                        print(f"  {n}/{len(tasks)}", flush=True)

    _collect(ckpt, out)

    if not args.skip_anatomy:
        rows = []
        for i, scen in enumerate(SCENARIOS):
            a = anatomy(pop, scen, models[scen.key], np.random.SeedSequence([BASE_SEED, 99, i]),
                        StudyDesign(n_ea=60, take=12, n_draws=2))
            rows.append(pd.DataFrame({k: v for k, v in a.items() if k != "scenario"}).assign(scenario=scen.key))
        pd.concat(rows).to_csv(out / "anatomy_persons.csv.gz", index=False)

    from linkflow import report

    report.summarise(out)
    report.make_figures(out, ROOT / "figures", models=models)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def _collect(ckpt: Path, out: Path):
    rows, diags, calib = [], [], {}
    with open(ckpt) as fh:
        for line in fh:
            rec = json.loads(line)
            rows += rec["rows"]
            diags.append(rec["diag"])
            c = np.array(rec["calib"])
            calib[rec["key"]] = calib.get(rec["key"], 0) + c
    df = pd.DataFrame(rows).sort_values(["scenario", "method", "param", "rep"])
    df.to_csv(out / "replicates.csv.gz", index=False)
    pd.DataFrame(diags).sort_values(["scenario", "rep"]).to_csv(out / "diagnostics.csv", index=False)
    from linkflow.simulation import CALIB_BINS

    crow = []
    for key, c in calib.items():
        for b in range(CALIB_BINS.size - 1):
            crow.append(dict(scenario=key, lo=CALIB_BINS[b], hi=CALIB_BINS[b + 1], n=c[0, b],
                             sum_prob=c[1, b], sum_true=c[2, b]))
    pd.DataFrame(crow).to_csv(out / "calibration.csv", index=False)


def _population_profile(pop) -> pd.DataFrame:
    f = pop.true_flows()
    dom = pop.domain1()
    rows = [
        ("households", pop.n_households),
        ("enumeration areas", pop.ea_size.size),
        ("strata", len(pop.strata_labels)),
        ("persons at wave 1", pop.p1_sex.size),
        ("persons at wave 2", pop.p2_sex.size),
        ("mean household size", round(float(pop.hh_n1.mean()), 3)),
        ("working-age persons (15-64) at wave 1", int(dom.sum())),
        ("share of wave-1 persons staying", round(float((pop.p1_to2 >= 0).mean()), 4)),
        ("entrants per household", round(float((pop.p2_to1 < 0).sum() / pop.n_households), 4)),
        ("persons who are twins", int((pop.p1_twin >= 0).sum())),
        ("working-age stayers", int(f.sum())),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


if __name__ == "__main__":
    main()
