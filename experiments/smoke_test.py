"""Fast end-to-end check: a small population, one replicate per scenario.

Used in CI to make sure the study pipeline runs; the numbers it prints are
not results.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from linkflow.estimators import PARAMS, true_values  # noqa: E402
from linkflow.population import PopulationConfig, build_population  # noqa: E402
from linkflow.simulation import METHODS, StudyDesign, run_replicate  # noqa: E402
from linkflow.survey import SCENARIOS, train_scoring_model  # noqa: E402


def main():
    pop = build_population(PopulationConfig(n_counties=2, eas_urban=30, eas_rural=40, seed=7))
    truth = true_values(pop)
    design = StudyDesign(n_ea=8, take=8, n_draws=4, burn=4, thin=1)
    for i, scen in enumerate(SCENARIOS):
        model = train_scoring_model(pop, scen, seed=100 + i, n_ea=15, take=8)
        rows, diag, calib = run_replicate(pop, scen, model, np.random.SeedSequence([1, i]), design, truth)
        assert {r["method"] for r in rows} == set(METHODS)
        assert len(rows) == len(METHODS) * len(PARAMS)
        assert all(np.isfinite(r["est"]) for r in rows)
        assert calib.shape == (3, 20)
        print(f"{scen.key:15s} ok  ambiguous={diag['share_domain_ambiguous']:.3f}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
