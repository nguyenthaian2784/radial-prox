# A pairwise test for proximal-gradient convergence to global minimizers

Numerical experiments and verification code for the manuscript by Nguyen Thai An and Pham Dinh Dong. Release R5.3, 1 December 2026.

## Reproduce the numerical results

Use Python 3.12 (the reported runs used 3.12.14). From the extracted directory or repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/reproduce.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. The driver takes ten stages from fixed seeds, uses one BLAS thread and writes the generated files to `reproduced/`. It prints the stage name and exits with a nonzero status if a check fails. A second run can use a different empty destination, for example `python code/reproduce.py --output second-run`. Each script is under `code/`. All experiments run locally after dependencies are installed.

The archived `instances/`, `results/` and `figures/` contain the reference inputs, machine-readable outputs and six manuscript figures. Wall times, traced allocations and some floating-point details can vary across systems. Table 2 uses the archived timing snapshot. Its rows are in `results/benchmark_table.tex`. To check the downloaded files against the release on a system with GNU coreutils, run `sha256sum -c SHA256SUMS.txt`.

## Try the three-source example

Copy the following input to a file named `three-sources.json`.

```json
{
  "H": [[1, "-1/10", "1/10"], ["-1/10", 1, "1/10"], ["1/10", "1/10", 1]],
  "c": ["4/5", "4/5", "4/5"], "tau": 1, "alpha": "3/5",
  "lower": "11/20", "upper": "11/20"
}
```

Run `python code/correlated_certificate.py three-sources.json`. At step 11/20 the status is `stationary_witness` on zero-based indices `[0, 1]`. Set both steps to `"3/5"` and the status becomes `global`. At either step all three single-source points are global minimizers. Use integers or quoted rational strings for exact input. The optional `--window` switch also decides whether any admissible lower step can certify all starts. The status `outside_hypotheses` indicates that the sufficient model or step assumptions failed.

## Find an experiment

| Manuscript result | Code under `code/` | Archived evidence |
| --- | --- | --- |
| Dual contacts and endpoint examples, Fig. 1 | `plot_contacts.py`, `verify_examples.py` | `figures/contacts.pdf` |
| Diagonal scan and tied-axis threshold, Fig. 2 | `diagonal_certificate.py`, `verify_diagonal.py` | `results/diagonal.json`, `figures/diagonal.pdf` |
| Exact dense criterion and stationary witnesses | `correlated_certificate.py`, `root_sign.py` | `results/signed_sensors.json`, `results/experiments.json` |
| Enumeration on 192 support instances and 19 signed instances | `run_validation.py`, `check_gram.py` | `instances/`, `results/random_certificates.csv`, `results/gram_check.json` |
| Planted roots, near-margin supports and hardness fixtures | `independent_fixtures.py`, `verify_pair_bounds.py` | `results/independent_fixtures.json`, `results/pair_proof_checks.json` |
| Structured proximal sets and boundary rounding | `proximal_sets.py`, `verify_structured_sets.py`, `experiments.py` | `results/structured_sets.json`, `results/experiments.json` |
| Dense timings, Gaussian eligibility and the shared-sensor draws, Tables 2 and 3 | `experiments.py` | `results/experiments.json`, `results/benchmark_table.tex`, `results/sensor_draws.json` |
| Signed three-source example, Fig. 3 | `signed_sensors.py` | `results/signed_sensors.json`, `figures/signed_sensor.pdf` |
| Strict local minimum and escape budget, Figs. 4 and 5 | `run_validation.py`, `experiments.py` | `results/local_threshold.csv`, `figures/threshold.pdf`, `figures/escape_budget.pdf` |
| Four-cycle trajectories, Fig. 6, forward-center test, inexact steps and Lou–Yan comparison | `run_validation.py` | `results/cycle_paths.csv`, `results/center_test.csv`, `results/value_error.csv`, `results/published_threshold.csv`, `figures/cycle.pdf` |

The final stage, `verify_examples.py`, checks the printed counts and trajectory summaries from the newly generated files. It also checks the scalar expansion for singleton contact, the inactive-group example, the singular bipartite example, the flat ray, the dimension cutoff for the shared-sensor problem and the escape-budget ratio. Table 1 summarizes mathematical complexity results by input representation. The accompanying finite fixtures illustrate those results. Indexing in the solver is zero-based. The explicit signed-sensor report uses the manuscript's one-based support labels.
