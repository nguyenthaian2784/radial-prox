"""Generate all manuscript figures, machine-readable results and validation checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from output_paths import PROJECT

STAGES = (
    "plot_contacts", "verify_diagonal", "run_validation", "verify_structured_sets",
    "verify_pair_bounds", "independent_fixtures", "signed_sensors", "experiments",
    "check_gram", "verify_examples",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "reproduced",
                        help="a new directory, or an existing empty directory")
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        parser.error(f"Output must be an empty directory: {target}")
    for name in ("instances", "figures", "results"):
        (target / name).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RADIAL_PROX_OUTPUT=str(target), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg")
    # The validation scripts use assertions for mathematical checks.
    env.pop("PYTHONOPTIMIZE", None)
    for index, name in enumerate(STAGES, 1):
        print(f"[{index}/{len(STAGES)}] {name}", flush=True)
        command = [sys.executable, str(PROJECT / "code" / f"{name}.py")]
        if name == "check_gram":
            completed = subprocess.run(command, env=env, check=True, text=True,
                                       stdout=subprocess.PIPE)
            report = json.loads(completed.stdout)
            (target / "results" / "gram_check.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8")
        else:
            subprocess.run(command, env=env, check=True)
    print(f"All stages passed. Results are in {target}")


if __name__ == "__main__":
    main()
