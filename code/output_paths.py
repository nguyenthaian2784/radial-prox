"""Where experiment scripts place their generated files."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get("RADIAL_PROX_OUTPUT", PROJECT / "reproduced")).resolve()
