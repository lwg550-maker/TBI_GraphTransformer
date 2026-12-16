"""Build the 12 h TBI cohort with short and supported perioperative ICU returns."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    shared = Path(__file__).resolve().parents[1] / "all" / "extract.py"
    runpy.run_path(str(shared))["main"](12)
