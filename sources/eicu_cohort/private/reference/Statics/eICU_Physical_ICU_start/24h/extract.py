"""Export the 24 h subset of the verified eICU TBI cohort."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    shared = Path(__file__).resolve().parents[1] / "all" / "extract.py"
    runpy.run_path(str(shared))["main"](24)
