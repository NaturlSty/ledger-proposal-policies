"""Rebuild the plots and the round schematic from the archived results."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLOTS = ("matched", "sensitivity", "coordination", "runtime")

if __name__ == "__main__":
    for plot in PLOTS:
        subprocess.run([sys.executable, "-m", f"src.experiments.plot_{plot}"],
                       cwd=ROOT, check=True)
    print("Wrote Figures 1 and 3–11 to figures/. Figure 2 is a separate illustration.")
