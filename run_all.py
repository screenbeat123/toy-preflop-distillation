"""Reproduce everything from scratch (about 20 minutes on 2 CPU cores).

    pip install -r requirements.txt
    python run_all.py

Steps: equity table -> solver checks -> GTO + locked solves -> base model -> 9 bb repair -> viewer.html
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["build_equity.py", "check_solver.py", "generate_data.py", "train.py", "repair.py", "export_viewer.py"]

for step in STEPS:
    t = time.time()
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, step], cwd=SRC, check=True)
    print(f"=== {step} done in {time.time() - t:.0f}s", flush=True)
