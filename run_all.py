"""Recompute everything in results/ from data/raw.

venv\\Scripts\\python run_all.py          evaluation with the saved parameters (a few minutes)
venv\\Scripts\\python run_all.py --full   parameter selection first (five variants in parallel)
"""
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent; LOG = ROOT / "results/logs"
ENV = {**os.environ, "PYTHONUTF8": "1"}
os.chdir(ROOT)
for d in ("results/logs", "results/tables", "results/figures", "data/processed"): Path(d).mkdir(parents=True, exist_ok=True)
if not Path("data/raw/dem.npz").exists(): sys.exit("data/raw is missing: run scripts/01_fetch_modis.py 2010 2026 and scripts/02_fetch_dem.py first")

def group(title, jobs):
    """Run jobs [(name, arguments)] at the same time; output goes to results/logs/<name>.log. Stop at an error."""
    print(title, "...", flush=True); t = time.time(); ps = []
    for name, args in jobs:
        f = open(LOG / f"{name}.log", "w", encoding="utf8"); ps.append((name, subprocess.Popen([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT, env=ENV)))
    bad = [name for name, p in ps if p.wait()]
    if bad: sys.exit(f"ERROR in {', '.join(bad)}: see results/logs/{bad[0]}.log")
    print(f"   done in {time.time() - t:.0f} s", flush=True)

group("1. Tests", [("tests", ["-m", "pytest", "-q", "tests"])])
if "--full" in sys.argv: group("2. Parameter selection, 2019-2021", [(f"calibrate_{v}", ["scripts/04_calibrate.py", v]) for v in ("main", "noq", "middle", "delay0", "constant")])
else: print("2. Parameter selection skipped (saved results/tables/theta_*.json; use --full to repeat it)")
group("3. Evaluation, 2022-2026", [("evaluate", ["scripts/05_evaluate.py"])])
group("4. Box check and figures", [("box", ["scripts/07_box.py"]), ("figures", ["scripts/06_figures.py"])])
group("5. Equations of the paper", [("model_check", ["scripts/08_model_check.py"])])
print((LOG / "model_check.log").read_text(encoding="utf8").strip())
print("Finished: results/tables, results/figures, results/logs")
