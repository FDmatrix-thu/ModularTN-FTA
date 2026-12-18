"""Check the analytic three-event example after building the Windows CLI."""
from pathlib import Path
import json
import math
import subprocess

root = Path(__file__).resolve().parent
cli = root / "bin" / "tn_solver.exe"

def solve(*options):
    run = subprocess.run([str(cli), "sample_tree.xml", "--threads", "1", *options],
                         cwd=root, capture_output=True, check=True, timeout=60)
    row = json.loads(run.stdout)["results"][0]
    if row["status"] != "ok":
        raise RuntimeError(row.get("issue"))
    return row

def check(actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0):
        raise ValueError((actual, expected))

if __name__ == "__main__":
    check(solve()["probability"], 0.044)
    result = solve("--importance")
    check(result["probability"], 0.044)
    slopes = {r["event"]: r["MIF"] for r in result["importance"]}
    for event, target in {"X": 0.44, "Y": 0.07, "Z": 0.08}.items():
        check(slopes[event], target)
    print("PASS: probability and all three Birnbaum slopes")
