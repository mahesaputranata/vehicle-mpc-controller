# ci/check_kpis.py
"""
KPI regression gate for CI: fails the build if a closed-loop run got worse.

    python ci/check_kpis.py runs/ci/run_log.json --max-rmse 0.15 --max-peak 0.40
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_log")
    ap.add_argument("--max-rmse", type=float, required=True, help="limit on RMSE distance to path [m]")
    ap.add_argument("--max-peak", type=float, required=True, help="limit on peak distance to path [m]")
    ap.add_argument("--max-qp-fails", type=int, default=0)
    args = ap.parse_args()

    with open(args.run_log, encoding="utf-8") as f:
        analysis = json.load(f)["meta"]["analysis"]

    checks = [
        ("RMSE_path_dist", analysis["RMSE_path_dist"], args.max_rmse),
        ("max_path_dist", analysis["max_path_dist"], args.max_peak),
        ("qp_fail_count", analysis["qp_fail_count"], args.max_qp_fails),
    ]
    failed = False
    for name, value, limit in checks:
        ok = value <= limit
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:16s} {value:10.4f}  (limit {limit})")
    if not analysis.get("path_completed", 0):
        print("FAIL  path not completed")
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
