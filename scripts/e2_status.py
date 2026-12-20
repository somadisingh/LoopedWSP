"""One line per run of a grid: latest step, seconds per step, training size reached, validation and near-OOD accuracy,
and final test accuracy (check range / beyond) once finished.

    python scripts/e2_status.py --grid sweep
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2_grid import grid, run_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="sweep")
    args = ap.parse_args()
    for i, (name, a) in enumerate(grid(args.grid)):
        p = os.path.join(run_dir(a), "log.json")
        try:
            log = json.load(open(p))
        except (OSError, ValueError):
            print(f"{i:2d} {name[:46]:46s} not started")
            continue
        h = log["history"]
        if "lambda_max" in log:  # E4 warm-start log
            r = h[-1]
            line = (f"{i:2d} {name[:40]:40s} step {r['step']:5d} lam0 {log['lambda_max']['start']:.1e} "
                    f"val {r['val']:.2f} ood " + " ".join(f"{v:.2f}" for v in r["ood"].values())
                    + f" maxw {r['probe_max_weight']:.2f}")
            if "test" in log:
                ins = [x["acc"] for x in log["test"] if not x["ood"]]
                ood = [x["acc"] for x in log["test"] if x["ood"]]
                line += f" | TEST {sum(ins) / len(ins):.2f}/{sum(ood) / len(ood):.2f} lam_end {log['lambda_max'].get('end')}"
            print(line)
            continue
        if not h:
            print(f"{i:2d} {name[:46]:46s} started")
            continue
        r = h[-1]
        val = max(v for k, v in r.items() if k.startswith("val_"))
        near = max(v for k, v in r.items() if k.startswith("near_"))
        sps = r["time"] / r["step"]
        line = (f"{i:2d} {name[:46]:46s} step {r['step']:6d} {sps * 1000:5.0f}ms/step size<={r['max_train_size']:3d} "
                f"loss {r['loss']:.3f} val {val:.3f} near {near:.3f}")
        if "test" in log:
            best = log["test"]["best"]
            parts = []
            for mode, rows in best.items():
                ins = [x["acc"] for x in rows if not x["ood"]]
                ood = [x["acc"] for x in rows if x["ood"]]
                parts.append(f"{mode}: {sum(ins) / len(ins):.2f}/{sum(ood) / len(ood):.2f}")
            line += " | TEST " + " ".join(parts)
        print(line)


if __name__ == "__main__":
    main()
