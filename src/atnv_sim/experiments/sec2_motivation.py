"""Section 2 analysis for GPT-3 training (Fig. 4 breakdown, Fig. 6 migration count distribution).

  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.experiments.sec2_motivation [experiment.yaml]

Sweeps Tier 1 = 50 / 37.5 / 25 / 12.5 / 5 / 2.5 % with hbm_only and baseline; writes
output_files/total_results/sec2_<experiment>.csv (normalized time and Computation / Data_mig / GC / FTL_OnChip /
FTL_Tiers breakdown, migration count shares).
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..run import run_experiment

RATIOS = [0.5, 0.375, 0.25, 0.125, 0.05, 0.025]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    exp_path = argv[0] if argv else "gpt3_train.yaml"
    rows = []
    for exp, windows in run_experiment(exp_path, archs=["hbm_only", "baseline"], tier1=RATIOS):
        w = windows[0]
        hbm = w["archs"]["hbm_only"]["time"]
        r = w["archs"]["baseline"]
        hist = r["tier_stats"]["migration_histogram"]
        rows.append({"tier1_ratio": exp.tier1_ratio, "normalized_time": r["time"] / hbm,
                     **{f"norm_{k}": r[k] / hbm for k in ("computation", "data_mig", "gc", "ftl_onchip", "ftl_tiers")},
                     **{f"migrations_{k}": v for k, v in hist.items()}})
    name = os.path.splitext(os.path.basename(exp_path))[0]
    out = os.path.join(OUTPUT_DIR, "total_results", f"sec2_{name}.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
