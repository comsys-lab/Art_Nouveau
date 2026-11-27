"""Section 2 analysis of a training or inference workload (Fig. 4 / Fig. 5 breakdown, Fig. 6 migration count
distribution).

  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.experiments.sec2_motivation [experiment.yaml] [--lru-only | --no-lru]

Fig. 4 (training) / Fig. 5 (inference, e.g. gpt3_infer.yaml): sweeps Tier 1 = 50 / 37.5 / 25 / 12.5 / 5 / 2.5 % with hbm_only and the Section 2 baseline and writes
output_files/total_results/sec2_<experiment>.csv (normalized time and the Computation / Data_mig / GC / FTL_OnChip /
FTL_Tiers breakdown).
Fig. 6: reruns the default Tier 1 ratio with the LRU placement policy and writes the share of the migration volume
by per-address migration count to output_files/total_results/sec2_<experiment>_fig6.csv (placement only, no MQSim).
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..run import run_experiment

RATIOS = [0.5, 0.375, 0.25, 0.125, 0.05, 0.025]


def _write(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(path)


def fig4(exp_path, name):
    rows = []
    for exp, windows in run_experiment(exp_path, archs=["hbm_only", "baseline"], tier1=RATIOS,
                                       overrides={"mqsim": {"breakdown_archs": ["baseline"]}}):
        w = windows[0]
        hbm = w["archs"]["hbm_only"]["time"]
        r = w["archs"]["baseline"]
        rows.append({"tier1_ratio": exp.tier1_ratio, "normalized_time": r["time"] / hbm,
                     **{f"norm_{k}": r[k] / hbm for k in ("computation", "data_mig", "gc", "ftl_onchip", "ftl_tiers")},
                     "ftl_tiers_share": r["ftl_tiers"] / r["time"],
                     "inter_tier_migration_gb": r["tier_stats"]["inter_tier_migration_gb"]})
    _write(os.path.join(OUTPUT_DIR, "total_results", f"sec2_{name}.csv"), rows)
    return rows


def fig6(exp_path, name):
    """Placement-only run (no Tier 2 architecture needs MQSim results for the migration counts)."""
    from ..core import tier_sim
    from ..core.config import KB, load_experiment
    from ..core.model_graph import build_window
    from ..core.offchip_trace import AddressSpace, build_block_accesses
    from ..core.scalesim_runner import ScaleSimRunner
    from ..baseline.migration_policy import BaselineMigrationPolicy
    rows = []
    for policy in ("lru", "belady"):
        exp = load_experiment(exp_path, {"placement": {"policy": policy}})
        w = build_window(exp)
        ScaleSimRunner(exp).annotate_window(w)
        aspace = AddressSpace(w.tensors, int(exp.tier2.get("placement_chunk_kb", 2048) * KB))
        acc = build_block_accesses(w, aspace)
        ts = tier_sim.simulate(exp, w, aspace, acc, BaselineMigrationPolicy(exp, w, aspace, acc))
        hist = ts["stats"]["migration_histogram"]
        rows.append({"placement": policy, "tier1_ratio": exp.tier1_ratio,
                     **{f"migrations_{k}": v for k, v in hist.items()},
                     "inter_tier_migration_gb": ts["stats"]["inter_tier_migration_gb"]})
    _write(os.path.join(OUTPUT_DIR, "total_results", f"sec2_{name}_fig6.csv"), rows)
    return rows


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    exp_path = args[0] if args else "gpt3_train.yaml"
    name = os.path.splitext(os.path.basename(exp_path))[0]
    if "--no-lru" not in flags:
        fig6(exp_path, name)
    if "--lru-only" not in flags:
        fig4(exp_path, name)


if __name__ == "__main__":
    main()
