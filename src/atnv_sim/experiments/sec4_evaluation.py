"""Section 4 evaluation for GPT-3 training (Fig. 14/15 Tier 1 sweep, Fig. 17 SSD page size, Fig. 18 OS page size,
Table 5 memory system cost).

  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.experiments.sec4_evaluation [experiment.yaml] [--sweep] [--ssd-page] [--os-page]

Default: Tier 1 = 12.5 % with hbm_only / baseline_neummu / art_nouveau / ideal (prior work DP/DPTS not modeled).
Writes output_files/total_results/sec4_<experiment>.csv. The cost column follows Table 5 ($13.4/GB HBM,
$0.1/GB SSD); with --sweep the smallest Tier 1 ratio within 3% of the HBM-only time is reported per architecture.
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..core.report import memory_cost_per_gb
from ..run import run_experiment

ARCHS = ["hbm_only", "baseline_neummu", "art_nouveau", "ideal"]
RATIOS = [0.5, 0.375, 0.25, 0.125, 0.05, 0.025]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    exp_path = args[0] if args else "gpt3_train.yaml"
    variants = [("default", None)]
    if "--ssd-page" in flags:
        variants += [(f"ssd_page_{k}KB", {"system_overrides": {"memory": {"tier2": {"ssd_page_kb": k}}}}) for k in (2, 4, 8)]
    if "--os-page" in flags:
        variants += [(f"os_page_{k}KB", {"system_overrides": {"memory": {"os_page_kb": k}}}) for k in (64, 2048)]
    ratios = RATIOS if "--sweep" in flags else None
    rows = []
    for vname, ov in variants:
        if ov:
            ov = dict(ov, name=f"{os.path.splitext(os.path.basename(exp_path))[0]}_{vname}")
        for exp, windows in run_experiment(exp_path, archs=ARCHS, tier1=ratios, overrides=ov):
            w = windows[0]
            hbm = w["archs"]["hbm_only"]["time"]
            for arch, r in w["archs"].items():
                ts = r.get("tier_stats", {})
                rows.append({"variant": vname, "tier1_ratio": exp.tier1_ratio, "arch": arch,
                             "normalized_time": r["time"] / hbm,
                             "ftl_ops_migration_units": (r.get("ftl_ops_python") or {}).get("migration_mapping_updates_units"),
                             "inter_tier_migration_gb": ts.get("inter_tier_migration_gb"),
                             "cost_per_gb": memory_cost_per_gb(exp, 1.0 if arch == "hbm_only" else None)})
    # Table 5: minimum Tier 1 ratio within 3% of HBM-only
    if ratios:
        for arch in ARCHS[1:]:
            ok = [r for r in rows if r["arch"] == arch and r["variant"] == "default" and r["normalized_time"] <= 1.03]
            if ok:
                best = min(ok, key=lambda r: r["tier1_ratio"])
                rows.append({"variant": "table5", "tier1_ratio": best["tier1_ratio"], "arch": arch,
                             "normalized_time": best["normalized_time"], "cost_per_gb": best["cost_per_gb"]})
    name = os.path.splitext(os.path.basename(exp_path))[0]
    out = os.path.join(OUTPUT_DIR, "total_results", f"sec4_{name}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 99)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
