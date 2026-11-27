"""Section 4 evaluation of a training or inference workload (Fig. 10/11/12/13 at the default Tier 1 ratio, Fig. 14/15
Tier 1 sweep, Fig. 16 input sequence length (inference), Fig. 17 SSD page size, Fig. 18 OS page size, Table 5 memory
system cost).

  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.experiments.sec4_evaluation [experiment.yaml ...] [--sweep] [--cost] [--ssd-page] [--os-page]
                                                  [--seq-len]

Architectures: hbm_only, dp, dpts, art_nouveau, ideal. Writes output_files/total_results/sec4_<experiment>[_sweep | _seqlen].csv.
FTL operations and migration traffic are also given normalized to DP. The cost column follows Table 5 ($13.4/GB
HBM, $0.1/GB SSD); with --sweep the smallest simulated Tier 1 ratio whose time is within 3% of the HBM-only time
is reported per architecture (rows with variant = table5; an architecture without such a ratio has no row).
--cost extends the sweep with Tier 1 = 87.5 / 75 / 62.5 %.
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..core.report import memory_cost_per_gb
from ..run import run_experiment

ARCHS = ["hbm_only", "dp", "dpts", "art_nouveau", "ideal"]
RATIOS = [0.5, 0.375, 0.25, 0.125, 0.05, 0.025]
COST_RATIOS = [0.875, 0.75, 0.625]   # additional Tier 1 ratios for Table 5 (--cost)
SEQ_LENS = [1024, 4096, 16384, 65536, 262144, 1048576]   # Fig. 16 (--seq-len)
SEQ_CHUNK = 4096                     # prefill chunk (tokens) of the sequence length study


def evaluate(exp_path, flags):
    name = os.path.splitext(os.path.basename(exp_path))[0]
    variants = [("default", None)]
    if "--ssd-page" in flags:
        variants += [(f"ssd_page_{k}KB", {"system_overrides": {"memory": {"tier2": {"ssd_page_kb": k}}}}) for k in (2, 4, 8)]
    if "--os-page" in flags:
        variants += [(f"os_page_{k}KB", {"system_overrides": {"memory": {"os_page_kb": k}}}) for k in (64, 2048)]
    if "--seq-len" in flags:   # Fig. 16: input sequence length of an inference workload (chunked prefill)
        variants = [(f"input_{n // 1024}K", {"workload_overrides": {"input_len": n, "prefill_chunk_tokens": SEQ_CHUNK}})
                    for n in SEQ_LENS]
    ratios = RATIOS if "--sweep" in flags else None
    if "--cost" in flags:
        ratios = COST_RATIOS + RATIOS
    rows = []
    for vname, ov in variants:
        ov = dict(ov or {}, mqsim={"breakdown_archs": []})
        if vname != "default":
            ov["name"] = f"{name}_{vname}"
        for exp, windows in run_experiment(exp_path, archs=ARCHS, tier1=(ratios if vname == "default" else None),
                                           overrides=ov):
            w = windows[0]
            hbm = w["archs"]["hbm_only"]["time"]
            dp = w["archs"].get("dp", {})
            for arch, r in w["archs"].items():
                ts = r.get("tier_stats", {})
                ftl = (r.get("ftl_ops") or {}).get("migration_mapping_updates")
                dp_ftl = (dp.get("ftl_ops") or {}).get("migration_mapping_updates")
                tr = (r.get("ftl_ops") or {}).get("migration_translations")
                dp_tr = (dp.get("ftl_ops") or {}).get("migration_translations")
                mig = ts.get("inter_tier_migration_gb")
                dp_mig = (dp.get("tier_stats") or {}).get("inter_tier_migration_gb")
                rows.append({"variant": vname, "tier1_ratio": exp.tier1_ratio, "arch": arch,
                             "normalized_time": r["time"] / hbm,
                             "ftl_ops_migration": ftl,
                             "ftl_ops_norm_dp": (ftl / dp_ftl) if (ftl is not None and dp_ftl) else None,
                             "ftl_ops_with_translation_norm_dp": ((ftl + tr) / (dp_ftl + dp_tr))
                             if (ftl is not None and tr is not None and dp_ftl) else None,
                             "inter_tier_migration_gb": mig,
                             "migration_norm_dp": (mig / dp_mig) if (mig is not None and dp_mig) else None,
                             "dtm_accuracy_first_layer": ts.get("dtm_prediction_accuracy_first_layer"),
                             "cost_per_gb": memory_cost_per_gb(exp, 1.0 if arch == "hbm_only" else None)})
    # Table 5: minimum Tier 1 ratio within 3% of HBM-only
    if ratios:
        for arch in ARCHS[1:]:
            ok = [r for r in rows if r["arch"] == arch and r["variant"] == "default" and r["normalized_time"] <= 1.03]
            if ok:
                best = min(ok, key=lambda r: r["tier1_ratio"])
                rows.append({"variant": "table5", "tier1_ratio": best["tier1_ratio"], "arch": arch,
                             "normalized_time": best["normalized_time"], "cost_per_gb": best["cost_per_gb"]})
    suffix = "_seqlen" if "--seq-len" in flags else ("_sweep" if ratios else "")
    out = os.path.join(OUTPUT_DIR, "total_results", f"sec4_{name}{suffix}.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(out)
    return rows


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")] or ["gpt3_train.yaml"]
    for exp_path in args:
        evaluate(exp_path, flags)


if __name__ == "__main__":
    main()
