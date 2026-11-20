"""Result files (output_files/total_results/<experiment>/): results.json (all details) + summary.csv."""
import csv
import json
import os

FIELDS = ["tier1_ratio", "arch", "iteration_time_s", "normalized_to_hbm_only", "computation_s", "data_mig_s", "gc_s",
          "ftl_onchip_s", "ftl_tiers_s", "memory_cost_per_gb",
          "t2_read_bw_accum_gbps", "t2_write_bw_accum_gbps", "t2_read_bw_span_gbps", "t2_write_bw_span_gbps",
          "ftl_ops_migration_units", "ftl_ops_onchip_units", "flash_mapping_writes", "flash_user_reads",
          "flash_user_writes", "flash_gc_writes", "inter_tier_migration_gb", "migrations_ge5_share",
          "promotions_copy", "promotions_migrate", "demotions", "evictions_free", "dtm_prediction_accuracy",
          "dtm_max_bytes", "steady_state_reached"]


def memory_cost_per_gb(exp, ratio=None):
    c = exp.exp.get("cost", {"hbm_per_gb": 13.4, "ssd_per_gb": 0.1})
    r = exp.tier1_ratio if ratio is None else ratio
    return r * c["hbm_per_gb"] + (1 - r) * c["ssd_per_gb"]


def _row(exp, res, arch, r, hbm_time):
    m = (r.get("mqsim") or {}).get("full") or (r.get("mqsim") or {}).get("ideal") or {}
    ftl = m.get("ftl", {})
    ts = r.get("tier_stats", {})
    t = r.get("time")
    return {
        "tier1_ratio": res["tier1_ratio"], "arch": arch, "iteration_time_s": t,
        "normalized_to_hbm_only": t / hbm_time if (t and hbm_time) else None,
        "computation_s": r.get("computation"), "data_mig_s": r.get("data_mig"), "gc_s": r.get("gc"),
        "ftl_onchip_s": r.get("ftl_onchip"), "ftl_tiers_s": r.get("ftl_tiers"),
        "memory_cost_per_gb": memory_cost_per_gb(exp, 1.0 if arch == "hbm_only" else None),
        "t2_read_bw_accum_gbps": m.get("read_bw_accum_gbps_chip"),
        "t2_write_bw_accum_gbps": m.get("write_bw_accum_gbps_chip"),
        "t2_read_bw_span_gbps": m.get("read_bw_span_gbps_chip"),
        "t2_write_bw_span_gbps": m.get("write_bw_span_gbps_chip"),
        "ftl_ops_migration_units": (r.get("ftl_ops_python") or {}).get("migration_mapping_updates_units"),
        "ftl_ops_onchip_units": (r.get("ftl_ops_python") or {}).get("onchip_mapping_updates_units"),
        "flash_mapping_writes": ftl.get("flash_mapping_writes"), "flash_user_reads": ftl.get("flash_user_reads"),
        "flash_user_writes": ftl.get("flash_user_writes"), "flash_gc_writes": ftl.get("flash_gc_writes"),
        "inter_tier_migration_gb": ts.get("inter_tier_migration_gb"),
        "migrations_ge5_share": (ts.get("migration_histogram") or {}).get(">=5"),
        "promotions_copy": ts.get("promotions_copy"), "promotions_migrate": ts.get("promotions_migrate"),
        "demotions": ts.get("demotions"), "evictions_free": ts.get("evictions_free"),
        "dtm_prediction_accuracy": ts.get("dtm_prediction_accuracy"), "dtm_max_bytes": ts.get("dtm_max_bytes"),
        "steady_state_reached": m.get("steady_state_reached"),
    }


def write(exp, results):
    out = exp.output_dir("total_results")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"experiment": exp.name, "tier1_ratio": exp.tier1_ratio, "windows": results}, f, indent=1,
                  default=str)
    rows = []
    for res in results:
        hbm = res["archs"].get("hbm_only", {}).get("time")
        for arch, r in res["archs"].items():
            rows.append(_row(exp, res, arch, r, hbm))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return [os.path.join(out, "results.json"), os.path.join(out, "summary.csv")]
