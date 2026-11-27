"""Result files (output_files/total_results/<experiment>/): results.json (all details) + summary.csv."""
import csv
import json
import os

FIELDS = ["tier1_ratio", "arch", "iteration_time_s", "normalized_to_hbm_only", "computation_s", "data_mig_s", "gc_s",
          "ftl_onchip_s", "ftl_tiers_s", "memory_cost_per_gb", "footprint_gb_per_chip",
          "inter_tier_migration_gb", "promotion_gb", "demotion_gb", "tier2_direct_read_gb",
          "ftl_ops_migration", "ftl_translations_migration", "ftl_ops_onchip", "migrations_1", "migrations_2", "migrations_3", "migrations_4",
          "migrations_ge5", "promotions_copy", "promotions_migrate", "demotions", "evictions_free",
          "dtm_prediction_accuracy_first_layer", "dtm_prediction_accuracy", "dtm_max_bytes",
          "flash_user_reads", "flash_user_writes", "flash_mapping_writes", "flash_gc_writes",
          "t2_read_bw_accum_gbps", "t2_write_bw_accum_gbps", "steady_state_reached"]


def memory_cost_per_gb(exp, ratio=None):
    c = exp.exp.get("cost", {"hbm_per_gb": 13.4, "ssd_per_gb": 0.1})
    r = exp.tier1_ratio if ratio is None else ratio
    return r * c["hbm_per_gb"] + (1 - r) * c["ssd_per_gb"]


def _row(exp, res, arch, r, hbm_time):
    m = (r.get("mqsim") or {}).get(r.get("mqsim_mode") or "full") or {}
    ftl = m.get("ftl", {})
    ts = r.get("tier_stats", {})
    hist = ts.get("migration_histogram") or {}
    t = r.get("time")
    return {
        "tier1_ratio": res["tier1_ratio"], "arch": arch, "iteration_time_s": t,
        "normalized_to_hbm_only": t / hbm_time if (t and hbm_time) else None,
        "computation_s": r.get("computation"), "data_mig_s": r.get("data_mig"), "gc_s": r.get("gc"),
        "ftl_onchip_s": r.get("ftl_onchip"), "ftl_tiers_s": r.get("ftl_tiers"),
        "memory_cost_per_gb": memory_cost_per_gb(exp, 1.0 if arch == "hbm_only" else None),
        "footprint_gb_per_chip": res.get("footprint_gb_per_chip"),
        "inter_tier_migration_gb": ts.get("inter_tier_migration_gb"), "promotion_gb": ts.get("promotion_gb"),
        "demotion_gb": ts.get("demotion_gb"), "tier2_direct_read_gb": ts.get("tier2_direct_read_gb"),
        "ftl_ops_migration": (r.get("ftl_ops") or {}).get("migration_mapping_updates"),
        "ftl_translations_migration": (r.get("ftl_ops") or {}).get("migration_translations"),
        "ftl_ops_onchip": (r.get("ftl_ops") or {}).get("onchip_mapping_updates"),
        "migrations_1": hist.get("1"), "migrations_2": hist.get("2"), "migrations_3": hist.get("3"),
        "migrations_4": hist.get("4"), "migrations_ge5": hist.get(">=5"),
        "promotions_copy": ts.get("promotions_copy"), "promotions_migrate": ts.get("promotions_migrate"),
        "demotions": ts.get("demotions"), "evictions_free": ts.get("evictions_free"),
        "dtm_prediction_accuracy_first_layer": ts.get("dtm_prediction_accuracy_first_layer"),
        "dtm_prediction_accuracy": ts.get("dtm_prediction_accuracy"), "dtm_max_bytes": ts.get("dtm_max_bytes"),
        "flash_user_reads": ftl.get("flash_user_reads"), "flash_user_writes": ftl.get("flash_user_writes"),
        "flash_mapping_writes": ftl.get("flash_mapping_writes"), "flash_gc_writes": ftl.get("flash_gc_writes"),
        "t2_read_bw_accum_gbps": m.get("read_bw_accum_gbps_chip"),
        "t2_write_bw_accum_gbps": m.get("write_bw_accum_gbps_chip"),
        "steady_state_reached": m.get("steady_state_reached"),
    }


def rows(exp, res):
    hbm = res["archs"].get("hbm_only", {}).get("time")
    return [_row(exp, res, arch, r, hbm) for arch, r in res["archs"].items()]


def write(exp, results):
    out = exp.output_dir("total_results")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"experiment": exp.name, "tier1_ratio": exp.tier1_ratio, "windows": results}, f, indent=1,
                  default=str)
    allrows = [r for res in results for r in rows(exp, res)]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(allrows)
    return [os.path.join(out, "results.json"), os.path.join(out, "summary.csv")]


def print_summary(exp, res):
    def fmt(v, spec=".3f"):
        return "-" if v is None else format(v, spec)
    print(f"\n{exp.name}: Tier 1 = {res['tier1_ratio']:.3g}, footprint {fmt(res.get('footprint_gb_per_chip'), '.1f')} GB/chip")
    print(f"{'arch':12s} {'norm':>6s} {'time s':>8s} {'comp':>7s} {'data_mig':>8s} {'gc':>6s} {'onchip':>6s} "
          f"{'tiers':>6s} {'mig GB':>8s} {'FTL ops':>10s} {'>=5':>5s}")
    for r in rows(exp, res):
        print(f"{r['arch']:12s} {fmt(r['normalized_to_hbm_only']):>6s} {fmt(r['iteration_time_s'], '.2f'):>8s} "
              f"{fmt(r['computation_s'], '.2f'):>7s} {fmt(r['data_mig_s'], '.2f'):>8s} {fmt(r['gc_s'], '.2f'):>6s} "
              f"{fmt(r['ftl_onchip_s'], '.2f'):>6s} {fmt(r['ftl_tiers_s'], '.2f'):>6s} "
              f"{fmt(r['inter_tier_migration_gb'], '.1f'):>8s} {fmt(r['ftl_ops_migration'], '.3g'):>10s} "
              f"{fmt(r['migrations_ge5'], '.2f'):>5s}")
