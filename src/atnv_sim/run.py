"""Art Nouveau simulator pipeline (steps 1-9).

usage:
  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.run run gpt3_train.yaml [--archs ...] [--tier1 0.125 0.05] [--force]
  python3 -m atnv_sim.run validate-scalesim gpt3_train.yaml
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

from .core import mqsim_runner, perf_model, report, tier_sim
from .core.config import GB, KB, load_experiment
from .core.model_graph import build_window, footprint_bytes
from .core.mqsim_trace import TraceBuilder
from .core.offchip_trace import AddressSpace, build_block_accesses, write_offchip_trace
from .core.scalesim_runner import ScaleSimRunner, validate
from .baseline.migration_policy import BaselineMigrationPolicy
from .artnouveau.atnv_policy import ArtNouveauPolicy

# architecture -> (migration policy, address translation unit, MQSim mode used for its execution time)
ARCHS = {
    "hbm_only": (None, "iommu", None),
    "baseline": ("baseline", "iommu", "full"),              # Section 2 (Table 1 IOMMU)
    "baseline_neummu": ("baseline", "neummu", "full"),      # NeuMMU + unified translation, no DTM
    "art_nouveau": ("art_nouveau", "neummu", "full"),       # Section 3/4
    "ideal": ("baseline", "neummu", "ideal"),               # no FTL overhead
}
POLICIES = {"baseline": BaselineMigrationPolicy, "art_nouveau": ArtNouveauPolicy}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_window(exp, archs, ssr, force=False):
    tag = "train"
    log(f"== GPT-3 training micro-batch window (Tier 1 = {exp.tier1_ratio:.3g}) ==")
    # ---------------- steps 1-2: SCALE-Sim ----------------
    w = build_window(exp)
    log(f"GEMM split: {w.split} (heads per chip {w.heads_per_chip}), layers simulated {w.layers_simulated}/{w.layers_total}")
    ssr.annotate_window(w)
    ssr.write_topology(w, tag)
    ssr.write_results(w, tag)
    ssr.save()
    base_iommu = perf_model.op_base_times(exp, w, "iommu")
    timeline = perf_model.stall_free_timeline(base_iommu)
    scale = (w.layers_total / w.layers_simulated) * int(exp.workload.get("grad_accumulation", 1))
    # ---------------- step 3: off-chip access trace ----------------
    block_bytes = int(exp.tier2.get("placement_chunk_kb", 2048) * KB)
    unit_bytes = int(exp.tier2.get("ssd_page_kb", 16) * KB)
    aspace = AddressSpace(w.tensors, block_bytes)
    write_offchip_trace(exp, w, timeline, tag)
    accesses = build_block_accesses(w, aspace)
    result = {"window": tag, "split": w.split, "layers_simulated": w.layers_simulated, "layers_total": w.layers_total,
              "time_scale_to_iteration": scale, "tier1_ratio": exp.tier1_ratio,
              "footprint_gb_per_chip": footprint_bytes(exp, w.split) / GB, "archs": {}}
    hbm = perf_model.hbm_only_time(exp, base_iommu)
    result["archs"]["hbm_only"] = {k: v * scale for k, v in hbm.items()}
    need = sorted({ARCHS[a][0] for a in archs if ARCHS[a][0]})
    if not need:
        return result
    # ---------------- steps 4-6 per migration policy ----------------
    tier2_cap = (1 - exp.tier1_ratio) * exp.memory["offchip_capacity_gb"] * GB
    n_ssd = int(exp.tier2["ssd_per_chip"])
    fp = footprint_bytes(exp, w.split)
    occupancy = min(float(exp.exp.get("mqsim", {}).get("max_occupancy", 0.85)),
                    max(0.05, (fp - exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB) / tier2_cap))
    trace_dir = exp.input_dir("mqsim_trace")
    event_dir = exp.input_dir("atnv_trace")
    tiers, traces = {}, {}
    for pname in need:
        mig = POLICIES[pname](exp, w, aspace)
        ts = tier_sim.simulate(exp, w, aspace, accesses, mig)
        log(f"tier sim [{pname}]: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                              for k, v in ts["stats"].items() if k != "migration_histogram"))
        tb = TraceBuilder(exp, aspace, unit_bytes)
        cmds = tb.build(ts["events"], timeline)
        tpath = os.path.join(trace_dir, f"{tag}.{pname}.trace")
        tstat = tb.write_mqsim_trace(cmds, tpath)
        tb.write_event_csv(cmds, os.path.join(event_dir, f"{tag}.{pname}.tier2_events.csv.gz"))
        t2_rw = [[0.0, 0.0] for _ in w.ops]
        ftl_ops = {"migration_mapping_updates_units": 0, "onchip_mapping_updates_units": 0}
        for c in cmds:
            if c.kind == "R":
                t2_rw[c.op][0] += len(c.units) * unit_bytes
            elif c.kind == "W":
                t2_rw[c.op][1] += len(c.units) * unit_bytes
            if c.kind in ("W", "T"):
                key = "migration_mapping_updates_units" if c.flags & 0x4 else "onchip_mapping_updates_units"
                ftl_ops[key] += len(c.units)
        tiers[pname] = ts
        traces[pname] = {"path": tpath, "stat": tstat, "t2_rw": t2_rw, "ftl_ops": ftl_ops}
        log(f"trace {pname}: {tstat['lines']} lines (SSD0), R {tstat['bytes']['R']/GB:.2f} GB, W {tstat['bytes']['W']/GB:.2f} GB, "
            f"mapping updates (units, all SSDs): {ftl_ops}")
    # ---------------- step 7: MQSim ----------------
    modes = exp.exp.get("mqsim", {}).get("modes", ["full", "ideal_tiers", "ideal", "nogc"])
    jobs = {}
    for a in archs:
        pname, _, mode = ARCHS[a]
        if pname:
            for m in set([mode] + [x for x in modes if x != "full" or mode == "full"]):
                jobs[(pname, m)] = None
    work = exp.output_dir("mqsim_results")
    par = int(exp.exp.get("mqsim", {}).get("parallel", 4))
    timeout = exp.exp.get("mqsim", {}).get("timeout_s")
    logical_per_ssd = tier2_cap / n_ssd
    with cf.ThreadPoolExecutor(max_workers=par) as ex:
        futs = {}
        for (pname, m) in jobs:
            tr = traces[pname]
            cache = os.path.join(work, f"{tag}.{pname}.{m}.summary.json")
            if (not force) and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(tr["path"]):
                with open(cache) as f:
                    jobs[(pname, m)] = json.load(f)
                continue
            futs[ex.submit(mqsim_runner.run_window, exp, tr["path"], m, logical_per_ssd, occupancy,
                           tr["stat"]["bytes"]["W"], os.path.join(work, tag), timeout)] = (pname, m, cache)
            log(f"MQSim {pname}/{m} submitted")
        for fu in cf.as_completed(futs):
            pname, m, cache = futs[fu]
            s = fu.result()
            with open(cache, "w") as f:
                json.dump(s, f, indent=1)
            jobs[(pname, m)] = s
            log(f"MQSim {pname}/{m}: steady={s['steady_state_reached']} R span {s['read_bw_span_gbps_chip']} GB/s, "
                f"W span {s['write_bw_span_gbps_chip']} GB/s")
    # ---------------- steps 8-9 ----------------
    for a in archs:
        pname, unit, mode = ARCHS[a]
        if not pname:
            continue
        ts, tr = tiers[pname], traces[pname]
        bws = {m: (jobs[(pname, m)]["read_bw_span_gbps_chip"], jobs[(pname, m)]["write_bw_span_gbps_chip"])
               for m in ("full", "ideal_tiers", "ideal", "nogc") if jobs.get((pname, m))}
        if mode == "ideal":
            bws["full"] = bws["ideal"]
            bws["ideal_tiers"] = bws["ideal"]
        base = perf_model.op_base_times(exp, w, unit)
        ev = perf_model.evaluate(exp, base, ts["t1_bytes"], tr["t2_rw"], bws, unit)
        r = {k: v * scale for k, v in ev.items()}
        used_modes = ("ideal", "nogc") if mode == "ideal" else ("full", "ideal_tiers", "ideal", "nogc")
        r.update({"policy": pname, "translation": unit,
                  "mqsim": {m: jobs[(pname, m)] for m in used_modes if jobs.get((pname, m))},
                  "trace": {"path": tr["path"], **tr["stat"]}, "ftl_ops_python": tr["ftl_ops"],
                  "tier_stats": ts["stats"]})
        result["archs"][a] = r
    return result


def run_experiment(path, archs=None, tier1=None, force=False, overrides=None):
    exp0 = load_experiment(path, overrides)
    archs = archs or exp0.exp.get("archs", list(ARCHS))
    ratios = tier1 or [exp0.tier1_ratio]
    out = []
    for ratio in ratios:
        exp = exp0 if len(ratios) == 1 and ratio == exp0.tier1_ratio else exp0.with_tier1_ratio(ratio)
        ssr = ScaleSimRunner(exp)
        res = run_window(exp, archs, ssr, force)
        paths = report.write(exp, [res])
        log(f"results: {paths}")
        out.append((exp, [res]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("experiment")
    r.add_argument("--archs", nargs="*")
    r.add_argument("--tier1", nargs="*", type=float)
    r.add_argument("--force", action="store_true")
    v = sub.add_parser("validate-scalesim")
    v.add_argument("experiment")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_experiment(args.experiment, args.archs, args.tier1, args.force)
    else:
        exp = load_experiment(args.experiment)
        print("shape(M,K,N) | cycles analytical / scalesim | ifmap bytes a/s | filter bytes a/s")
        for shape, a, s in validate(exp):
            print(shape, "|", a["cycles"], "/", s["cycles"], "|", a["ifmap"], "/", s["ifmap"], "|",
                  a["filter"], "/", s["filter"])


if __name__ == "__main__":
    sys.exit(main())
