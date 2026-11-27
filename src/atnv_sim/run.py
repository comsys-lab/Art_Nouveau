"""Art Nouveau simulator pipeline (steps 1-9).

usage:
  cd /home/jy/art_nouveau/src
  python3 -m atnv_sim.run run gpt3_train.yaml [--archs ...] [--tier1 0.125 0.05] [--force]
  python3 -m atnv_sim.run run gpt3_infer.yaml          (inference request: workload YAML with mode: inference)
  python3 -m atnv_sim.run validate-scalesim gpt3_train.yaml
"""
import argparse
import concurrent.futures as cf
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

# architecture -> (migration policy, address translation profile, MQSim mode used for its execution time)
ARCHS = {
    "hbm_only": (None, "iommu", None),
    "dp": ("baseline", "iommu_conventional", "full"),       # data placement only (IOMMU, conventional translation)
    "baseline": ("baseline", "iommu", "full"),              # Section 2 (Table 1 IOMMU + unified translation)
    "dpts": ("baseline", "neummu", "full"),                 # DP + NeuMMU + unified translation
    "art_nouveau": ("art_nouveau", "neummu", "full"),       # Section 3/4
    # ideal: the FTL itself costs nothing (MQSim mode `ideal`) and redundant mapping updates are avoided wherever a
    # reusable mapping can avoid them (the copy / evict decisions of the DTM manager). All data movement that
    # remains (promotion reads, demotion writes of new, modified or non-copyable data, GC) is kept.
    "ideal": ("art_nouveau", "neummu", "ideal"),
}
ALIASES = {"baseline_neummu": "dpts"}
POLICIES = {"baseline": BaselineMigrationPolicy, "art_nouveau": ArtNouveauPolicy}
BREAKDOWN_MODES = ["full", "ideal_tiers", "ideal", "nogc"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tier2_sizing(exp, window, used_bytes_sim):
    """Tier 2 capacity of the real system and of the simulated layers.

    Tier 2 nominally holds (1 - tier1_ratio) x off-chip capacity; it is enlarged if the footprint of the workload
    does not fit (as in the sequence length study of the paper)."""
    cap = exp.memory["offchip_capacity_gb"] * GB
    max_occ = float(exp.exp.get("mqsim", {}).get("max_occupancy", 0.85))
    fp = footprint_bytes(exp, window)
    need = max(fp - exp.tier1_ratio * cap, 0.0)
    t2_real = max((1 - exp.tier1_ratio) * cap, need / max_occ)
    occ = min(max_occ, max(0.05, need / t2_real))
    return {"footprint_gb": fp / GB, "tier2_capacity_gb": t2_real / GB, "occupancy": occ,
            "logical_bytes_sim": used_bytes_sim / occ}


def run_window(exp, archs, ssr, force=False):
    inference = exp.workload.get("mode", "training") == "inference"
    tag = "infer" if inference else "train"
    log(f"== {exp.model.get('name', 'model')} {'inference request' if inference else 'training iteration'} "
        f"(Tier 1 = {exp.tier1_ratio:.3g}) ==")
    # ---------------- steps 1-2: SCALE-Sim ----------------
    w = build_window(exp)
    ssr.annotate_window(w)
    ssr.write_topology(w, tag)
    ssr.write_results(w, tag)
    ssr.save()
    # weight of every op in one iteration: layer extrapolation x windows per iteration (gradient accumulation)
    op_w = [x * w.repeat for x in w.op_weights()]
    comp = sum(wt * c for wt, c in zip(op_w, perf_model.compute_times(exp, w)))
    log(f"{len(w.ops)} ops, {w.seqs_per_chip} sequences per chip and window on {w.cores} cores "
        f"({w.repeat} window(s) per iteration), {w.heads} heads per chip, "
        f"layers simulated {w.layers_simulated}/{w.layers_total}")
    if inference:
        log(f"parallelism DP/TP/PP/EP {w.info['dp']}/{w.info['tp']}/{w.info['pp']}/{w.info['ep']}, steps "
            + " ".join(f"{s['step']}x{s['represents']}" for s in w.info["steps"]))
    # ---------------- step 3: off-chip access trace ----------------
    block_bytes = int(exp.tier2.get("placement_chunk_kb", 2048) * KB)
    unit_bytes = int(exp.tier2.get("ssd_page_kb", 16) * KB)
    aspace = AddressSpace(w.tensors, block_bytes)
    write_offchip_trace(exp, w, perf_model.stall_free_timeline(exp, w), tag)
    accesses = build_block_accesses(w, aspace)
    hidden = perf_model.output_write_hidden(exp)
    result = {"window": tag, "mode": w.mode, "info": w.info, "split": w.split, "layers_simulated": w.layers_simulated, "layers_total": w.layers_total,
              "tier1_ratio": exp.tier1_ratio, "output_write": "hidden" if hidden else "modeled", "archs": {}}
    result["archs"]["hbm_only"] = perf_model.hbm_only_time(exp, w, op_w)
    archs = [ALIASES.get(a, a) for a in archs]
    need = sorted({ARCHS[a][0] for a in archs if ARCHS[a][0]})
    if not need:
        result["footprint_gb_per_chip"] = footprint_bytes(exp, w) / GB
        return result
    # ---------------- steps 4-6 ----------------
    n_ssd = int(exp.tier2["ssd_per_chip"])
    trace_dir = exp.input_dir("mqsim_trace")
    event_dir = exp.input_dir("atnv_trace")
    tiers, traces = {}, {}
    sizing = None
    for pname, unit in sorted({ARCHS[a][:2] for a in archs if ARCHS[a][0]}):
        mig = POLICIES[pname](exp, w, aspace, accesses)
        ts = tier_sim.simulate(exp, w, aspace, accesses, mig, unit)
        tiers[(pname, unit)] = ts
        st = ts["stats"]
        log(f"tier sim [{pname}/{unit}]: migration {st['inter_tier_migration_gb']:.1f} GB/iteration "
            f"(promotion {st['promotion_gb']:.1f}, demotion {st['demotion_gb']:.1f}), direct Tier 2 read "
            f"{st['tier2_direct_read_gb']:.1f} GB, copy/migrate {st['promotions_copy']}/{st['promotions_migrate']}, "
            f"demote/evict {st['demotions']}/{st['evictions_free']}")
        direct = [[0.0, 0.0] for _ in w.ops]
        for e in ts["events"]:
            if e.copy == 1 and e.cause == "direct":
                direct[e.op][0 if e.kind == "read" else 1] += e.nbytes
        if True:
            tb = TraceBuilder(exp, aspace, unit_bytes)
            sizing = sizing or tier2_sizing(exp, w, tb.used_units * unit_bytes)
            cmds = tb.build(ts["events"], unit, hidden)
            op_times = perf_model.tiered_op_times(exp, w, unit, ts["t1_bytes"], direct)
            tpath = os.path.join(trace_dir, f"{tag}.{pname}.{unit}.trace")
            tstat = tb.write_mqsim_trace(cmds, op_times, tpath)
            tb.write_event_csv(cmds, os.path.join(event_dir, f"{tag}.{pname}.tier2_events.csv.gz"))
            # FTL mapping updates caused by inter-tier migration (Fig. 12/15), in SSD pages per iteration
            # and the LPN -> PPN translations of the promotion reads
            ftl = {"migration_mapping_updates": 0.0, "onchip_mapping_updates": 0.0, "migration_translations": 0.0}
            for c in cmds:
                wt = len(c.units) * op_w[min(max(c.access_op, 0), len(op_w) - 1)]
                if c.kind in ("W", "T"):
                    ftl["migration_mapping_updates" if c.flags & 0x4 else "onchip_mapping_updates"] += wt
                elif c.flags & 0x4:
                    ftl["migration_translations"] += wt
            traces[(pname, unit)] = {"path": tpath, "stat": tstat, "ftl_ops": ftl, "op_times": op_times}
            log(f"trace {pname}/{unit}: {tstat['lines']} lines (SSD 0), R {tstat['bytes']['R']/GB:.2f} GB, "
                f"W {tstat['bytes']['W']/GB:.2f} GB")
    result.update({"footprint_gb_per_chip": sizing["footprint_gb"], "tier2_capacity_gb": sizing["tier2_capacity_gb"],
                   "tier2_occupancy": sizing["occupancy"]})
    # ---------------- step 7: MQSim ----------------
    mq = exp.exp.get("mqsim", {})
    bd_archs = [ALIASES.get(a, a) for a in mq.get("breakdown_archs", ["baseline"])]
    bd_modes = [m for m in BREAKDOWN_MODES if m in mq.get("modes", BREAKDOWN_MODES)]
    jobs = {}
    for a in archs:
        pname, unit, mode = ARCHS[a]
        if not pname:
            continue
        for m in ([mode] + (bd_modes if (a in bd_archs and mode == "full") else [])):
            jobs[(pname, unit, m)] = None
    work = os.path.join(exp.output_dir("mqsim_results"), tag)
    logical_per_ssd = sizing["logical_bytes_sim"] / n_ssd
    with cf.ThreadPoolExecutor(max_workers=int(mq.get("parallel", 4))) as ex:
        futs = {}
        for (pname, unit, m) in jobs:
            tr = traces[(pname, unit)]
            if tr["stat"]["requests"]["R"] + tr["stat"]["requests"]["W"] == 0:
                # everything fits in Tier 1: no Tier 2 request, nothing to simulate in MQSim
                jobs[(pname, unit, m)] = {"window_s": sum(f + p for f, p in tr["op_times"]), "mode": m,
                                          "steady_state_reached": True, "ftl": {},
                                          "op_time_s": [f + p for f, p in tr["op_times"]],
                                          "op_stall_s": [0.0] * len(tr["op_times"])}
                continue
            futs[ex.submit(mqsim_runner.run_window, exp, tr["path"], m, logical_per_ssd, sizing["occupancy"],
                           tr["stat"]["bytes"]["W"], work, mq.get("timeout_s"),
                           "" if force else tr["stat"]["sha1"])] = (pname, unit, m)
        for fu in cf.as_completed(futs):
            pname, unit, m = futs[fu]
            s = fu.result()
            jobs[(pname, unit, m)] = s
            log(f"MQSim {pname}/{unit}/{m}: window {s['window_s']:.3f} s, steady={s['steady_state_reached']}"
                f"{' (cached)' if s.get('cached') else ''}")
    # ---------------- steps 8-9 ----------------
    for a in archs:
        pname, unit, mode = ARCHS[a]
        if not pname:
            continue
        ts, tr = tiers[(pname, unit)], traces[(pname, unit)]
        runs = {m: jobs[(pname, unit, m)] for m in BREAKDOWN_MODES if jobs.get((pname, unit, m))}
        times = {m: sum(wt * t for wt, t in zip(op_w, s["op_time_s"])) for m, s in runs.items()}
        if mode == "ideal":
            r = perf_model.breakdown({"full": times["ideal"]}, comp)
        elif a in bd_archs and all(m in times for m in bd_modes):
            r = perf_model.breakdown(times, comp)
        else:   # no breakdown runs: everything but computation is reported as data_mig
            r = perf_model.breakdown({"full": times["full"]}, comp)
            r.update({"gc": None, "ftl_onchip": None, "ftl_tiers": None})
        main = runs[mode]
        r.update({"policy": pname, "translation": unit, "mqsim_mode": mode,
                  "mqsim": {m: {k: v for k, v in s.items() if k not in ("op_time_s", "op_stall_s")}
                            for m, s in runs.items()},
                  "stall_s": sum(wt * t for wt, t in zip(op_w, main["op_stall_s"])),
                  "trace": {"path": tr["path"], **tr["stat"]}, "ftl_ops": tr["ftl_ops"],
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
        for exp, windows in run_experiment(args.experiment, args.archs, args.tier1, args.force):
            report.print_summary(exp, windows[0])
    else:
        exp = load_experiment(args.experiment)
        print("shape(M,K,N) | cycles analytical / scalesim | ifmap bytes a/s | filter bytes a/s")
        for shape, a, s in validate(exp):
            print(shape, "|", a["cycles"], "/", s["cycles"], "|", a["ifmap"], "/", s["ifmap"], "|",
                  a["filter"], "/", s["filter"])


if __name__ == "__main__":
    sys.exit(main())
