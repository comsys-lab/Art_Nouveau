"""Step 7: MQSim execution (operator-synchronized closed-loop replay of the Tier 2 trace).

* The SSD configuration is generated from input_files/mqsim_config/<template> so that the logical capacity of
  one SSD matches the Tier 2 data of the simulated layers at the occupancy of the real system.
* MQSim modes: full (FTL_Mode=CONVENTIONAL), ideal_tiers (CONVENTIONAL, but requests caused by inter-tier
  migration have no FTL cost), ideal (FTL_Mode=IDEAL: no FTL cost at all), nogc (IDEAL + GC disabled, fresh SSD
  that is large enough to never need GC) -> used for the time breakdown (FTL_Tiers, FTL_OnChip, GC).
* The window trace is replayed (a replay starts after the previous one completes) until the execution times of
  the last `window` replays satisfy (max - min) <= tolerance x mean (Section 2.2); the following `report_runs`
  replays are averaged.
* The execution time of a replay is measured by MQSim: every operator waits for the Tier 2 requests it needs
  (<trace>.window.csv, per-operator times in <trace>.optime.csv).

Effective Tier 2 bandwidth (reported for reference only):
  accumulated : transferred bytes / sum of request latencies
"""
import csv
import hashlib
import json
import math
import os
import re
import subprocess

from .config import INPUT_DIR, MQSIM_DIR, KB

MIN_BLOCKS_PER_PLANE = 64
REAL_PAGE_BYTES = 16384   # flash page of the modeled SSD (block size reference for the erase latency)

MODES = {
    "full": {"FTL_Mode": "CONVENTIONAL", "Ideal_FTL_For_Migration": "false", "GC_Disabled": "false",
             "Enabled_Preconditioning": "true"},
    "ideal_tiers": {"FTL_Mode": "CONVENTIONAL", "Ideal_FTL_For_Migration": "true", "GC_Disabled": "false",
                    "Enabled_Preconditioning": "true"},
    "ideal": {"FTL_Mode": "IDEAL", "Ideal_FTL_For_Migration": "false", "GC_Disabled": "false",
              "Enabled_Preconditioning": "true"},
    "nogc": {"FTL_Mode": "IDEAL", "Ideal_FTL_For_Migration": "false", "GC_Disabled": "true",
             "Enabled_Preconditioning": "false"},
}


def _xml_get(xml, tag):
    m = re.search(rf"<{tag}>([^<]*)</{tag}>", xml)
    return m.group(1) if m else None


def _xml_set(xml, tag, value):
    new, n = re.subn(rf"<{tag}>[^<]*</{tag}>", f"<{tag}>{value}</{tag}>", xml)
    if n == 0:
        raise KeyError(tag)
    return new


def ssd_geometry(template_xml):
    g = {k: int(_xml_get(template_xml, k)) for k in
         ["Flash_Channel_Count", "Chip_No_Per_Channel", "Die_No_Per_Chip", "Plane_No_Per_Die",
          "Page_No_Per_Block", "Page_Capacity", "Block_No_Per_Plane"]}
    g["Overprovisioning_Ratio"] = float(_xml_get(template_xml, "Overprovisioning_Ratio"))
    g["planes"] = g["Flash_Channel_Count"] * g["Chip_No_Per_Channel"] * g["Die_No_Per_Chip"] * g["Plane_No_Per_Die"]
    return g


def make_ssd_config(exp, mode, logical_bytes_per_ssd, out_path, cache_scale=1.0):
    """Write the SSD configuration of one MQSim run; returns the geometry."""
    tmpl_path = os.path.join(INPUT_DIR, "mqsim_config", exp.tier2["mqsim_config"])
    with open(tmpl_path) as f:
        xml = f.read()
    g = ssd_geometry(xml)
    page = int(exp.tier2.get("ssd_page_kb", 16) * 1024)
    if page != g["Page_Capacity"]:
        block_bytes0 = g["Page_No_Per_Block"] * g["Page_Capacity"]
        g["Page_Capacity"] = page
        g["Page_No_Per_Block"] = max(1, block_bytes0 // page)
        xml = _xml_set(xml, "Page_Capacity", page)
        xml = _xml_set(xml, "Page_No_Per_Block", g["Page_No_Per_Block"])
    phys = logical_bytes_per_ssd / (1.0 - g["Overprovisioning_Ratio"])
    block_bytes = g["Page_No_Per_Block"] * g["Page_Capacity"]
    # every plane keeps enough blocks for GC: a small simulated slice therefore runs at a lower occupancy than the
    # real system (the precondition occupancy is lowered accordingly by the caller, see sim_occupancy)
    blocks = max(MIN_BLOCKS_PER_PLANE, math.ceil(phys / (g["planes"] * block_bytes)))
    # The simulated SSD is a capacity-scaled slice of the real one with far fewer pages per block. The erase latency
    # is scaled with the block size so that the erase time per written page stays that of the real device.
    real_ppb = exp.tier2.get("real_pages_per_block")
    if real_ppb:
        erase = int(_xml_get(xml, "Block_Erase_Latency"))
        ppb_bytes_ratio = (g["Page_No_Per_Block"] * g["Page_Capacity"]) / (float(real_ppb) * REAL_PAGE_BYTES)
        xml = _xml_set(xml, "Block_Erase_Latency", max(1, int(erase * min(1.0, ppb_bytes_ratio))))
    xml = _xml_set(xml, "Block_No_Per_Plane", blocks)
    if cache_scale != 1.0:
        cache = int(_xml_get(xml, "Data_Cache_Capacity"))
        xml = _xml_set(xml, "Data_Cache_Capacity", max(4 * 1024 * 1024, int(cache * cache_scale)))
    for k, v in MODES[mode].items():
        xml = _xml_set(xml, k, v)
    g["logical_bytes"] = blocks * g["planes"] * block_bytes * (1.0 - g["Overprovisioning_Ratio"])
    for k, v in (exp.exp.get("mqsim", {}).get("device_overrides") or {}).items():
        xml = _xml_set(xml, k, v)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(xml)
    return {"blocks_per_plane": blocks, "physical_bytes": blocks * g["planes"] * block_bytes, **g}


def make_workload(trace_path, occupancy_pct, replays, out_path, geometry):
    g = geometry
    chans = ",".join(str(i) for i in range(g["Flash_Channel_Count"]))
    chips = ",".join(str(i) for i in range(g["Chip_No_Per_Channel"]))
    dies = ",".join(str(i) for i in range(g["Die_No_Per_Chip"]))
    planes = ",".join(str(i) for i in range(g["Plane_No_Per_Die"]))
    with open(out_path, "w") as f:
        f.write(f"""<?xml version="1.0" encoding="us-ascii"?>
<MQSim_IO_Scenarios>
	<IO_Scenario>
		<IO_Flow_Parameter_Set_Trace_Based>
			<Priority_Class>HIGH</Priority_Class>
			<Device_Level_Data_Caching_Mode>WRITE_CACHE</Device_Level_Data_Caching_Mode>
			<Channel_IDs>{chans}</Channel_IDs>
			<Chip_IDs>{chips}</Chip_IDs>
			<Die_IDs>{dies}</Die_IDs>
			<Plane_IDs>{planes}</Plane_IDs>
			<Initial_Occupancy_Percentage>{int(round(occupancy_pct))}</Initial_Occupancy_Percentage>
			<File_Path>{trace_path}</File_Path>
			<Percentage_To_Be_Executed>100</Percentage_To_Be_Executed>
			<Relay_Count>{replays}</Relay_Count>
			<Time_Unit>NANOSECOND</Time_Unit>
		</IO_Flow_Parameter_Set_Trace_Based>
	</IO_Scenario>
</MQSim_IO_Scenarios>
""")


def mqsim_binary():
    b = os.path.join(MQSIM_DIR, "MQSim")
    if not os.path.exists(b):
        subprocess.run(["make", "-j8"], cwd=MQSIM_DIR, check=True, stdout=subprocess.DEVNULL)
    return b


def run_mqsim(ssd_xml, wl_xml, trace_path, log_path, timeout=None, expected_replays=1):
    with open(log_path, "w") as log:
        p = subprocess.run([mqsim_binary(), "-i", ssd_xml, "-w", wl_xml], stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=os.path.dirname(ssd_xml))
    if p.returncode != 0:
        raise RuntimeError(f"MQSim failed ({p.returncode}); see {log_path}")
    with open(log_path) as f:
        txt = f.read()
    if "ERROR" in txt:
        raise RuntimeError(f"MQSim reported an error; see {log_path}")
    replays = []
    with open(trace_path + ".replay.csv") as f:
        for r in csv.DictReader(f):
            replays.append({k: float(v) for k, v in r.items()})
    windows = {}
    with open(trace_path + ".window.csv") as f:
        for r in csv.DictReader(f):
            windows[int(r["replay"])] = float(r["window_end_ns"]) - float(r["window_start_ns"])
    optime = {}
    with open(trace_path + ".optime.csv") as f:
        next(f)
        for line in f:
            rep, op, start, stall, end = line.split(",")
            optime.setdefault(int(rep), []).append((float(end) - float(start), float(stall)))
    for i, r in enumerate(replays):
        r["window_ns"] = windows.get(i, 0.0)
    with open(trace_path + ".ftl.json") as f:
        ftl = json.load(f)
    if len(windows) < expected_replays:
        raise RuntimeError(f"MQSim stopped after {len(windows)} of {expected_replays} replays (stalled requests): "
                           f"host state {ftl.get('host_final_state')}; see {log_path}")
    return replays, optime, ftl


def replay_metrics(r):
    return {
        "exec_ns": r["window_ns"],
        "read_bytes": r["read_bytes"], "write_bytes": r["write_bytes"],
        # bytes per ns == GB/s
        "read_bw_accum": r["read_bytes"] / r["sum_read_device_ns"] if r["sum_read_device_ns"] > 0 else None,
        "write_bw_accum": r["write_bytes"] / r["sum_write_device_ns"] if r["sum_write_device_ns"] > 0 else None,
        "avg_read_latency_us": r["sum_read_device_ns"] / r["read_requests"] / 1e3 if r["read_requests"] else None,
        "avg_write_latency_us": r["sum_write_device_ns"] / r["write_requests"] / 1e3 if r["write_requests"] else None,
    }


def steady_state(replays, window=5, tol=0.05, report_runs=5):
    """Index range of the replays used for reporting and whether the steady state was reached."""
    ex = [r["window_ns"] for r in replays if r["window_ns"] > 0]
    n = len(ex)
    for k in range(window, n + 1):
        last = ex[k - window:k]
        mean = sum(last) / window
        if mean > 0 and (max(last) - min(last)) <= tol * mean:
            start = k
            end = min(n, k + report_runs)
            if end - start < 1:
                start, end = k - window, k
            return list(range(start, end)), True
    m = min(report_runs, n)
    return list(range(n - m, n)), False


def summarize(replays, optime, n_ssd, ss_cfg):
    idx, converged = steady_state(replays, ss_cfg.get("window", 5), ss_cfg.get("tolerance", 0.05),
                                  ss_cfg.get("report_runs", 5))
    mets = [replay_metrics(replays[i]) for i in idx]

    def avg(key):
        vals = [m[key] for m in mets if m[key] is not None]
        return sum(vals) / len(vals) if vals else None

    out = {"replays_total": len(replays), "replays_used": idx, "steady_state_reached": converged,
           "window_s": avg("exec_ns") / 1e9, "window_s_per_replay": [r["window_ns"] / 1e9 for r in replays]}
    for k in ["read_bw_accum", "write_bw_accum"]:
        v = avg(k)
        out[k + "_gbps_chip"] = v * n_ssd if v is not None else None
    out["avg_read_latency_us"] = avg("avg_read_latency_us")
    out["avg_write_latency_us"] = avg("avg_write_latency_us")
    nops = len(optime[idx[0]])
    out["op_time_s"] = [sum(optime[i][k][0] for i in idx) / len(idx) / 1e9 for k in range(nops)]
    out["op_stall_s"] = [sum(optime[i][k][1] for i in idx) / len(idx) / 1e9 for k in range(nops)]
    return out


def run_window(exp, trace_path, mode, logical_bytes_per_ssd, occupancy, write_bytes_per_replay, work_dir,
               timeout=None, cache_key=""):
    """Run MQSim for one (trace, mode). Returns the summary dict (cached in <work_dir>/<tag>.<mode>.summary.json)."""
    mq = exp.exp.get("mqsim", {})
    ss = dict(mq.get("steady_state", {}))
    os.makedirs(work_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(trace_path))[0]
    run_trace = os.path.join(work_dir, f"{tag}.{mode}.trace")
    ssd_xml = os.path.join(work_dir, f"{tag}.{mode}.ssd.xml")
    replays = int(ss.get("max_replays", 30))
    occ = occupancy * 100
    if mode == "nogc":
        # fresh SSD without GC: the SSD is made large enough to hold everything written by a few replays
        replays = 3
        ss.update({"window": 1, "report_runs": 2, "tolerance": 1.0})
        logical_bytes_per_ssd = max(logical_bytes_per_ssd, 1.5 * (replays + 1) * write_bytes_per_replay)
        occ = 0
    geo = make_ssd_config(exp, mode, logical_bytes_per_ssd, ssd_xml)
    if mode != "nogc":
        # valid data of the simulated layers relative to the logical capacity that is actually simulated
        occ = min(occ, 100.0 * occupancy * logical_bytes_per_ssd / geo["logical_bytes"])
    with open(ssd_xml) as f:
        key = hashlib.sha1((cache_key + f.read() + f"{replays}|{occ}|{json.dumps(ss, sort_keys=True)}|"
                            f"{os.path.getmtime(mqsim_binary())}").encode()).hexdigest()
    cache = os.path.join(work_dir, f"{tag}.{mode}.summary.json")
    if cache_key and os.path.exists(cache):
        with open(cache) as f:
            s = json.load(f)
        if s.get("cache_key") == key:
            s["cached"] = True
            return s
    if os.path.lexists(run_trace):
        os.remove(run_trace)
    os.symlink(os.path.abspath(trace_path), run_trace)
    wl_xml = os.path.join(work_dir, f"{tag}.{mode}.workload.xml")
    make_workload(run_trace, occ, replays, wl_xml, geo)
    log = os.path.join(work_dir, f"{tag}.{mode}.log")
    reps, optime, ftl = run_mqsim(ssd_xml, wl_xml, run_trace, log, timeout, replays)
    s = summarize(reps, optime, int(exp.tier2["ssd_per_chip"]), ss)
    s["mode"] = mode
    s["ftl"] = ftl
    s["ssd_blocks_per_plane"] = geo["blocks_per_plane"]
    s["ssd_occupancy_pct"] = occ
    s["cache_key"] = key
    with open(cache, "w") as f:
        json.dump(s, f)
    for ext in (".optime.csv",):
        try:
            os.remove(run_trace + ext)   # large; its averages are kept in the summary
        except OSError:
            pass
    return s
