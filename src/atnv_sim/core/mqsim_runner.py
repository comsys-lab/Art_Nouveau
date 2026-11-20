"""Step 7: MQSim execution and effective bandwidth extraction.

* The SSD configuration is generated from input_files/mqsim_config/<template> so that the logical capacity of
  one SSD equals (Tier 2 capacity per chip) / (SSDs per chip).
* MQSim modes: full (FTL_Mode=CONVENTIONAL), ideal_tiers (CONVENTIONAL, but requests caused by inter-tier
  migration have no FTL cost), ideal (FTL_Mode=IDEAL: no FTL cost at all), nogc (IDEAL + GC disabled, fresh SSD)
  -> used for the time breakdown (FTL_Tiers, FTL_OnChip, GC).
* The window trace is replayed (closed loop: a replay starts after the previous one completes) until the last
  `window` replay execution times satisfy (max - min) <= tolerance x mean (Section 2.2); the following
  `report_runs` replays are averaged.

Effective bandwidth (both are reported, Q15):
  accumulated : transferred bytes / sum of request latencies (paper's definition, used for Section 2/4
                comparisons)
  span        : transferred bytes / (last completion - first arrival) of reads (writes) in a replay
                (used to compute memory stalls)
"""
import csv
import json
import math
import os
import re
import subprocess

from .config import INPUT_DIR, MQSIM_DIR, KB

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
    blocks = max(16, math.ceil(phys / (g["planes"] * block_bytes)))
    xml = _xml_set(xml, "Block_No_Per_Plane", blocks)
    if cache_scale != 1.0:
        cache = int(_xml_get(xml, "Data_Cache_Capacity"))
        xml = _xml_set(xml, "Data_Cache_Capacity", max(4 * 1024 * 1024, int(cache * cache_scale)))
    for k, v in MODES[mode].items():
        xml = _xml_set(xml, k, v)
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


def run_mqsim(ssd_xml, wl_xml, trace_path, log_path, timeout=None):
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
    with open(trace_path + ".ftl.json") as f:
        ftl = json.load(f)
    return replays, ftl


def replay_metrics(r):
    exec_ns = r["last_completion_ns"] - r["first_arrival_ns"]
    rd_span = r["last_read_completion_ns"] - r["first_read_arrival_ns"] if r["read_bytes"] > 0 else 0
    wr_span = r["last_write_completion_ns"] - r["first_write_arrival_ns"] if r["write_bytes"] > 0 else 0
    return {
        "exec_ns": exec_ns,
        "read_bytes": r["read_bytes"], "write_bytes": r["write_bytes"],
        # bytes per ns == GB/s
        "read_bw_span": r["read_bytes"] / rd_span if rd_span > 0 else None,
        "write_bw_span": r["write_bytes"] / wr_span if wr_span > 0 else None,
        "read_bw_accum": r["read_bytes"] / r["sum_read_device_ns"] if r["sum_read_device_ns"] > 0 else None,
        "write_bw_accum": r["write_bytes"] / r["sum_write_device_ns"] if r["sum_write_device_ns"] > 0 else None,
        "avg_read_latency_us": r["sum_read_device_ns"] / r["read_requests"] / 1e3 if r["read_requests"] else None,
        "avg_write_latency_us": r["sum_write_device_ns"] / r["write_requests"] / 1e3 if r["write_requests"] else None,
    }


def steady_state(replays, window=5, tol=0.05, report_runs=5):
    """Index range of the replays used for reporting and whether the steady state was reached."""
    ex = [replay_metrics(r)["exec_ns"] for r in replays if r["read_requests"] + r["write_requests"] > 0]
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


def summarize(replays, n_ssd, ss_cfg):
    idx, converged = steady_state(replays, ss_cfg.get("window", 5), ss_cfg.get("tolerance", 0.05),
                                  ss_cfg.get("report_runs", 5))
    mets = [replay_metrics(replays[i]) for i in idx]

    def avg(key):
        vals = [m[key] for m in mets if m[key] is not None]
        return sum(vals) / len(vals) if vals else None

    out = {"replays_total": len(replays), "replays_used": idx, "steady_state_reached": converged,
           "exec_ns_per_ssd": avg("exec_ns")}
    for k in ["read_bw_span", "write_bw_span", "read_bw_accum", "write_bw_accum"]:
        v = avg(k)
        out[k + "_gbps_per_ssd"] = v
        out[k + "_gbps_chip"] = v * n_ssd if v is not None else None
    out["avg_read_latency_us"] = avg("avg_read_latency_us")
    out["avg_write_latency_us"] = avg("avg_write_latency_us")
    return out


def run_window(exp, trace_path, mode, logical_bytes_per_ssd, occupancy, write_bytes_per_replay, work_dir,
               timeout=None, cache_scale=1.0):
    """Run MQSim for one (trace, mode). Returns the summary dict."""
    mq = exp.exp.get("mqsim", {})
    ss = mq.get("steady_state", {})
    os.makedirs(work_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(trace_path))[0]
    run_trace = os.path.join(work_dir, f"{tag}.{mode}.trace")
    if os.path.lexists(run_trace):
        os.remove(run_trace)
    os.symlink(os.path.abspath(trace_path), run_trace)
    ssd_xml = os.path.join(work_dir, f"{tag}.{mode}.ssd.xml")
    geo = make_ssd_config(exp, mode, logical_bytes_per_ssd, ssd_xml, cache_scale)
    replays = int(ss.get("max_replays", 30))
    occ = occupancy * 100
    if mode == "nogc":
        # fresh SSD without GC: limit the replays so that the written data fits in the physical capacity
        free = 0.8 * geo["physical_bytes"]
        cap = int(free // max(write_bytes_per_replay, 1))
        replays = max(2, min(replays, cap, int(ss.get("window", 5)) + int(ss.get("report_runs", 5))))
        occ = 0
    wl_xml = os.path.join(work_dir, f"{tag}.{mode}.workload.xml")
    make_workload(run_trace, occ, replays, wl_xml, geo)
    log = os.path.join(work_dir, f"{tag}.{mode}.log")
    reps, ftl = run_mqsim(ssd_xml, wl_xml, run_trace, log, timeout)
    if mode == "nogc":
        ss = dict(ss)
        ss["window"] = min(int(ss.get("window", 5)), max(1, len(reps) - 1))
    s = summarize(reps, int(exp.tier2["ssd_per_chip"]), ss)
    s["mode"] = mode
    s["ftl"] = ftl
    s["ssd_blocks_per_plane"] = geo["blocks_per_plane"]
    s["replay_csv"] = run_trace + ".replay.csv"
    return s
