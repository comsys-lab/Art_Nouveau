"""Steps 8-9: memory stall and end-to-end execution time of one window (training iteration or inference request of
one chip; with pipeline parallelism the end-to-end latency is PP x the time of the chip, see inference_graph.py).

Operator timing (Section 2.3: "the host initiates DMA transfers to fetch data before computation, leaving the
compute units idle until the required data arrives"):

  fetch_i   = max(Tier 1 read bytes / HBM bandwidth, address translation time of the fetched pages)
  compute_i = SCALE-Sim cycles / clock
  write_i   = time to write the results of the accelerator to off-chip memory. With `output_write: hidden` (workload
              YAML, default) the write-back is hidden behind the following computation (output buffering) and costs
              nothing; with `modeled` it is max(bytes / HBM bandwidth, translation time) and results written
              directly to Tier 2 block the operator.

  HBM-only :  T = sum_i (fetch_i + compute_i + write_i)
  tiered   :  operator i ends at  max(start_i + fetch_i, arrival of its Tier 2 data) + compute_i + write_i.
              "Tier 2 data" are the promotions the operator needs (with the demotions that make room for them) and
              its direct Tier 2 reads. Inter-tier migration is issued ahead of time and runs in the background, so
              it is hidden as long as Tier 2 keeps up. This closed loop is executed inside MQSim (operator-
              synchronized replay, see Atnv_Ext.h); the window time is measured there.

Breakdown (Fig. 4) from four MQSim runs of the same trace:
  Computation = sum compute_i
  Data_mig    = T(ideal FTL, no GC) - Computation
  GC          = T(ideal FTL) - T(ideal FTL, no GC)
  FTL_OnChip  = T(FTL only for non-migration requests) - T(ideal FTL)
  FTL_Tiers   = T(full) - T(FTL only for non-migration requests)
"""
from .translation import translation_time


def hbm_bandwidth(exp):
    return exp.memory["tier1"]["bandwidth_gbps"] * 1e9


def output_write_hidden(exp):
    return exp.workload.get("output_write", "hidden") != "modeled"


def _xfer(exp, unit, nbytes):
    if nbytes <= 0:
        return 0.0
    return max(nbytes / hbm_bandwidth(exp), translation_time(exp, unit, nbytes, 0.0))


def compute_times(exp, window):
    clk = exp.clock_hz()
    for op in window.ops:
        op.t_compute = op.compute_cycles / clk
    return [op.t_compute for op in window.ops]


def hbm_only_ops(exp, window, unit="iommu"):
    """Per-op (fetch, compute, write) seconds when all data is in HBM."""
    hidden = output_write_hidden(exp)
    out = []
    for op in window.ops:
        rd = sum(o.bytes for o in op.operands if o.rw == "r")
        wr = 0 if hidden else sum(o.bytes for o in op.operands if o.rw == "w" and o.output)
        out.append((_xfer(exp, unit, rd), op.compute_cycles / exp.clock_hz(), _xfer(exp, unit, wr)))
    return out


def hbm_only_time(exp, window, weights, unit="iommu"):
    ops = hbm_only_ops(exp, window, unit)
    total = sum(w * (f + c + x) for w, (f, c, x) in zip(weights, ops))
    comp = sum(w * c for w, (f, c, x) in zip(weights, ops))
    return {"time": total, "computation": comp, "data_mig": total - comp, "gc": 0.0, "ftl_onchip": 0.0,
            "ftl_tiers": 0.0}


def stall_free_timeline(exp, window, unit="iommu"):
    """Start/end (ns) of every op with HBM-only timing (written to the off-chip access trace)."""
    t, tl = 0.0, []
    for (f, c, x) in hbm_only_ops(exp, window, unit):
        tl.append((t * 1e9, (t + f + c + x) * 1e9))
        t += f + c + x
    return tl


def tiered_op_times(exp, window, unit, t1_bytes, direct_rw):
    """Per-op (fetch, post) seconds for the closed-loop replay.

    fetch: Tier 1 reads; the translation also covers the pages read directly from Tier 2.
    post : compute + (unless hidden) write-back of the results to Tier 1."""
    hidden = output_write_hidden(exp)
    out = []
    for i, op in enumerate(window.ops):
        rd1, wr_out, _ = t1_bytes[i]
        rd2 = direct_rw[i][0]
        fetch = max(rd1 / hbm_bandwidth(exp), translation_time(exp, unit, rd1, rd2)) if (rd1 + rd2) > 0 else 0.0
        post = op.compute_cycles / exp.clock_hz()
        if not hidden:
            post += _xfer(exp, unit, wr_out)
        out.append((fetch, post))
    return out


def breakdown(times, comp):
    """times: mode -> window time (s). Returns the time and the Fig. 4 breakdown."""
    t_full = times["full"]
    t_tiers = min(times.get("ideal_tiers", t_full), t_full)
    t_ideal = min(times.get("ideal", t_tiers), t_tiers)
    t_nogc = min(times.get("nogc", t_ideal), t_ideal)
    return {"time": t_full, "computation": comp, "data_mig": t_nogc - comp, "gc": t_ideal - t_nogc,
            "ftl_onchip": t_tiers - t_ideal, "ftl_tiers": t_full - t_tiers,
            "time_ideal_ftl": t_ideal, "time_no_gc": t_nogc}
