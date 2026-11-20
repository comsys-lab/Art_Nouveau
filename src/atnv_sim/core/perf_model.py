"""Steps 8-9: memory stall and end-to-end execution time (training iteration).

Per operator i (seconds):
  C_i  compute time (SCALE-Sim cycles / clock)
  M1_i Tier 1 (HBM) time = Tier 1 bytes / HBM bandwidth (analytical model)
  M2_i Tier 2 time       = max(read bytes / BW_read, write bytes / BW_write) (PCIe full-duplex; BW = MQSim effective
                           (span) bandwidth x SSDs per chip)
  X_i  address translation time (core/translation.py)
  T_i = max(C_i, M1_i, M2_i, X_i)      (double buffering / proactive migration; inter-chip traffic ignored, Q8)

Breakdown (Fig. 4) from four MQSim runs of the same trace:
  Computation = sum C_i
  Data_mig    = T(ideal FTL, no GC) - Computation       (HBM, Tier 2 transfers, translation)
  GC          = T(ideal FTL) - T(ideal FTL, no GC)
  FTL_OnChip  = T(FTL only for non-migration requests) - T(ideal FTL)
  FTL_Tiers   = T(full) - T(FTL only for non-migration requests)
"""
from .translation import translation_time


def hbm_bandwidth(exp):
    return exp.memory["tier1"]["bandwidth_gbps"] * 1e9


def op_base_times(exp, window, unit="iommu"):
    clk = exp.clock_hz()
    bw = hbm_bandwidth(exp)
    out = []
    for op in window.ops:
        c = op.compute_cycles / clk
        op.t_compute = c
        nbytes = sum(o.bytes for o in op.operands)
        out.append({"C": c, "M_hbm_only": nbytes / bw, "X_hbm_only": translation_time(exp, unit, nbytes, 0.0)})
    return out


def stall_free_timeline(base):
    """Start/end (ns) of every op with HBM-only timing; used as the issue times of the Tier 2 trace."""
    t = 0.0
    tl = []
    for b in base:
        d = max(b["C"], b["M_hbm_only"], b["X_hbm_only"])
        tl.append((t * 1e9, (t + d) * 1e9))
        t += d
    return tl


def window_time(exp, base, t1_bytes, t2_rw, bw_read, bw_write, unit):
    bw_hbm = hbm_bandwidth(exp)
    total = 0.0
    for i, b in enumerate(base):
        m1 = (t1_bytes[i][0] + t1_bytes[i][1]) / bw_hbm
        r2, w2 = t2_rw[i]
        m2 = max(r2 / bw_read if r2 > 0 else 0.0, w2 / bw_write if w2 > 0 else 0.0)
        x = translation_time(exp, unit, t1_bytes[i][0] + t1_bytes[i][1], r2 + w2)
        total += max(b["C"], m1, m2, x)
    return total


def evaluate(exp, base, t1_bytes, t2_rw, bws, unit):
    """bws: mode -> (read GB/s, write GB/s) per chip. Returns the time and the Fig. 4 breakdown (seconds)."""
    def T(mode):
        r, w = bws[mode]
        return window_time(exp, base, t1_bytes, t2_rw, (r or 1e-9) * 1e9, (w or 1e-9) * 1e9, unit)

    comp = sum(b["C"] for b in base)
    t_full = T("full")
    t_tiers = min(T("ideal_tiers"), t_full) if "ideal_tiers" in bws else t_full
    t_ideal = min(T("ideal"), t_tiers) if "ideal" in bws else t_tiers
    t_nogc = min(T("nogc"), t_ideal) if "nogc" in bws else t_ideal
    return {"time": t_full, "computation": comp, "data_mig": t_nogc - comp, "gc": t_ideal - t_nogc,
            "ftl_onchip": t_tiers - t_ideal, "ftl_tiers": t_full - t_tiers,
            "time_ideal_ftl": t_ideal, "time_no_gc": t_nogc}


def hbm_only_time(exp, base):
    total = sum(max(b["C"], b["M_hbm_only"], b["X_hbm_only"]) for b in base)
    comp = sum(b["C"] for b in base)
    return {"time": total, "computation": comp, "data_mig": total - comp, "gc": 0.0, "ftl_onchip": 0.0,
            "ftl_tiers": 0.0}
