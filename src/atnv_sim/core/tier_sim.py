"""Steps 4-5: tiered memory simulation (Tier 1 = HBM, Tier 2 = flash) for one window.

Tier 1 capacity = tier1_ratio x off-chip capacity per chip (Table 1: 32 GB); a share of it is the prefetch buffer
(placement.prefetch_buffer_ratio). Tier 2 holds whatever does not fit.

Only `layers_simulated` of the identical layers are simulated. The data of a chip is (a) the working set of the
layer being executed, whose size does not depend on the number of layers (shared buffers and one layer of weights /
kept activations), and (b) the per-layer data of all other layers. The Tier 1 space left for (b) is scaled with the
number of simulated layers so that the same share of the per-layer data fits in Tier 1 as in the full model:
    C_sim = fixed + (C - fixed) x L_sim / L
Results per window are then scaled by L / L_sim (Window.layer_weights).
"""
from .config import GB
from .placement.belady import BeladyPlacement, LRUPlacement

POLICIES = {"belady": BeladyPlacement, "lru": LRUPlacement}


def tier1_capacity(exp, window=None):
    """Returns (Tier 1 bytes used for placement in the simulation, prefetch buffer bytes, real Tier 1 bytes)."""
    total = exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB
    prefetch = float(exp.exp.get("placement", {}).get("prefetch_buffer_ratio", 0.125)) * total
    cap = total - prefetch
    if window is not None and window.scale_shared:
        # inference: all data of the chip, including the transient buffers (see `block_occupancy`), is scaled
        return cap * window.layers_simulated / window.layers_total, prefetch, total
    if window is not None and window.layers_simulated < window.layers_total:
        fixed = window.shared_bytes() + window.per_layer_bytes()
        if cap > fixed:
            cap = fixed + (cap - fixed) * window.layers_simulated / window.layers_total
    return cap, prefetch, total


def initial_location(window, aspace):
    """Resident weights start in Tier 2; everything else is produced during the first window."""
    return [("T2" if window.tensors[b.tensor].initial == "T2" else None) for b in aspace.blocks]


def block_occupancy(window, aspace):
    """Tier 1 bytes occupied by every block in the scaled-down simulation. Inference windows scale the buffers
    shared by all layers like the per-layer data (Tier 1 itself is scaled by layers_simulated / layers_total)."""
    if not window.scale_shared:
        return None
    s = window.layers_simulated / window.layers_total
    return [b.nbytes * (s if b.layer < 0 else 1.0) for b in aspace.blocks]


def migration_histogram(counts, blocks, weight_of_block, shared_scale, repeat=1):
    """Fig. 6: share of the inter-tier migration volume by how many times the same data (virtual address) migrates
    within one iteration. Buffers shared by all layers are visited by every layer, so their per-address count of
    the simulated layers is scaled to all layers (`shared_scale`). With gradient accumulation the window repeats
    `repeat` times per iteration on the same addresses."""
    buckets = {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, ">=5": 0.0}
    for b, n in enumerate(counts):
        if n <= 0:
            continue
        if blocks[b].layer < 0:
            real = max(1, int(round(n * shared_scale * repeat)))
            key = str(real) if real < 5 else ">=5"
            buckets[key] += n * shared_scale * blocks[b].nbytes
        else:
            real = max(1, int(round(n * repeat)))
            key = str(real) if real < 5 else ">=5"
            buckets[key] += n * blocks[b].nbytes * weight_of_block(b)
    tot = sum(buckets.values())
    return {k: (v / tot if tot else 0.0) for k, v in buckets.items()}


def simulate(exp, window, aspace, per_op_accesses, mig, unit=None):
    pcfg = dict(exp.exp.get("placement", {}))
    if unit is not None and pcfg.get("lookahead_ops") is None:
        # how far ahead the translation unit lets inter-tier migration be issued (see translation.py)
        pcfg["lookahead_ops"] = exp.system["translation"][unit].get("migration_lookahead_ops")
    if window.mode == "inference" and exp.workload.get("moe_expert_access", "promote") == "direct":
        # routed MoE experts are known right before their computation only: read from Tier 2 without promotion
        pcfg["direct_kinds"] = ["expert"]
    policy = POLICIES[pcfg.get("policy", "belady")](pcfg)
    cap, prefetch, cap_real = tier1_capacity(exp, window)
    init = initial_location(window, aspace)
    t1_bytes, events, stats = policy.run(per_op_accesses, aspace.blocks, cap, init, mig=mig, ops=window.ops,
                                         prefetch_bytes=prefetch, occupancy=block_occupancy(window, aspace),
                                         count_weight=[op.weight for op in window.ops])
    counts = stats.pop("migration_count_per_block")
    lw = window.layer_weights()
    op_w = window.op_weights()   # layer extrapolation x represented steps (the window repeat is applied below)

    def block_w(b):
        l = aspace.blocks[b].layer
        return lw[l] if l >= 0 else 1.0

    # counters of the steady-state window, extrapolated to all layers (weight of the op that needs the data)
    agg = {"promotion_bytes": 0.0, "demotion_bytes": 0.0, "direct_read_bytes": 0.0, "direct_write_bytes": 0.0,
           "promotions": 0.0, "demotions": 0.0, "invalidations": 0.0}
    for e in events:
        if e.copy != 1:
            continue
        w = op_w[min(max(e.access_op, 0), len(op_w) - 1)]
        if e.cause == "promotion" and e.kind == "read":
            agg["promotion_bytes"] += w * e.nbytes
            agg["promotions"] += w
        elif e.cause == "demotion" and e.kind == "write":
            agg["demotion_bytes"] += w * e.nbytes
            agg["demotions"] += w
        elif e.cause == "direct":
            agg["direct_read_bytes" if e.kind == "read" else "direct_write_bytes"] += w * e.nbytes
        elif e.kind == "trim":
            agg["invalidations"] += w
    agg = {k: v * window.repeat for k, v in agg.items()}   # per iteration
    t1_all = window.repeat * sum(w * (a + b + c) for w, (a, b, c) in zip(op_w, t1_bytes))
    mig_bytes = agg["promotion_bytes"] + agg["demotion_bytes"]
    raw = {k: stats.get(k) for k in ("promotions_copy", "promotions_migrate", "demotions", "evictions_free",
                                     "dropped_dead", "forced_demotions", "direct_reads", "direct_writes",
                                     "stale_invalidations")}
    out = {
        "tier1_capacity_gb": cap_real / GB, "tier1_placement_capacity_simulated_gb": cap / GB,
        "prefetch_buffer_gb": prefetch / GB,
        "simulated_window": raw,                                # block counts of the simulated layers
        "tier1_access_gb": t1_all / GB,
        "inter_tier_migration_gb": mig_bytes / GB,              # Fig. 13 (per iteration, all layers)
        "promotion_gb": agg["promotion_bytes"] / GB,
        "demotion_gb": agg["demotion_bytes"] / GB,
        "tier2_direct_read_gb": agg["direct_read_bytes"] / GB,
        "tier2_direct_write_gb": agg["direct_write_bytes"] / GB,
        "migration_histogram": migration_histogram(counts, aspace.blocks, block_w,
                                                   window.layers_total / window.layers_simulated,
                                                   window.repeat * window.hist_windows),   # Fig. 6
    }
    out.update(raw)
    out.update(mig.stats())
    return {"capacity": cap, "initial_location": init, "t1_bytes": t1_bytes, "events": events, "stats": out,
            "op_weights": op_w}
