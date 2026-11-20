"""Steps 4-5: tiered memory simulation (Tier 1 = HBM, Tier 2 = flash) for one window.

Capacity: Tier 1 = tier1_ratio x off-chip capacity per chip. When only `layers_simulated` layers are simulated,
the share of Tier 1 for per-layer persistent data (stashed activations) is scaled, while data whose size does not
depend on the number of layers (shared buffers, one layer of gathered weights) keeps its full size:
    C_sim = (C - fixed) * L_sim / L + fixed
"""
from .config import GB
from .placement.belady import BeladyPlacement, LRUPlacement

POLICIES = {"belady": BeladyPlacement, "lru": LRUPlacement}


def tier1_capacity(exp, window, aspace):
    total_cap = exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB
    T = window.tensors
    shared = sum(t.size for t in T.values() if t.layer < 0)
    weights_one_layer = sum(t.size for t in T.values() if t.kind == "weight") / window.layers_simulated
    fixed = shared + weights_one_layer
    scale = window.layers_simulated / window.layers_total
    if total_cap <= fixed:
        return total_cap
    return (total_cap - fixed) * scale + fixed


def initial_location(aspace):
    # training: nothing exists before the first window (weights are all-gathered, activations are produced)
    return [None for _ in aspace.blocks]


def migration_histogram(counts, blocks):
    """Fig. 6: share of the inter-tier migration volume by how many times the same data migrates."""
    buckets = {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, ">=5": 0.0}
    for b, n in enumerate(counts):
        if n <= 0:
            continue
        key = str(n) if n < 5 else ">=5"
        buckets[key] += n * blocks[b].nbytes
    tot = sum(buckets.values())
    return {k: (v / tot if tot else 0.0) for k, v in buckets.items()}


def simulate(exp, window, aspace, per_op_accesses, mig):
    pcfg = exp.exp.get("placement", {})
    policy = POLICIES[pcfg.get("policy", "belady")](pcfg)
    cap = tier1_capacity(exp, window, aspace)
    init = initial_location(aspace)
    t1_bytes, events, stats = policy.run(per_op_accesses, aspace.blocks, cap, init, mig=mig, ops=window.ops)
    counts = stats.pop("migration_count_per_block")
    # migrations also move data in/out of HBM: promotion writes HBM, demotion reads HBM
    mig_bytes = 0.0
    for e in events:
        if e.copy != 1:
            continue
        if e.cause == "promotion" and e.kind == "read":
            t1_bytes[e.op][1] += e.nbytes
            mig_bytes += e.nbytes
        elif e.cause == "demotion" and e.kind == "write":
            t1_bytes[e.op][0] += e.nbytes
            mig_bytes += e.nbytes
    t2_all = sum(e.nbytes for e in events if e.copy == 1 and e.kind in ("read", "write"))
    t1_all = sum(a + b for a, b in t1_bytes)
    stats.update({
        "tier1_capacity_gb_simulated": cap / GB,
        "offchip_access_gb": sum(a.nbytes for acc in per_op_accesses for a in acc) / GB,
        "tier1_access_gb": t1_all / GB,
        "tier2_access_gb": t2_all / GB,
        "inter_tier_migration_gb": mig_bytes / GB,          # Fig. 13
        "tier2_direct_access_gb": sum(e.nbytes for e in events if e.copy == 1 and e.cause == "direct") / GB,
        "migration_histogram": migration_histogram(counts, aspace.blocks),   # Fig. 6
    })
    stats.update(mig.stats())
    return {"capacity": cap, "initial_location": init, "t1_bytes": t1_bytes, "events": events, "stats": stats}
