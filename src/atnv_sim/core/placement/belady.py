"""Oracle data placement: Belady's replacement + proactive promotion/demotion (all architectures, Q10).

The window (one micro-batch: forward + backward) repeats, so the access sequence is replicated three times:
replica 0 warms up Tier 1 and the Art Nouveau misprediction list, replica 1 is the steady state that is reported
and replayed in MQSim, replica 2 only provides the future for replica 1.

Horizontally-tiered memory (Q11): on a Tier 1 miss, the block is brought into Tier 1 if its next use is nearer
than that of the Belady victim (or Tier 1 has room); otherwise the accelerator accesses Tier 2 directly
(Tier 2 <-> on-chip SRAM, source of FTL_OnChip). Promotions and the demotions that make room for them are issued
`lookahead_ops` ops ahead (proactive); a demotion is never issued before the last use of the victim.
HOW a block moves (copy / migrate / evict / demote) is decided by the MigrationPolicy.
"""
import heapq

from .base import PlacementPolicy, T2Event

INF = float("inf")


class BeladyPlacement(PlacementPolicy):
    name = "belady"

    def run(self, per_op_accesses, blocks, capacity_bytes, initial_location, mig=None, ops=None):
        L = int(self.cfg.get("lookahead_ops", 4))
        self.lru = self.name == "lru"
        self._tick = 0
        mode_direct = self.cfg.get("access_mode", "direct") == "direct"
        nops = len(per_op_accesses)
        copies = 3
        nblk = len(blocks)
        bsize = [b.nbytes for b in blocks]

        uses = [[] for _ in range(nblk)]
        overwrite_at = {}
        for c in range(copies):
            for i, acc in enumerate(per_op_accesses):
                g = c * nops + i
                seen = set()
                for a in acc:
                    if a.block not in seen:
                        # the first access of the block in the op decides whether the op overwrites it
                        uses[a.block].append(g)
                        seen.add(a.block)
                        overwrite_at[(a.block, g)] = a.full_write
        ptr = [0] * nblk

        def next_use(b, g):
            u, p = uses[b], ptr[b]
            while p < len(u) and u[p] <= g:
                p += 1
            ptr[b] = p
            return u[p] if p < len(u) else INF

        def is_dead_after(b, g):
            nu = next_use(b, g)
            return nu == INF or overwrite_at.get((b, nu), False)

        loc = list(initial_location)
        t2_valid = [l == "T2" for l in loc]
        last_use = [-1] * nblk
        heap, version = [], [0] * nblk
        used = 0.0
        events = []
        t1_bytes = [[0.0, 0.0] for _ in range(nops)]
        migr_count = [0] * nblk  # inter-tier migrations (promotion + demotion) in the steady replica
        stats = {"promotions_copy": 0, "promotions_migrate": 0, "demotions": 0, "evictions_free": 0,
                 "dropped_dead": 0, "forced_demotions": 0, "direct_reads": 0, "direct_writes": 0,
                 "stale_invalidations": 0}

        def push(b, nu):
            version[b] += 1
            key = -nu if not self.lru else self._tick
            heapq.heappush(heap, (key, b, version[b]))

        def record(copy, g_issue, kind, b, nbytes, cause, g_access):
            if copy not in (0, 1):
                return
            op = min(max(g_issue - copy * nops, 0), nops - 1)
            events.append(T2Event(copy, op, kind, b, nbytes, cause, blocks[b].hot, g_access - copy * nops))

        def count(key, c):
            if c == 1:
                stats[key] += 1

        def evict_one(pinned, g, c):
            nonlocal used
            held, victim = [], None
            while heap:
                negnu, b, ver = heapq.heappop(heap)
                if ver != version[b] or loc[b] != "T1":
                    continue
                if b in pinned:
                    held.append((negnu, b, ver))
                    continue
                victim = b
                break
            for h in held:
                heapq.heappush(heap, h)
            if victim is None:
                return None
            used -= bsize[victim]
            dead = is_dead_after(victim, g)
            mode = mig.evict_mode(victim, g, t2_valid[victim], not dead)
            if mode == "evict" and not t2_valid[victim] and not dead:
                mode = "demote"  # correctness: data still needed and no valid Tier 2 copy
                count("forced_demotions", c)
            if mode == "demote" and not t2_valid[victim]:
                issue = min(max(last_use[victim] + 1, g - L), g)
                record(c, issue, "write", victim, bsize[victim], "demotion", g)
                t2_valid[victim] = True
                count("demotions", c)
                if c == 1:
                    migr_count[victim] += 1
            elif t2_valid[victim]:
                count("evictions_free", c)
            else:
                count("dropped_dead", c)
                mig.on_drop(victim)
            loc[victim] = "T2" if t2_valid[victim] else None
            return victim

        def farthest_resident():
            while heap:
                negnu, b, ver = heap[0]
                if ver != version[b] or loc[b] != "T1":
                    heapq.heappop(heap)
                    continue
                return -negnu
            return -1

        for c in range(2):
            mig.begin_replica(c)
            for i, acc in enumerate(per_op_accesses):
                g = c * nops + i
                mig.on_op(i, ops[i] if ops else None)
                pinned = {a.block for a in acc}
                for a in acc:
                    b = a.block
                    nu_after = next_use(b, g)
                    if a.rw == "w" and loc[b] != "T1" and is_dead_after(b, g):
                        # data that is never read again (e.g., weight gradients reduce-scattered right away) is
                        # streamed out without being placed in either tier
                        if t2_valid[b]:
                            record(c, g, "trim", b, 0, "release", g)
                            t2_valid[b] = False
                            mig.on_drop(b)
                        loc[b] = None
                        if c == 1:
                            t1_bytes[i][1] += a.nbytes
                        last_use[b] = g
                        continue
                    if loc[b] != "T1":
                        need = bsize[b]
                        bring = True
                        if mode_direct and not self.lru and used + need > capacity_bytes:
                            bring = nu_after < farthest_resident()
                        if bring:
                            while used + need > capacity_bytes:
                                if evict_one(pinned, g, c) is None:
                                    bring = False
                                    break
                        if bring:
                            if loc[b] == "T2" or t2_valid[b]:
                                if a.full_write:
                                    if t2_valid[b]:
                                        record(c, g, "trim", b, 0, "release", g)  # old copy overwritten
                                        t2_valid[b] = False
                                        mig.on_drop(b)
                                else:
                                    pm = mig.promote_mode(b, g)
                                    issue = g - L
                                    record(c, issue, "read", b, bsize[b], "promotion", g)
                                    if pm == "migrate":
                                        record(c, issue, "trim", b, 0, "release", g)
                                        t2_valid[b] = False
                                        count("promotions_migrate", c)
                                    else:
                                        count("promotions_copy", c)
                                    if c == 1:
                                        migr_count[b] += 1
                            loc[b] = "T1"
                            used += need
                        else:
                            kind = "read" if a.rw == "r" else "write"
                            record(c, g, kind, b, a.nbytes, "direct", g)
                            count("direct_reads" if a.rw == "r" else "direct_writes", c)
                            if a.rw == "w":
                                t2_valid[b] = True
                            loc[b] = "T2" if t2_valid[b] else loc[b]
                            last_use[b] = g
                            continue
                    if a.rw == "w" and t2_valid[b]:
                        # Tier 1 copy modified: the retained Tier 2 copy becomes stale
                        record(c, g, "trim", b, 0, "release", g)
                        t2_valid[b] = False
                        mig.on_t1_write(b)
                        count("stale_invalidations", c)
                    if c == 1:
                        t1_bytes[i][0 if a.rw == "r" else 1] += a.nbytes
                    last_use[b] = g
                    self._tick += 1
                    push(b, nu_after)
        stats["t1_capacity_bytes"] = capacity_bytes
        stats["migration_count_per_block"] = migr_count
        return t1_bytes, events, stats


class LRUPlacement(BeladyPlacement):
    """LRU replacement (Section 2.3, Fig. 6): every Tier 1 miss promotes the block, the least recently used block is
    evicted. Dead data is still dropped without a write-back and migrations are still issued proactively."""
    name = "lru"
