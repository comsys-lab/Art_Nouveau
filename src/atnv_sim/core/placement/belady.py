"""Oracle data placement: Belady's replacement + proactive promotion/demotion (all architectures).

The window (one training iteration: forward + backward) repeats, so the access sequence is replicated three times:
replica 0 warms up Tier 1 and the Art Nouveau misprediction list, replica 1 is the steady state that is reported
and replayed in MQSim, replica 2 only provides the future for replica 1.

Horizontally-tiered memory. access_mode `promote`: a Tier 1 miss brings the block into Tier 1 (the accelerator
reads Tier 2 directly, source of FTL_OnChip, only if Tier 1 cannot hold the operands of the op). access_mode
`direct`: the block is brought in only if its next use is nearer than that of the Belady victim.

Proactive migration (prefetching): a share of Tier 1 (`prefetch_buffer_ratio`) is reserved as the prefetch buffer.
The promotions needed by upcoming ops are issued as early as the buffer can hold them (never before the block
reached Tier 2), so placement uses the remaining Tier 1 capacity and the total never exceeds Tier 1. The demotion
that makes room is issued together with the promotion, but never before the last use of the victim.
`lookahead_ops` optionally limits how many ops ahead a migration may be issued.
HOW a block moves (copy / migrate / evict / demote) is decided by the MigrationPolicy.
"""
import bisect
import heapq

from .base import PlacementPolicy, T2Event

INF = float("inf")


class BeladyPlacement(PlacementPolicy):
    name = "belady"

    def run(self, per_op_accesses, blocks, capacity_bytes, initial_location, mig=None, ops=None, prefetch_bytes=0.0,
            occupancy=None, count_weight=None):
        """capacity_bytes: Tier 1 bytes available for placement (without the prefetch buffer)."""
        L = self.cfg.get("lookahead_ops")
        L = int(L) if L is not None else 1 << 60
        pf_ops, pf_cum = [-1], [0.0]      # cumulative bytes brought into Tier 1 ahead of time, by needing op
        t2_since = {}                     # block -> issue op (global) of the transfer that put it into Tier 2
        self.lru = self.name == "lru"
        self._tick = 0
        mode_direct = self.cfg.get("access_mode", "direct") == "direct"
        # data kinds that the accelerator always reads from Tier 2 directly (never promoted)
        direct_kinds = set(self.cfg.get("direct_kinds") or ())
        nops = len(per_op_accesses)
        copies = 3
        nblk = len(blocks)
        bsize = [b.nbytes for b in blocks]
        occ = list(occupancy) if occupancy is not None else bsize    # Tier 1 bytes occupied by a block
        cw = list(count_weight) if count_weight is not None else [1] * nops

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
        t1_bytes = [[0.0, 0.0, 0.0] for _ in range(nops)]   # read, accelerator output write, other write
        migr_count = [0] * nblk  # inter-tier migrations (promotion + demotion) in the steady replica
        stats = {"promotions_copy": 0, "promotions_migrate": 0, "demotions": 0, "evictions_free": 0,
                 "dropped_dead": 0, "forced_demotions": 0, "direct_reads": 0, "direct_writes": 0,
                 "stale_invalidations": 0}

        def push(b, nu):
            version[b] += 1
            key = -nu if not self.lru else self._tick
            heapq.heappush(heap, (key, b, version[b]))

        def record(copy, g_issue, kind, b, nbytes, cause, g_access, output=False):
            if copy not in (0, 1):
                return
            op = min(max(g_issue - copy * nops, 0), nops - 1)
            events.append(T2Event(copy, op, kind, b, nbytes, cause, blocks[b].hot, g_access - copy * nops, output))

        def issue_op(g, nbytes):
            """Earliest op at which a transfer of `nbytes` needed by op g can be issued: the data brought in ahead
            of its use (needed by ops after the issue op, up to g) must fit in the prefetch buffer."""
            total = pf_cum[-1] + nbytes
            k = bisect.bisect_left(pf_cum, total - prefetch_bytes)     # first prefix with cum >= total - budget
            i = pf_ops[k] if k < len(pf_ops) else g
            if pf_ops[-1] == g:
                pf_cum[-1] = total
            else:
                pf_ops.append(g)
                pf_cum.append(total)
            return min(max(i, g - L, 0), g)

        def count(key, c):
            if c == 1:
                stats[key] += 1

        def evict_one(pinned, g, c, need_issue):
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
            used -= occ[victim]
            dead = is_dead_after(victim, g)
            mode = mig.evict_mode(victim, g, t2_valid[victim], not dead)
            if mode == "evict" and not t2_valid[victim] and not dead:
                mode = "demote"  # correctness: data still needed and no valid Tier 2 copy
                count("forced_demotions", c)
            if mode == "demote" and not t2_valid[victim]:
                issue = min(max(last_use[victim] + 1, need_issue), g)
                record(c, issue, "write", victim, bsize[victim], "demotion", g)
                t2_since[victim] = issue
                t2_valid[victim] = True
                count("demotions", c)
                if c == 1:
                    migr_count[victim] += cw[g - c * nops]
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
                            t1_bytes[i][1 if a.output else 2] += a.nbytes
                        last_use[b] = g
                        continue
                    if loc[b] != "T1":
                        need = occ[b]
                        bring = not (direct_kinds and blocks[b].kind in direct_kinds and a.rw == "r")
                        if mode_direct and not self.lru and used + need > capacity_bytes:
                            bring = nu_after < farthest_resident()
                        promote = (loc[b] == "T2" or t2_valid[b]) and not a.full_write
                        # data read from Tier 2 is prefetched; room for data produced by op g is made right before
                        # (a block is not read back in the op that writes it to Tier 2)
                        issue = min(max(issue_op(g, need), t2_since.get(b, -2) + 1), g) if promote \
                            else max(g - 1, last_use[b] + 1, 0)
                        if bring:
                            while used + need > capacity_bytes:
                                if evict_one(pinned, g, c, issue) is None:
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
                                    record(c, issue, "read", b, bsize[b], "promotion", g)
                                    if pm == "migrate":
                                        record(c, issue, "trim", b, 0, "invalidate", g)
                                        t2_valid[b] = False
                                        count("promotions_migrate", c)
                                    else:
                                        count("promotions_copy", c)
                                    if c == 1:
                                        migr_count[b] += cw[i]
                            loc[b] = "T1"
                            used += need
                        else:
                            kind = "read" if a.rw == "r" else "write"
                            # a direct read can be issued ahead if the migration policy knows about it earlier
                            lead = mig.direct_read_issue_op(i, ops[i] if ops else None) if kind == "read" else i
                            record(c, c * nops + min(max(lead, 0), i), kind, b, a.nbytes, "direct", g, a.output)
                            count("direct_reads" if a.rw == "r" else "direct_writes", c)
                            if a.rw == "w":
                                t2_valid[b] = True
                                t2_since[b] = g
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
                        t1_bytes[i][0 if a.rw == "r" else (1 if a.output else 2)] += a.nbytes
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
