"""Step 6: Tier 2 events -> MQSim (extended) trace.

Tier 2 physical addresses (= SSD LPNs) are allocated contiguously per tensor (the OS pre-allocates the Tier 2
range of each tensor, Q12), so a block always uses the same LPNs: a demotion overwrites them (new PPN + mapping
update) and a migration-promotion invalidates them (TRIM -> mapping update).

Flags: reads use unified address translation (bit0) in all architectures (Fig. 3); requests caused by inter-tier
migration (promotion read, demotion write, invalidation) carry bit2 so that MQSim can separate FTL_Tiers from
FTL_OnChip. Tier 2 is striped over `ssd_per_chip` SSDs (stripe_kb); only SSD 0 is simulated (symmetry).
"""
import gzip
import math
import os
from dataclasses import dataclass

from .config import KB
from .lpn_alloc import ranges_of
from .t2_policy_base import FLAG_MIGRATION, FLAG_UNIFIED_READ

SECTOR = 512


@dataclass
class TimedCmd:
    t: float
    kind: str        # R | W | T
    units: list
    flags: int
    cause: str
    op: int
    nbytes: float


class TraceBuilder:
    def __init__(self, exp, aspace, unit_bytes):
        self.exp = exp
        self.aspace = aspace
        self.unit_bytes = unit_bytes
        t2 = exp.tier2
        self.n_ssd = int(t2["ssd_per_chip"])
        self.stripe_units = max(1, int(t2.get("stripe_kb", 128) * KB // unit_bytes))
        self.max_req_units = max(1, int(t2.get("max_request_kb", 16) * KB // unit_bytes))
        self.sectors_per_unit = unit_bytes // SECTOR
        # contiguous Tier 2 LPN range per block (tensor order = VA order)
        self.lpn = []
        u = 0
        for b in aspace.blocks:
            n = max(1, math.ceil(b.nbytes / unit_bytes))
            self.lpn.append((u, n))
            u += n
        self.used_units = u

    def build(self, events, timeline):
        ev1 = sorted(((e.op, k, e) for k, e in enumerate(events) if e.copy == 1), key=lambda x: (x[0], x[1]))
        per_op_count, seen = {}, {}
        for op, _, _ in ev1:
            per_op_count[op] = per_op_count.get(op, 0) + 1
        cmds = []
        for op, _, e in ev1:
            j = seen.get(op, 0)
            seen[op] = j + 1
            s0, s1 = timeline[op]
            t = s0 + (s1 - s0) * j / per_op_count[op]
            start, n = self.lpn[e.block]
            mig = FLAG_MIGRATION if e.cause in ("promotion", "demotion", "release") else 0
            if e.kind == "trim":
                cmds.append(TimedCmd(t, "T", list(range(start, start + n)), mig, e.cause, op, 0.0))
                continue
            k = min(n, max(1, math.ceil(e.nbytes / self.unit_bytes)))
            units = list(range(start, start + k))
            if e.kind == "read":
                cmds.append(TimedCmd(t, "R", units, FLAG_UNIFIED_READ | mig, e.cause, op, e.nbytes))
            else:
                cmds.append(TimedCmd(t, "W", units, mig, e.cause, op, e.nbytes))
        cmds.sort(key=lambda c: c.t)
        return cmds

    def ssd_local(self, u):
        su = self.stripe_units
        return (u // su) % self.n_ssd, (u // (su * self.n_ssd)) * su + (u % su)

    def write_mqsim_trace(self, cmds, path, ssd_id=0):
        type_code = {"W": 0, "R": 1, "T": 2}
        lines = []
        nreq = {"R": 0, "W": 0, "T": 0}
        nbytes = {"R": 0, "W": 0}
        for c in cmds:
            locs = [l for (s, l) in (self.ssd_local(u) for u in c.units) if s == ssd_id]
            if not locs:
                continue
            maxu = self.max_req_units if c.kind in ("R", "W") else 1 << 30
            for start, cnt in ranges_of(locs):
                while cnt > 0:
                    n = min(cnt, maxu)
                    lines.append((int(c.t), start * self.sectors_per_unit, n * self.sectors_per_unit,
                                  type_code[c.kind], c.flags))
                    nreq[c.kind] += 1
                    if c.kind in nbytes:
                        nbytes[c.kind] += n * self.unit_bytes
                    start += n
                    cnt -= n
        lines.sort(key=lambda x: x[0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for (t, lba, size, typ, flags) in lines:
                f.write(f"{t} 0 {lba} {size} {typ} {flags}\n")
        return {"requests": nreq, "bytes": nbytes, "lines": len(lines)}

    def write_event_csv(self, cmds, path):
        with gzip.open(path, "wt") as f:
            f.write("t_ns,op,kind,flags,cause,bytes,first_unit,units\n")
            for c in cmds:
                f.write(f"{c.t:.0f},{c.op},{c.kind},{c.flags},{c.cause},{c.nbytes:.0f},{c.units[0] if c.units else -1},{len(c.units)}\n")
