"""Step 6: Tier 2 events -> MQSim (extended) trace for the operator-synchronized replay.

Tier 2 physical addresses (= SSD LPNs) are allocated contiguously per tensor (the OS pre-allocates the Tier 2
range of each tensor), so a block always uses the same LPNs: a demotion overwrites them (new PPN + mapping update)
and a migration-promotion invalidates them (TRIM -> mapping update).

Trace layout (see src/mqsim/src/ssd/Atnv_Ext.h):
  0 0 <op> <fetch ns> 4 <compute ns>            operator marker
  <offset ns> 0 <LBA> <sectors> <type> <flags> <need op>   requests issued when the operator starts
`need op` is the operator that waits for the request: the access that caused a promotion (the read, the
invalidation of the Tier 2 copy if the block is migrated, and the demotion that makes room for it) or the operator
that reads directly from Tier 2. Results of the accelerator written directly to
Tier 2 block their operator only if the write-back is not hidden (-1 otherwise). The offset of an inter-tier
transfer is the time its address translation takes (cumulative within the operator).

Flags: bit0 marks reads translated outside the SSD (the FTL lookup of the conventional translation is part of the
201-cycle host-side latency); requests caused by inter-tier migration (promotion read, demotion write,
invalidation) carry bit2 so that MQSim can separate FTL_Tiers from FTL_OnChip. Tier 2 is striped over
`ssd_per_chip` SSDs (stripe_kb); only SSD 0 is simulated (symmetry).
"""
import gzip
import hashlib
import math
import os
from dataclasses import dataclass

from .config import KB
from .lpn_alloc import ranges_of
from .t2_policy_base import FLAG_MIGRATION, FLAG_UNIFIED_READ
from .translation import migration_translation_time, translation_time

SECTOR = 512


@dataclass
class TimedCmd:
    t: float         # offset from the start of the issuing operator (ns)
    kind: str        # R | W | T
    units: list
    flags: int
    cause: str
    op: int          # issuing operator
    need: int        # operator that waits for the request (-1: none)
    nbytes: float
    access_op: int = 0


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

    def build(self, events, unit, hidden_output_write):
        """Returns the commands of the steady-state window, ordered by issuing operator."""
        ev1 = sorted(((e.op, k, e) for k, e in enumerate(events) if e.copy == 1), key=lambda x: (x[0], x[1]))
        cmds = []
        cur_op, offset = -1, 0.0
        for op, _, e in ev1:
            if op != cur_op:
                cur_op, offset = op, 0.0
            start, n = self.lpn[e.block]
            migration = e.cause in ("promotion", "demotion", "invalidate", "release")
            mig = FLAG_MIGRATION if migration else 0
            if e.kind == "trim":
                # the invalidation of a migrated block is part of its promotion: the operator waits for it
                need = e.access_op if e.cause == "invalidate" else -1
                cmds.append(TimedCmd(offset, "T", list(range(start, start + n)), mig, e.cause, op, need, 0.0, e.access_op))
                continue
            k = min(n, max(1, math.ceil(e.nbytes / self.unit_bytes)))
            units = list(range(start, start + k))
            if migration:
                offset += migration_translation_time(self.exp, unit, e.nbytes) * 1e9
            elif e.kind == "read":   # direct Tier 2 read: translated before it is issued
                offset += translation_time(self.exp, unit, 0.0, e.nbytes) * 1e9
            if e.kind == "read":
                cmds.append(TimedCmd(offset, "R", units, FLAG_UNIFIED_READ | mig, e.cause, op, e.access_op, e.nbytes,
                                     e.access_op))
            else:
                need = e.access_op
                if not migration and (hidden_output_write or not e.output):
                    need = -1
                cmds.append(TimedCmd(offset, "W", units, mig, e.cause, op, need, e.nbytes, e.access_op))
        return cmds

    def ssd_local(self, u):
        su = self.stripe_units
        return (u // su) % self.n_ssd, (u // (su * self.n_ssd)) * su + (u % su)

    def write_mqsim_trace(self, cmds, op_times, path, ssd_id=0):
        """op_times: per-op (fetch s, post s). Returns statistics of the trace of one SSD."""
        type_code = {"W": 0, "R": 1, "T": 2}
        nreq = {"R": 0, "W": 0, "T": 0}
        nbytes = {"R": 0, "W": 0}
        by_op = {}
        for c in cmds:
            by_op.setdefault(c.op, []).append(c)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        h = hashlib.sha1()
        nlines = 0
        with open(path, "w") as f:
            for i, (fetch, post) in enumerate(op_times):
                line = f"0 0 {i} {int(round(fetch * 1e9))} 4 {int(round(post * 1e9))}\n"
                f.write(line)
                h.update(line.encode())
                nlines += 1
                for c in by_op.get(i, ()):
                    locs = [l for (s, l) in (self.ssd_local(u) for u in c.units) if s == ssd_id]
                    if not locs:
                        continue
                    maxu = self.max_req_units if c.kind in ("R", "W") else 1 << 30
                    for start, cnt in ranges_of(locs):
                        while cnt > 0:
                            n = min(cnt, maxu)
                            line = (f"{int(c.t)} 0 {start * self.sectors_per_unit} {n * self.sectors_per_unit} "
                                    f"{type_code[c.kind]} {c.flags} {c.need}\n")
                            f.write(line)
                            h.update(line.encode())
                            nlines += 1
                            nreq[c.kind] += 1
                            if c.kind in nbytes:
                                nbytes[c.kind] += n * self.unit_bytes
                            start += n
                            cnt -= n
        return {"requests": nreq, "bytes": nbytes, "lines": nlines, "ops": len(op_times), "sha1": h.hexdigest()}

    def write_event_csv(self, cmds, path):
        with gzip.open(path, "wt") as f:
            f.write("issue_op,offset_ns,need_op,kind,flags,cause,bytes,first_unit,units\n")
            for c in cmds:
                f.write(f"{c.op},{c.t:.0f},{c.need},{c.kind},{c.flags},{c.cause},{c.nbytes:.0f},{c.units[0] if c.units else -1},{len(c.units)}\n")
