"""Step 3: off-chip memory access trace (independent of Tier 1 / Tier 2).

Every tensor gets a virtual address range (aligned to the placement unit). The off-chip operands of each
operator (from SCALE-Sim) are expanded into block-level accesses: (block id, r|w, bytes).
The op-level trace is also written to input_files/atnv_trace/<experiment>/<window>_offchip.csv.
"""
import math
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import KB


@dataclass
class BlockInfo:
    tensor: str
    kind: str
    hot: bool
    nbytes: int          # bytes of the tensor that fall into this block
    layer: int


class AddressSpace:
    def __init__(self, tensors, block_bytes):
        self.block_bytes = block_bytes
        self.tensors = tensors
        self.blocks: List[BlockInfo] = []
        self.tensor_first_block: Dict[str, int] = {}
        va = 0
        # Layer data first (in layer order), then the shared activation buffers
        order = sorted(tensors.values(), key=lambda t: (t.layer < 0, t.layer, t.name))
        for t in order:
            t.va_base = va
            nblk = max(1, math.ceil(t.size / block_bytes))
            self.tensor_first_block[t.name] = len(self.blocks)
            for i in range(nblk):
                nb = min(block_bytes, t.size - i * block_bytes)
                self.blocks.append(BlockInfo(t.name, t.kind, t.hot, nb, t.layer))
            va += nblk * block_bytes

    def block_va(self, b):
        info = self.blocks[b]
        t = self.tensors[info.tensor]
        return t.va_base + (b - self.tensor_first_block[info.tensor]) * self.block_bytes

    def num_blocks(self):
        return len(self.blocks)

    def _range_blocks(self, tensor, start, length, total_bytes, out):
        """Distribute `total_bytes` over the blocks covering [start, start+length) of the tensor."""
        if length <= 0:
            return
        b0 = self.tensor_first_block[tensor.name]
        bb = self.block_bytes
        first, last = start // bb, (start + length - 1) // bb
        for i in range(first, last + 1):
            lo = max(start, i * bb)
            hi = min(start + length, (i + 1) * bb)
            out[b0 + i] = out.get(b0 + i, 0.0) + total_bytes * (hi - lo) / length

    def operand_blocks(self, operand):
        """Return {block id: bytes} for an operand."""
        t = self.tensors[operand.tensor]
        out = {}
        if operand.part is None:
            self._range_blocks(t, 0, t.size, operand.bytes, out)
        elif operand.part[0] == "kv_prefix":
            tokens = min(operand.part[1], t.region_tokens)
            per_region = operand.bytes / t.num_regions
            for r in range(t.num_regions):
                self._range_blocks(t, r * t.region_bytes, tokens * t.token_bytes, per_region, out)
        elif operand.part[0] == "kv_token":
            tok = min(operand.part[1], t.region_tokens - 1)
            per_region = operand.bytes / t.num_regions
            for r in range(t.num_regions):
                self._range_blocks(t, r * t.region_bytes + tok * t.token_bytes, t.token_bytes, per_region, out)
        else:
            raise ValueError(operand.part)
        return out


@dataclass
class Access:
    block: int
    rw: str
    nbytes: float
    full_write: bool


def build_block_accesses(window, aspace):
    """Return a list (one entry per op) of block-level accesses."""
    per_op = []
    for op in window.ops:
        acc = []
        for o in op.operands:
            for b, nbytes in aspace.operand_blocks(o).items():
                blk = aspace.blocks[b]
                full = o.full_write or ((o.rw == "w") and (o.part is None))  # the whole block is (over)written
                acc.append(Access(b, o.rw, nbytes, full))
        per_op.append(acc)
    return per_op


def write_offchip_trace(exp, window, timeline, tag):
    """Write the op-level off-chip access trace (step 3 output)."""
    d = exp.input_dir("atnv_trace")
    path = os.path.join(d, f"{tag}_offchip.csv")
    with open(path, "w") as f:
        f.write("op_index,op,layer,start_ns,end_ns,compute_ns,tensor,kind,rw,bytes,part\n")
        for i, op in enumerate(window.ops):
            s, e = timeline[i]
            for o in op.operands:
                t = window.tensors[o.tensor]
                part = "" if o.part is None else f"{o.part[0]}:{o.part[1]}"
                f.write(f"{i},{op.name},{op.layer},{s:.0f},{e:.0f},{op.t_compute*1e9:.0f},{o.tensor},{t.kind},{o.rw},{o.bytes},{part}\n")
    return path
