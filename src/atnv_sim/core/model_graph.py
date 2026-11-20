"""Transformer training -> per-chip operator graph (GEMM/GEMV only) and tensor metadata.

One window = forward + backward of one micro-batch on one accelerator chip (tensor parallel shard).
  * Megatron-LM style tensor parallelism: QKV / FF1 column parallel, output projection / FF2 row parallel.
  * Weights, gradients and optimizer states are ZeRO-3 sharded over data parallelism: the TP shard of a layer's
    weights is all-gathered right before its forward use and again before its backward use (modeled as a full
    write of the weight buffer; inter-chip time is ignored, SIMULATOR_PLAN Q7/Q8). Weight gradients are written
    once (reduce-scattered afterwards, not modeled).
  * Activations stashed for backward (no recomputation): LN1 output, QKV, attention output O, LN2 output, FF1
    (GeLU) output. Attention is fused (score matrix stays on chip, Q5).
  * Two GEMM splittings (Q3):
      megatron : heads_per_chip = heads / tp, head_dim unchanged, fused QKV GEMM
      pathways : all heads on every chip with head_dim / tp, one GEMM per (head, Q|K|V) (as in the existing
                 input_files/topologies/pathways/gpt3 files)
    `split: auto` picks the one with the longer compute time.
Operator classes for the Art Nouveau workload tracker (Algorithm 1): SDP (attention, one count per head) and FFN
(output projection, FF1, FF2 -> 3 per layer); backward ops count in the same classes.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Tensor:
    name: str
    kind: str            # weight | act (stashed activation) | buf (shared buffer) | wgrad
    size: int            # bytes
    layer: int = -1      # -1 for buffers shared by all layers
    hot: bool = False
    va_base: int = 0


@dataclass
class Operand:
    tensor: str
    rw: str              # r | w
    bytes: int
    part: Optional[tuple] = None
    full_write: bool = False  # the access overwrites the whole tensor (e.g., all-gather of weights)


@dataclass
class Op:
    name: str
    layer: int
    kind: str                     # gemm | attn_fwd | attn_bwd
    phase: str                    # fwd | bwd
    M: int
    K: int
    N: int
    count: int = 1
    op_class: str = "other"       # SDP | FFN | other (Algorithm 1 counters)
    roles: dict = field(default_factory=dict)
    gathers: list = field(default_factory=list)  # weight tensors all-gathered by this op
    operands: List[Operand] = field(default_factory=list)
    compute_cycles: float = 0.0
    collective_bytes: int = 0
    t_compute: float = 0.0


@dataclass
class Window:
    name: str
    phase: str
    tensors: dict
    ops: List[Op]
    layers_simulated: int
    layers_total: int
    split: str = "megatron"
    heads_per_chip: int = 0


def _dims(exp, split):
    m = exp.model
    tp = exp.workload["parallelism"]["tp"]
    H, heads, hd = m["hidden"], m["num_heads"], m["head_dim"]
    if split == "pathways":
        return {"H": H, "heads": heads, "hd": hd // tp, "F": m["ffn_hidden"] // tp, "proj": heads * hd // tp}
    return {"H": H, "heads": heads // tp, "hd": hd, "F": m["ffn_hidden"] // tp, "proj": heads * hd // tp}


def build_window(exp, split=None):
    split = split or exp.workload.get("gemm_split", "auto")
    if split == "auto":
        from .scalesim_runner import ScaleSimRunner
        ssr = ScaleSimRunner(exp)
        best, best_c = None, -1
        for s in ("pathways", "megatron"):
            w = build_window(exp, s)
            ssr.annotate_window(w)
            c = sum(o.compute_cycles for o in w.ops)
            if c > best_c:
                best, best_c = s, c
        split = best
    wl = exp.workload
    d = _dims(exp, split)
    H, heads, hd, F, P = d["H"], d["heads"], d["hd"], d["F"], d["proj"]
    S = wl["seq_len"]
    M = wl.get("micro_batch_seqs", 1) * S
    b = exp.dtype_bytes()
    L_total = exp.model["num_layers"]
    L_sim = min(int(exp.sim.get("layers_simulated") or L_total), L_total)
    QKV = 3 * P

    T = {}

    def add(name, kind, size, layer=-1):
        T[name] = Tensor(name, kind, int(size), layer, hot=(kind in ("act", "weight")))

    # shared buffers (residual stream / gradient flow)
    add("x_out", "buf", M * H * b)
    add("g_x", "buf", M * H * b)
    add("g_x2", "buf", M * H * b)
    add("g_O", "buf", M * P * b)
    add("g_qkv", "buf", M * QKV * b)
    add("g_h1", "buf", M * F * b)
    for l in range(L_sim):
        add(f"Wqkv_L{l}", "weight", H * QKV * b, l)
        add(f"Wo_L{l}", "weight", P * H * b, l)
        add(f"W1_L{l}", "weight", H * F * b, l)
        add(f"W2_L{l}", "weight", F * H * b, l)
        add(f"x_ln1_L{l}", "act", M * H * b, l)
        add(f"qkv_L{l}", "act", M * QKV * b, l)
        add(f"O_L{l}", "act", M * P * b, l)
        add(f"x_ln2_L{l}", "act", M * H * b, l)
        add(f"h1_L{l}", "act", M * F * b, l)
        for w in ("qkv", "o", "1", "2"):
            add(f"dW{w}_L{l}", "wgrad", {"qkv": H * QKV, "o": P * H, "1": H * F, "2": F * H}[w] * b, l)

    ops = []

    def gemm(name, l, phase, Mx, Kx, Nx, ifmap, filt, ofmap, cls="other", count=1, gathers=()):
        ops.append(Op(name, l, "gemm", phase, Mx, Kx, Nx, count=count, op_class=cls,
                      roles={"ifmap": ifmap, "filter": filt, "ofmap": ofmap}, gathers=list(gathers)))

    qkv_n, qkv_count = (QKV, 1) if split == "megatron" else (hd, 3 * heads)
    # ---------------- forward ----------------
    for l in range(L_sim):
        nxt = f"x_ln1_L{l + 1}" if l + 1 < L_sim else "x_out"
        gemm(f"F{l}.qkv", l, "fwd", M, H, qkv_n, f"x_ln1_L{l}", f"Wqkv_L{l}", f"qkv_L{l}", count=qkv_count,
             gathers=[f"Wqkv_L{l}"])
        ops.append(Op(f"F{l}.attn", l, "attn_fwd", "fwd", M=S, K=hd, N=S, count=heads * wl.get("micro_batch_seqs", 1),
                      op_class="SDP", roles={"qkv": f"qkv_L{l}", "out": f"O_L{l}"}))
        gemm(f"F{l}.o_proj", l, "fwd", M, P, H, f"O_L{l}", f"Wo_L{l}", f"x_ln2_L{l}", "FFN", gathers=[f"Wo_L{l}"])
        gemm(f"F{l}.ff1", l, "fwd", M, H, F, f"x_ln2_L{l}", f"W1_L{l}", f"h1_L{l}", "FFN", gathers=[f"W1_L{l}"])
        gemm(f"F{l}.ff2", l, "fwd", M, F, H, f"h1_L{l}", f"W2_L{l}", nxt, "FFN", gathers=[f"W2_L{l}"])
    # ---------------- backward (reverse layer order) ----------------
    for l in reversed(range(L_sim)):
        gin = "g_x"
        gemm(f"B{l}.ff2_igd", l, "bwd", M, H, F, gin, f"W2_L{l}", "g_h1", "FFN", gathers=[f"W2_L{l}"])
        gemm(f"B{l}.ff2_wgd", l, "bwd", F, M, H, f"h1_L{l}", gin, f"dW2_L{l}", "FFN")
        gemm(f"B{l}.ff1_igd", l, "bwd", M, F, H, "g_h1", f"W1_L{l}", "g_x2", "FFN", gathers=[f"W1_L{l}"])
        gemm(f"B{l}.ff1_wgd", l, "bwd", H, M, F, f"x_ln2_L{l}", "g_h1", f"dW1_L{l}", "FFN")
        gemm(f"B{l}.o_igd", l, "bwd", M, H, P, "g_x2", f"Wo_L{l}", "g_O", "FFN", gathers=[f"Wo_L{l}"])
        gemm(f"B{l}.o_wgd", l, "bwd", P, M, H, f"O_L{l}", "g_x2", f"dWo_L{l}", "FFN")
        ops.append(Op(f"B{l}.attn", l, "attn_bwd", "bwd", M=S, K=hd, N=S, count=heads * wl.get("micro_batch_seqs", 1),
                      op_class="SDP", roles={"qkv": f"qkv_L{l}", "O": f"O_L{l}", "g_O": "g_O", "g_qkv": "g_qkv"}))
        if split == "megatron":
            gemm(f"B{l}.qkv_igd", l, "bwd", M, QKV, H, "g_qkv", f"Wqkv_L{l}", "g_x", gathers=[f"Wqkv_L{l}"])
            gemm(f"B{l}.qkv_wgd", l, "bwd", H, M, QKV, f"x_ln1_L{l}", "g_qkv", f"dWqkv_L{l}")
        else:
            gemm(f"B{l}.qkv_igd", l, "bwd", M, hd, H, "g_qkv", f"Wqkv_L{l}", "g_x", count=3 * heads,
                 gathers=[f"Wqkv_L{l}"])
            gemm(f"B{l}.qkv_wgd", l, "bwd", H, M, hd, f"x_ln1_L{l}", "g_qkv", f"dWqkv_L{l}", count=3 * heads)
    return Window(name="train_microbatch", phase="train", tensors=T, ops=ops, layers_simulated=L_sim,
                  layers_total=L_total, split=split, heads_per_chip=heads)


def footprint_bytes(exp, split="megatron"):
    """Per-chip off-chip footprint of the full model: stashed activations + one layer of gathered weights +
    shared buffers (weights / optimizer shards of ZeRO-3 are negligible)."""
    w = build_window(exp, split)
    stash = sum(t.size for t in w.tensors.values() if t.kind == "act") / w.layers_simulated * w.layers_total
    weights_one_layer = sum(t.size for t in w.tensors.values() if t.kind == "weight") / w.layers_simulated
    shared = sum(t.size for t in w.tensors.values() if t.layer < 0)
    return stash + weights_one_layer + shared
