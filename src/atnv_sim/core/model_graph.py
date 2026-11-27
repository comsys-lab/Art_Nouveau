"""Transformer training -> per-chip operator graph (GEMMs) and tensor metadata.

One window = one training iteration (forward + backward) of the sequences assigned to one accelerator chip
(global batch / data parallelism), executed by the cores of the chip in parallel (each core takes an equal share
of the sequences).

Operators follow the per-head GEMM decomposition of the topology files in input_files/topologies (pathways-style
tensor parallelism: every chip holds all attention heads with head_dim / TP columns, and FFN columns / TP):

  forward, layer l
    SDP attention head h (x heads) : get_Q, get_K, get_V, QxK^T, (QxK^T)xV
    FFN-class operators (x 3)      : output projection (Concat_Linear), FF1, FF2
  backward, layer l (exact mirror of the forward order, so that Algorithm 1 of the paper applies as is)
    FF2, FF1, output projection    : input-gradient GEMM (igd) + weight-gradient GEMM (wgd)
    SDP attention head h (reversed): igd/wgd of (QxK^T)xV and QxK^T, igd/wgd of get_V, get_K, get_Q

Selectable techniques (workload YAML):
  weight_sharding
    none  : the TP shard of the weights stays in the tiered memory of the chip. A layer's weights are read in the
            forward and in the backward pass and overwritten by the optimizer update that follows the weight
            gradient GEMM (the all-reduce over data parallelism is not timed).
    zero3 : weights are sharded over data parallelism and all-gathered (full write of the weight buffer) right
            before every use; weight gradients are streamed out.
  store_attention_scores
    true  : the attention matrix of every head is written to off-chip memory and kept for the backward pass
            (standard autograd behavior, QxK^T is a regular GEMM as in the topology files).
    false : fused attention; the matrix stays on chip and is recomputed in the backward pass.
  activation_recompute
    false : all activations of the forward pass are kept for the backward pass.
    true  : activation recomputation (checkpointing): only the input of every layer is kept; the backward visit of a
            layer first recomputes the activations of the layer (forward GEMMs without FF2) and then runs the
            backward GEMMs. The activations inside a layer are transient and reuse the same buffers.
  micro_batch_seqs : sequences per chip processed per window (default: global batch / data parallelism). A smaller
            value means gradient accumulation: the window repeats (sequences per chip / micro_batch_seqs) times
            per iteration, the weights stay unchanged and the gradients are added to per-layer accumulators.
Model options (model YAML): kv_heads (multi-query / grouped-query attention), ffn_type (mlp | swiglu), moe.

Every tensor carries the index used by the DTM manager (Algorithm 1): the SDP attention (head) or the FFN-class
operator (0: output projection, 1: FF1, 2: FF2) of its layer that uses it.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Tensor:
    name: str
    kind: str            # weight | act (activation) | buf (shared buffer) | wgrad (gradient accumulator)
                         # inference: kv (KV cache) | expert (MoE expert weights selected at run time)
    size: int            # bytes (per chip)
    layer: int = -1      # -1 for buffers shared by all layers
    hot: bool = False
    va_base: int = 0
    base: str = ""       # structural name without the layer
    track: Optional[tuple] = None   # ("sdp", head) | ("ffn", index) | ("sdp_range", unit bytes, [head per unit])
    initial: Optional[str] = None   # "T2": resides in Tier 2 before the first window (resident weights)


@dataclass
class Operand:
    tensor: str
    rw: str              # r | w
    bytes: int
    part: Optional[tuple] = None    # None (whole tensor) | ("range", start byte, length)
    full_write: bool = False        # the access overwrites the whole tensor
    epoch: Optional[tuple] = None   # range writes: generation of the data (a new generation overwrites the old)
    output: bool = False            # data produced by the accelerator (GEMM result written to off-chip memory)


@dataclass
class Gemm:
    """One GEMM executed by every core. M x K (ifmap) times K x N (filter) -> M x N (ofmap)."""
    name: str
    M: int
    K: int
    N: int
    count: int = 1
    ifmap: Optional[tuple] = None    # (tensor, part) or None (operand stays on chip)
    filter: Optional[tuple] = None
    ofmap: Optional[tuple] = None    # (tensor, part, epoch)


@dataclass
class Op:
    name: str
    layer: int
    phase: str                     # fwd | bwd
    op_class: str = "other"        # SDP | FFN (Algorithm 1 counters)
    index: int = 0                 # head (SDP) or FFN-class index
    gemms: List[Gemm] = field(default_factory=list)
    pre: List[Operand] = field(default_factory=list)    # accesses before the GEMMs (e.g., ZeRO-3 all-gather)
    post: List[Operand] = field(default_factory=list)   # accesses after the GEMMs (e.g., optimizer update)
    operands: List[Operand] = field(default_factory=list)
    compute_cycles: float = 0.0
    t_compute: float = 0.0
    routing_op: int = -1           # MoE expert op: index of the op at whose start the router output is known
    weight: float = 1.0            # executions represented by the op (sampled decode steps of an inference request)


@dataclass
class Window:
    name: str
    phase: str
    tensors: dict
    ops: List[Op]
    layers_simulated: int
    layers_total: int
    split: str = "pathways"
    heads: int = 0               # SDP attentions per layer (S of Algorithm 1)
    layer_period: int = 1        # layers per repeating unit (2 for alternating dense / MoE layers)
    seqs_per_chip: int = 1       # sequences per chip in one window (micro-batch)
    cores: int = 1
    repeat: int = 1              # windows per training iteration (gradient accumulation over micro-batches)
    mode: str = "training"       # training | inference
    hist_windows: int = 1        # windows over which the per-address migration count is taken (Fig. 6; ViT inference: 10)
    scale_shared: bool = False   # shared buffers occupy Tier 1 scaled by layers_simulated / layers_total
    info: dict = field(default_factory=dict)

    def op_weights(self):
        """Weight of every op in one window: layer extrapolation x executions represented by the op."""
        lw = self.layer_weights()
        return [lw[op.layer] * op.weight for op in self.ops]

    def layer_weights(self):
        """Weight of every simulated layer when the window is extrapolated to all layers of the model: the
        simulated layers are a scaled-down model of the whole stack (see tier_sim.tier1_capacity)."""
        return [self.layers_total / self.layers_simulated] * self.layers_simulated

    def per_layer_bytes(self):
        """Bytes of the tensors that exist once per layer (weights, kept activations), largest layer."""
        size = {}
        for t in self.tensors.values():
            if t.layer >= 0:
                size[t.layer] = size.get(t.layer, 0) + t.size
        return max(size.values()) if size else 0

    def shared_bytes(self):
        return sum(t.size for t in self.tensors.values() if t.layer < 0)


def seqs_per_chip(exp):
    wl = exp.workload
    dp = wl["parallelism"].get("dp", 1)
    per_chip = max(1, wl["global_batch"] // dp)
    return int(wl.get("micro_batch_seqs") or per_chip), per_chip


def _is_moe_layer(model, l):
    moe = model.get("moe")
    if not moe:
        return False
    every = int(moe.get("every", 1))
    return l % every == int(moe.get("offset", every - 1))


def _ffn_branches(model, l, tokens_core, tp):
    """Sub-networks of the FFN of layer l: (tokens per core, hidden columns per chip, count)."""
    moe = model.get("moe")
    if moe and _is_moe_layer(model, l):
        E, k = int(moe["num_experts"]), int(moe.get("experts_per_token", 1))
        fe = max(1, int(moe["expert_ffn_hidden"]) // tp)
        # tokens are assumed to be routed uniformly over the experts
        br = [(max(1, math.ceil(tokens_core * k / E)), fe, E)]
        if moe.get("shared_expert"):
            br.append((tokens_core, fe, 1))
        return br
    return [(tokens_core, max(1, int(model["ffn_hidden"]) // tp), 1)]


def build_window(exp, split=None):
    if exp.workload.get("mode", "training") == "inference":
        from .inference_graph import build_inference_window
        return build_inference_window(exp, split)
    m, wl = exp.model, exp.workload
    split = split or wl.get("gemm_split", "pathways")
    if split == "auto":
        split = "pathways"
    tp = int(wl["parallelism"].get("tp", 1))
    cores = int(exp.accel.get("cores_per_chip", 1))
    H, heads, hd = int(m["hidden"]), int(m["num_heads"]), int(m["head_dim"])
    kv_heads = int(m.get("kv_heads") or heads)
    if split == "megatron":
        heads, kv_heads = max(1, heads // tp), max(1, kv_heads // tp)
        hdp = hd
    else:
        hdp = max(1, hd // tp)
    group = heads // kv_heads
    swiglu = m.get("ffn_type", "mlp") == "swiglu"
    S = int(wl["seq_len"])
    seqs, seqs_total = seqs_per_chip(exp)
    n_micro = max(1, seqs_total // seqs)   # gradient accumulation over micro-batches
    seqs_core = max(1, seqs // cores)
    cores_used = min(cores, seqs)
    Mc = seqs_core * S                    # tokens per core
    M = Mc * cores_used                   # tokens per chip
    b = exp.dtype_bytes()
    L_total = int(m["num_layers"])
    L_sim = min(int(exp.sim.get("layers_simulated") or L_total), L_total)
    period = int((m.get("moe") or {}).get("every", 1)) if m.get("moe") else 1
    L_sim = max(period, (L_sim // period) * period)
    resident = wl.get("weight_sharding", "none") != "zero3"
    store_scores = bool(wl.get("store_attention_scores", True))
    P = heads * hdp                       # concatenated head outputs per chip
    Pk = kv_heads * hdp

    recompute = bool(wl.get("activation_recompute", False))
    # With activation recomputation only the layer input is kept for the backward pass; the activations inside a
    # layer are transient and share one buffer per kind (the same virtual addresses are reused by every layer).
    INTERNAL = ("Q", "K", "V", "P", "O", "x_ln2", "hg", "h1")
    T = {}

    def nm(base, l):
        return base if (l < 0 or (recompute and base in INTERNAL)) else f"{base}_L{l}"

    def add(base, kind, size, layer=-1, track=None):
        name = nm(base, layer)
        if name in T:
            T[name].size = max(T[name].size, int(size))
            return name
        T[name] = Tensor(name, kind, int(size), layer if name != base else -1, hot=(kind in ("act", "weight")),
                         base=base, track=track,
                         initial=("T2" if (kind == "weight" and resident) else None))
        return name

    def rng(unit, i):
        return ("range", int(unit * i), int(unit))

    head_of_group = [g * group for g in range(kv_heads)]
    # ---- shared buffers (residual stream / gradient flow), reused by every layer ----
    add("x_out", "buf", M * H * b)
    add("g_x", "buf", M * H * b)
    add("g_x2", "buf", M * H * b)
    add("g_O", "buf", M * P * b)
    add("g_Q", "buf", M * P * b)
    add("g_K", "buf", M * Pk * b)
    add("g_V", "buf", M * Pk * b)
    add("g_S", "buf", seqs * S * S * b)   # gradient of the attention matrix of one head
    ffn = {}
    for l in range(L_sim):
        br = _ffn_branches(m, l, Mc, tp)
        ffn[l] = br
        Fsum = sum(f * c for (_, f, c) in br)                       # weight columns per chip
        Asum = sum(t * f * c for (t, f, c) in br) * cores_used      # hidden activations per chip (elements)
        add("Wq", "weight", heads * H * hdp * b, l, ("sdp_range", H * hdp * b, list(range(heads))))
        add("Wk", "weight", kv_heads * H * hdp * b, l, ("sdp_range", H * hdp * b, head_of_group))
        add("Wv", "weight", kv_heads * H * hdp * b, l, ("sdp_range", H * hdp * b, head_of_group))
        add("Wo", "weight", P * H * b, l, ("ffn", 0))
        if swiglu:
            add("Wg", "weight", H * Fsum * b, l, ("ffn", 1))
        add("W1", "weight", H * Fsum * b, l, ("ffn", 1))
        add("W2", "weight", Fsum * H * b, l, ("ffn", 2))
        if resident and n_micro > 1:   # gradient accumulators (same shape as the weights)
            for wn in ["Wq", "Wk", "Wv", "Wo", "W1", "W2"] + (["Wg"] if swiglu else []):
                add("d" + wn, "wgrad", T[nm(wn, l)].size, l)
        add("x_ln1", "act", M * H * b, l, ("sdp", 0))
        add("Q", "act", M * P * b, l, ("sdp_range", M * hdp * b, list(range(heads))))
        add("K", "act", M * Pk * b, l, ("sdp_range", M * hdp * b, head_of_group))
        add("V", "act", M * Pk * b, l, ("sdp_range", M * hdp * b, head_of_group))
        if store_scores:
            add("P", "act", heads * seqs * S * S * b, l, ("sdp_range", seqs * S * S * b, list(range(heads))))
        add("O", "act", M * P * b, l, ("ffn", 0))
        add("x_ln2", "act", M * H * b, l, ("ffn", 1))
        if swiglu:
            add("hg", "act", Asum * b, l, ("ffn", 1))
        add("h1", "act", Asum * b, l, ("ffn", 2))
    add("g_h1", "buf", max(T[nm("h1", l)].size for l in range(L_sim)))

    ops = []
    w_unit, a_unit, p_unit = H * hdp * b, M * hdp * b, seqs * S * S * b
    gathered = set()

    def gather(names):
        """ZeRO-3: all-gather of the weight shards before their first use in a layer visit."""
        out = []
        if not resident:
            for x in names:
                if x not in gathered:
                    gathered.add(x)
                    out.append(Operand(x, "w", T[x].size, full_write=True))
        return out

    def update(name, part=None):
        """Resident weights: optimizer update of the weights whose gradient was just computed. With gradient
        accumulation (micro-batches) the gradient is added to its accumulator instead and the weights stay
        unchanged during the window (the update after the last micro-batch is not modeled)."""
        if not resident:
            return []
        size = T[name].size if part is None else part[2]
        if n_micro > 1:
            acc = name.replace(name.split("_L")[0], "d" + name.split("_L")[0], 1)
            return [Operand(acc, "r", size, part), Operand(acc, "w", size, part)]
        return [Operand(name, "w", size, part, full_write=(part is None), epoch=None)]

    def forward_ops(l, tag):
        """Forward operators of layer l. tag 'F': forward pass; tag 'R': recomputation of the activations of the
        layer at the beginning of its backward visit (not counted by the DTM manager, FF2 is not needed)."""
        n = lambda base: nm(base, l)
        counted = tag == "F"
        nxt = nm("x_ln1", l + 1) if l + 1 < L_sim else "x_out"
        ep = (tag, l)
        phase = "fwd" if counted else "bwd"
        for h in range(heads):
            g = h // group
            first = (h == head_of_group[g])
            op = Op(f"{tag}{l}.sdp{h}", l, phase, "SDP" if counted else "other", h)
            if h == 0:
                op.pre = gather([n("Wq"), n("Wk"), n("Wv")])
            op.gemms.append(Gemm("get_Q", Mc, H, hdp, 1, (n("x_ln1"), None), (n("Wq"), rng(w_unit, h)),
                                 (n("Q"), rng(a_unit, h), ep)))
            if first:
                op.gemms.append(Gemm("get_K", Mc, H, hdp, 1, (n("x_ln1"), None), (n("Wk"), rng(w_unit, g)),
                                     (n("K"), rng(a_unit, g), ep)))
                op.gemms.append(Gemm("get_V", Mc, H, hdp, 1, (n("x_ln1"), None), (n("Wv"), rng(w_unit, g)),
                                     (n("V"), rng(a_unit, g), ep)))
            sc = (n("P"), rng(p_unit, h)) if store_scores else None
            op.gemms.append(Gemm("QxKT", S, hdp, S, seqs_core, (n("Q"), rng(a_unit, h)), (n("K"), rng(a_unit, g)),
                                 sc + (ep,) if sc else None))
            op.gemms.append(Gemm("QxKTxV", S, S, hdp, seqs_core, sc, (n("V"), rng(a_unit, g)),
                                 (n("O"), rng(a_unit, h), ep)))
            ops.append(op)
        br = ffn[l]
        op = Op(f"{tag}{l}.o_proj", l, phase, "FFN" if counted else "other", 0, pre=gather([n("Wo")]))
        op.gemms.append(Gemm("Concat_Linear", Mc, P, H, 1, (n("O"), None), (n("Wo"), None), (n("x_ln2"), None, None)))
        ops.append(op)
        op = Op(f"{tag}{l}.ff1", l, phase, "FFN" if counted else "other", 1,
                pre=gather([n("W1")] + ([n("Wg")] if swiglu else [])))
        for (t, f, c) in br:
            if swiglu:
                op.gemms.append(Gemm("FF_gate", t, H, f, c, (n("x_ln2"), None), (n("Wg"), None), (n("hg"), None, None)))
            op.gemms.append(Gemm("FF1", t, H, f, c, (n("x_ln2"), None), (n("W1"), None), (n("h1"), None, None)))
        if swiglu:   # h1 = swish(gate) * up, computed while the up projection streams out
            op.post.append(Operand(n("hg"), "r", T[n("hg")].size))
        ops.append(op)
        if not counted:
            return
        op = Op(f"{tag}{l}.ff2", l, phase, "FFN", 2, pre=gather([n("W2")]))
        for (t, f, c) in br:
            op.gemms.append(Gemm("FF2", t, f, H, c, (n("h1"), None), (n("W2"), None), (nxt, None, None)))
        ops.append(op)

    # ---------------- forward ----------------
    for l in range(L_sim):
        gathered.clear()
        forward_ops(l, "F")
    # ---------------- backward (mirror of the forward order) ----------------
    for l in reversed(range(L_sim)):
        n = lambda base: nm(base, l)
        gathered.clear()
        if recompute:
            forward_ops(l, "R")
        ep = ("b", l)
        br = ffn[l]
        op = Op(f"B{l}.ff2", l, "bwd", "FFN", 2, pre=gather([n("W2")]))
        for (t, f, c) in br:
            op.gemms.append(Gemm("igd_FF2", t, H, f, c, ("g_x", None), (n("W2"), None), ("g_h1", None, None)))
            op.gemms.append(Gemm("wgd_FF2", f, t, H, c, (n("h1"), None), ("g_x", None), None))
        op.post = update(n("W2"))
        ops.append(op)
        op = Op(f"B{l}.ff1", l, "bwd", "FFN", 1, pre=gather([n("W1")] + ([n("Wg")] if swiglu else [])))
        if swiglu:
            op.pre.append(Operand(n("hg"), "r", T[n("hg")].size))
        for (t, f, c) in br:
            op.gemms.append(Gemm("igd_FF1", t, f, H, c, ("g_h1", None), (n("W1"), None), ("g_x2", None, None)))
            op.gemms.append(Gemm("wgd_FF1", H, t, f, c, (n("x_ln2"), None), ("g_h1", None), None))
            if swiglu:
                op.gemms.append(Gemm("igd_FF_gate", t, f, H, c, ("g_h1", None), (n("Wg"), None), ("g_x2", None, None)))
                op.gemms.append(Gemm("wgd_FF_gate", H, t, f, c, (n("x_ln2"), None), ("g_h1", None), None))
        op.post = update(n("W1")) + (update(n("Wg")) if swiglu else [])
        ops.append(op)
        op = Op(f"B{l}.o_proj", l, "bwd", "FFN", 0, pre=gather([n("Wo")]))
        op.gemms.append(Gemm("igd_Concat_Linear", Mc, H, P, 1, ("g_x2", None), (n("Wo"), None), ("g_O", None, None)))
        op.gemms.append(Gemm("wgd_Concat_Linear", P, Mc, H, 1, (n("O"), None), ("g_x2", None), None))
        op.post = update(n("Wo"))
        ops.append(op)
        for h in reversed(range(heads)):
            g = h // group
            first = (h == head_of_group[g])
            op = Op(f"B{l}.sdp{h}", l, "bwd", "SDP", h)
            if h == heads - 1:
                op.pre = gather([n("Wq"), n("Wk"), n("Wv")])
            sc = (n("P"), rng(p_unit, h)) if store_scores else None
            if not store_scores:   # fused attention: the attention matrix is recomputed on chip
                op.gemms.append(Gemm("QxKT", S, hdp, S, seqs_core, (n("Q"), rng(a_unit, h)), (n("K"), rng(a_unit, g)), None))
            op.gemms.append(Gemm("igd_QxKTxV", S, hdp, S, seqs_core, ("g_O", rng(a_unit, h)), (n("V"), rng(a_unit, g)),
                                 ("g_S", None, None)))
            op.gemms.append(Gemm("wgd_QxKTxV", S, S, hdp, seqs_core, sc, ("g_O", rng(a_unit, h)),
                                 ("g_V", rng(a_unit, g), ep)))
            op.gemms.append(Gemm("igd_QxKT", S, S, hdp, seqs_core, ("g_S", None), (n("K"), rng(a_unit, g)),
                                 ("g_Q", rng(a_unit, h), ep)))
            op.gemms.append(Gemm("wgd_QxKT", hdp, S, S, seqs_core, (n("Q"), rng(a_unit, h)), ("g_S", None),
                                 ("g_K", rng(a_unit, g), ep)))
            proj = [("Q", "Wq", "g_Q", h)] + ([("K", "Wk", "g_K", g), ("V", "Wv", "g_V", g)] if first else [])
            for (_, wn, gn, idx) in proj:
                op.gemms.append(Gemm(f"igd_get_{wn[1].upper()}", Mc, hdp, H, 1, (gn, rng(a_unit, idx)),
                                     (n(wn), rng(w_unit, idx)), ("g_x", None, None)))
                op.gemms.append(Gemm(f"wgd_get_{wn[1].upper()}", H, Mc, hdp, 1, (n("x_ln1"), None),
                                     (gn, rng(a_unit, idx)), None))
                op.post += update(n(wn), rng(w_unit, idx))
            ops.append(op)
    return Window(name="train_iteration", phase="train", tensors=T, ops=ops, layers_simulated=L_sim,
                  layers_total=L_total, split=split, heads=heads, layer_period=period, seqs_per_chip=seqs,
                  cores=cores_used, repeat=n_micro)


def footprint_bytes(exp, window=None):
    """Per-chip off-chip memory footprint of the full model (all layers)."""
    w = window or build_window(exp)
    lw = w.layer_weights()
    per_layer = sum(t.size * lw[t.layer] for t in w.tensors.values() if t.layer >= 0)
    if exp.workload.get("weight_sharding", "none") == "zero3":
        # gathered weights are transient: only one layer of them exists at a time
        wsum = sum(t.size * lw[t.layer] for t in w.tensors.values() if t.kind == "weight")
        per_layer += -wsum + wsum / w.layers_total
    shared = sum(t.size for t in w.tensors.values() if t.layer < 0)
    return per_layer + shared
