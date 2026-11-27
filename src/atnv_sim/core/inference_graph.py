"""Transformer inference -> per-chip operator graph (GEMMs) and tensor metadata.

One window = one inference request batch on one accelerator chip (Table 3 of the paper):
  autoregressive LLM : prefill of the input tokens followed by one decode step per output token. Every step reads
                       the model parameters of the chip and the KV cache generated so far and appends the keys /
                       values of its tokens to the KV cache.
  ViT                : a single forward pass (no KV cache); the parameters are reused by the next request.

Parallelism (workload YAML `parallelism`): data / tensor / pipeline / expert.
  dp : the batch is split over the data-parallel replicas.
  tp : pathways-style split as in training (every chip holds all heads with head_dim / TP columns, FFN columns / TP).
  pp : a chip holds num_layers / PP consecutive layers (one pipeline stage). The stages are identical, so the
       end-to-end latency is PP x the time of one stage and the normalized latency is that of one stage.
  ep : (MoE) the experts are distributed over EP groups of chips. As in expert-parallel serving, every group runs
       the non-expert layers for its share of the batch (batch / EP) and receives the tokens of the whole batch
       that are routed to the experts it hosts (num_experts / EP).

Operators of a step (m tokens per sequence) in layer l, with the per-head GEMM decomposition of the training
topologies (get_Q / get_K / get_V / QxK^T / (QxK^T)xV per head):
  proj    : get_Q x heads, get_K / get_V x K/V heads; the new keys / values are appended to the KV cache
  attn.s  : QxK^T and (QxK^T)xV of all heads over KV segment s (the KV cache is scanned segment by segment)
  o_proj, ff1, ff2 : output projection and FFN (dense, or shared expert + the experts selected by the router)
The activations of a decode step (one token per sequence) stay in the on-chip buffers; the activations of a prefill
chunk / forward pass use transient off-chip buffers shared by all layers.

Selectable techniques (workload YAML):
  kv_layout
    paged      : the KV cache is organized by token position (blocks of consecutive tokens holding all sequences
                 and heads, as in paged KV caches). Blocks that are full are immutable; only the tail is written.
    contiguous : one preallocated region per sequence and head that is updated in place: every decode step
                 writes into every block of the KV cache.
  batching
    per_sequence : every sequence of the batch is processed by its own GEMM / GEMV (one token row per sequence in a
                 decode step), as the per-sequence attention GEMMs of the topologies. The parameters of a layer
                 are streamed from Tier 1 once per sequence.
    batched    : the sequences handled by a core form the rows of one GEMM.
  prefill_chunk_tokens : the input is processed in chunks of this many tokens (chunked prefill; default: the whole
                 input at once). Every chunk reads all parameters and the KV cache generated so far.
  attention_segment_mb : KV cache bytes (keys or values) scanned by one attention operator.
Simulation (experiment YAML `simulation`): `layers_simulated` of the layers of the chip, and
`decode_steps_simulated` / `prefill_chunks_simulated` steps. The first and the last step of a phase are simulated
as such; the steps in between are represented by sampled steps spread over the phase, each weighted by the number
of steps it stands for (Op.weight). The KV cache has the length of the represented steps.

MoE routing: the tokens of a prefill chunk are spread uniformly over the experts; the tokens of a decode step are
routed by a seeded pseudo-random router (`simulation.seed`), so only a subset of the experts is used per step.
"""
import math
import random

from .config import MB
from .model_graph import Gemm, Op, Operand, Tensor, Window, _is_moe_layer


def sample_steps(n_real, n_sim):
    """[(first real step, number of real steps represented)]: first and last step alone, the rest sampled."""
    if n_real <= max(n_sim, 3):
        return [(i, 1) for i in range(n_real)]
    n_bulk = max(1, n_sim - 2)
    edges = [1 + round(k * (n_real - 2) / n_bulk) for k in range(n_bulk + 1)]
    return [(0, 1)] + [(edges[k], edges[k + 1] - edges[k]) for k in range(n_bulk)] + [(n_real - 1, 1)]


def build_inference_window(exp, split=None):
    m, wl = exp.model, exp.workload
    par = wl.get("parallelism", {})
    tp, dp, pp, ep = (int(par.get(k) or 1) for k in ("tp", "dp", "pp", "ep"))
    split = split or wl.get("gemm_split", "pathways")
    if split == "auto":
        split = "pathways"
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
    moe = m.get("moe") or None
    if not moe:
        ep = 1
    b = exp.dtype_bytes()
    S_in, S_out = int(wl["input_len"]), int(wl.get("output_len") or 0)
    autoregressive = S_out > 0
    batch_all = max(1, int(wl["batch"]) // dp)          # sequences of one data-parallel replica
    # sequences in the non-expert layers of this chip: the EP groups share the batch (`ep_batch_split: true`) or
    # every group runs the whole batch
    seqs = max(1, batch_all // (ep if wl.get("ep_batch_split", True) else 1))
    seqs_core = max(1, seqs // cores)
    cores_used = min(cores, seqs)
    L_chip = math.ceil(int(m["num_layers"]) / pp)
    period = int(moe.get("every", 1)) if moe else 1
    L_sim = min(int(exp.sim.get("layers_simulated") or L_chip), L_chip)
    L_sim = max(period, (L_sim // period) * period)
    P, Pk = heads * hdp, kv_heads * hdp
    S_max = S_in + S_out
    tok_bytes = seqs * Pk * b                           # keys (or values) of one token position, all sequences
    seg_tokens = max(1, int(float(wl.get("attention_segment_mb", 16)) * MB) // tok_bytes)
    paged = wl.get("kv_layout", "paged") != "contiguous"
    chunk = min(int(wl.get("prefill_chunk_tokens") or S_in), S_in)
    n_chunks = math.ceil(S_in / chunk)
    seed = int(exp.sim.get("seed", 0))
    per_seq = wl.get("batching", "per_sequence") != "batched"

    # ---------------- steps of the request ----------------
    steps = []   # (tag, phase, tokens per sequence, first real step, steps represented, tokens before the phase)
    for i0, cnt in sample_steps(n_chunks, int(exp.sim.get("prefill_chunks_simulated") or 4)):
        steps.append((f"P{i0}", "prefill" if autoregressive else "forward", chunk, i0, cnt, 0))
    if autoregressive:
        for i0, cnt in sample_steps(S_out, int(exp.sim.get("decode_steps_simulated") or 8)):
            steps.append((f"D{i0}", "decode", 1, i0, cnt, S_in))

    # ---------------- tensors ----------------
    T = {}

    def add(name, kind, size, layer=-1):
        if name in T:
            T[name].size = max(T[name].size, int(size))
        else:
            T[name] = Tensor(name, kind, int(size), layer, hot=(kind != "buf"), base=name.split("_L")[0],
                             initial=("T2" if kind in ("weight", "expert") else None))
        return name

    def ffn_cols(l):
        if moe and _is_moe_layer(m, l):
            return max(1, int(moe["expert_ffn_hidden"]) // tp)
        return max(1, int(m["ffn_hidden"]) // tp)

    E = int(moe["num_experts"]) if moe else 0
    E_chip = max(1, E // ep) if moe else 0
    k_route = int(moe.get("experts_per_token", 1)) if moe else 0
    ff_mats = ["W1", "W2"] + (["Wg"] if swiglu else [])
    for l in range(L_sim):
        add(f"Wq_L{l}", "weight", heads * H * hdp * b, l)
        add(f"Wk_L{l}", "weight", kv_heads * H * hdp * b, l)
        add(f"Wv_L{l}", "weight", kv_heads * H * hdp * b, l)
        add(f"Wo_L{l}", "weight", P * H * b, l)
        F = ffn_cols(l)
        if moe and _is_moe_layer(m, l):
            for wn in ff_mats:
                if moe.get("shared_expert"):
                    add(f"{wn}s_L{l}", "weight", H * F * b, l)
                for e in range(E_chip):
                    add(f"{wn}x{e}_L{l}", "expert", H * F * b, l)
        else:
            for wn in ff_mats:
                add(f"{wn}_L{l}", "weight", H * F * b, l)
        if autoregressive:
            add(f"KVk_L{l}", "kv", S_max * tok_bytes, l)
            add(f"KVv_L{l}", "kv", S_max * tok_bytes, l)
    if not autoregressive:
        add("K", "buf", S_in * tok_bytes)
        add("V", "buf", S_in * tok_bytes)
    Mx = seqs * chunk                                    # tokens of a prefill chunk on the chip
    for name, cols in (("x", H), ("Q", P), ("O", P), ("x2", H)):
        add(name, "buf", Mx * cols * b)

    def kv_names(l):
        return (f"KVk_L{l}", f"KVv_L{l}") if autoregressive else ("K", "V")

    def rng(first_tok, ntok):
        return ("range", int(first_tok * tok_bytes), int(ntok * tok_bytes))

    def route(l, tag, mtok):
        """Tokens (rows per core) of this step for the shared expert and every expert hosted by the chip."""
        n_tok = batch_all * mtok * k_route
        if n_tok >= 8 * E:
            per = {e: n_tok / E for e in range(E_chip)}
        else:
            r = random.Random(f"{seed}/{l}/{tag}")
            per = {}
            for _ in range(n_tok):
                e = r.randrange(E)
                if e < E_chip:
                    per[e] = per.get(e, 0) + 1
        return {e: max(1, math.ceil(t / cores_used)) for e, t in sorted(per.items())}

    ops = []
    for (tag, phase, mtok, i0, cnt, before) in steps:
        offchip = mtok > 1                               # activations of a single token stay on chip
        Mc = mtok if per_seq else seqs_core * mtok       # rows of one GEMM
        nb = seqs_core if per_seq else 1                 # GEMMs per core and matrix
        act = seqs * mtok                                # token rows on the chip
        w_first = before + i0 * mtok                     # KV range written by the represented steps
        w_tok = cnt * mtok
        read_len = min(before + int((i0 + cnt / 2.0) * mtok) + mtok, w_first + w_tok)
        if not autoregressive:
            read_len, w_first, w_tok = mtok, 0, mtok
        for l in range(L_sim):
            kvk, kvv = kv_names(l)
            nm = f"{tag}.L{l}"
            A = lambda t: (t, None) if offchip else None
            # ---- projections of all heads; the keys / values of the new tokens go to the KV cache ----
            op = Op(f"{nm}.proj", l, phase, "SDP", 0, weight=cnt)
            op.gemms.append(Gemm("get_Q", Mc, H, hdp, heads * nb, A("x"), (f"Wq_L{l}", None),
                                 ("Q", None, None) if offchip else None))
            op.gemms.append(Gemm("get_K", Mc, H, hdp, kv_heads * nb, A("x"), (f"Wk_L{l}", None), None))
            op.gemms.append(Gemm("get_V", Mc, H, hdp, kv_heads * nb, A("x"), (f"Wv_L{l}", None), None))
            part = rng(w_first, w_tok) if (paged or not autoregressive) else rng(0, S_max)
            for kv in (kvk, kvv):
                op.post.append(Operand(kv, "w", act * Pk * b, part, output=True,
                                       epoch=(("kv",) if autoregressive else ("kv", tag, l))))
            ops.append(op)
            # ---- attention over the KV cache, segment by segment ----
            n_seg = math.ceil(read_len / seg_tokens)
            for s in range(n_seg):
                st = min(seg_tokens, read_len - s * seg_tokens)
                op = Op(f"{nm}.attn{s}", l, phase, "SDP", 1 + s, weight=cnt)
                c = heads * seqs_core
                op.gemms.append(Gemm("QxKT", mtok, hdp, st, c, None, (kvk, rng(s * seg_tokens, st)), None))
                op.gemms.append(Gemm("QxKTxV", mtok, st, hdp, c, None, (kvv, rng(s * seg_tokens, st)), None))
                if offchip and s == 0:
                    op.pre.append(Operand("Q", "r", act * P * b))
                if offchip and s == n_seg - 1:
                    op.post.append(Operand("O", "w", act * P * b, None, full_write=True, output=True))
                ops.append(op)
            # ---- output projection and FFN ----
            op = Op(f"{nm}.o_proj", l, phase, "FFN", 0, weight=cnt)
            op.gemms.append(Gemm("Concat_Linear", Mc, P, H, nb, A("O"), (f"Wo_L{l}", None),
                                 ("x2", None, None) if offchip else None))
            ops.append(op)
            F = ffn_cols(l)
            if moe and _is_moe_layer(m, l):
                br = [(f"x{e}", t) for e, t in route(l, tag, mtok).items()]
                if moe.get("shared_expert"):
                    br.insert(0, ("s", seqs_core * mtok))
            else:
                br = [("", seqs_core * mtok)]
            bsz = max(t for _, t in br) * cores_used * F * b   # hidden activations of one branch
            if offchip:
                add("h1", "buf", bsz)
                if swiglu:
                    add("hg", "buf", bsz)
            first_ffn = len(ops)   # the router runs on the output of o_proj: its result is known from here on
            for sfx, t in br:   # dense FFN, or the shared expert followed by the routed experts one by one
                op1 = Op(f"{nm}.ff1{sfx}", l, phase, "FFN", 1, weight=cnt)
                op2 = Op(f"{nm}.ff2{sfx}", l, phase, "FFN", 2, weight=cnt)
                rows = t
                t = min(t, mtok) if per_seq else t       # rows of one GEMM
                n = math.ceil(rows / t)
                if swiglu:
                    op1.gemms.append(Gemm("FF_gate", t, H, F, n, A("x2"), (f"Wg{sfx}_L{l}", None),
                                          ("hg", None, None) if offchip else None))
                op1.gemms.append(Gemm("FF1", t, H, F, n, A("x2"), (f"W1{sfx}_L{l}", None),
                                      ("h1", None, None) if offchip else None))
                op2.gemms.append(Gemm("FF2", t, F, H, n, A("h1"), (f"W2{sfx}_L{l}", None),
                                      ("x", None, None) if offchip else None))
                if swiglu and offchip:
                    op1.post.append(Operand("hg", "r", bsz))
                if sfx.startswith("x"):
                    op1.routing_op = op2.routing_op = first_ffn
                ops += [op1, op2]

    info = {"tp": tp, "dp": dp, "pp": pp, "ep": ep, "layers_per_chip": L_chip, "input_len": S_in,
            "output_len": S_out, "prefill_chunks": n_chunks, "kv_layout": "paged" if paged else "contiguous",
            "steps": [{"step": s[0], "phase": s[1], "represents": s[4]} for s in steps],
            "experts_per_chip": E_chip}
    return Window(name="inference_request", phase="infer", tensors=T, ops=ops, layers_simulated=L_sim,
                  layers_total=L_chip, split=split, heads=heads, layer_period=period, seqs_per_chip=seqs,
                  cores=cores_used, repeat=1, mode="inference",
                  hist_windows=int(wl.get("histogram_requests") or (1 if autoregressive else 10)),
                  scale_shared=True, info=info)
