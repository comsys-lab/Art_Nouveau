"""Steps 1-2: SCALE-Sim topology/config generation, execution and result parsing.

The modified SCALE-Sim in src/scalesim (Scale_out_sim.py, weight-stationary, pod grid 1 x P) computes
  * compute cycles analytically per pod:  (2*R + C + M - 1) * ceil(K/R) * ceil(N_pod/C)
  * DRAM reads with its double-buffered scratchpad model (cycle-level operand streaming).
For LLM-sized GEMMs (e.g., M = 262,144, K = 16,384) the cycle-level memory model is infeasible (operand
matrices of tens of GB). Two backends are therefore provided:
  * 'scalesim'  : run Scale_out_sim for the GEMM (small shapes only)
  * 'analytical': closed-form equivalent of the SCALE-Sim ws model (validated against SCALE-Sim, see
                  `python -m atnv_sim.run validate-scalesim`)
  * 'auto'      : 'scalesim' if the operand matrices are small enough, otherwise 'analytical'
Compute cycles always use the SCALE-Sim equation above.
"""
import contextlib
import io
import json
import math
import os
import sys

from .config import SCALESIM_DIR, INPUT_DIR, OUTPUT_DIR, MB

RD_BUF_ACTIVE_FRAC = 0.5  # Scale_out_sim: memory_system.set_params(rd_buf_active_frac=0.5)


def pod_config(exp):
    """SCALE-Sim pods = all systolic arrays of a chip. SRAM per pod = local buffer share + global buffer share."""
    acc = exp.accel
    R, C = acc["array_dim"]
    grid_rows, grid_cols = acc["scalesim_pod_grid"]
    pods = grid_rows * grid_cols
    sram_pod = (acc["local_buffer_mb_per_core"] * MB / acc["arrays_per_core"]
                + acc["global_buffer_mb"] * MB / pods)
    split = acc["sram_per_pod_split"]
    return {
        "R": R, "C": C, "grid_rows": grid_rows, "grid_cols": grid_cols, "pods": pods,
        "ifmap_sram": int(sram_pod * split["ifmap"]),
        "filter_sram": int(sram_pod * split["filter"]),
        "ofmap_sram": int(sram_pod * split["ofmap"]),
    }


def gemm_cycles(M, K, N, pc):
    """SCALE-Sim (Scale_out_sim.gather_stats) compute cycles, max over pods (grid 1 x P splits N)."""
    n_pod = math.ceil(N / pc["grid_cols"])
    m_pod = math.ceil(M / pc["grid_rows"])
    fold_rt = 2 * pc["R"] + pc["C"] + m_pod - 1
    num_fold = math.ceil(K / pc["R"]) * math.ceil(n_pod / pc["C"])
    return fold_rt * num_fold


def gemm_traffic_analytical(M, K, N, pc, if_bytes, fil_bytes, of_bytes):
    """Off-chip traffic (bytes) of one GEMM, closed form of the SCALE-Sim ws double-buffered model.

    filter : every weight is read once (K x N)
    ifmap  : read once if it fits in the active half of the ifmap scratchpad, otherwise re-read for every
             column fold of a pod (ifmap is broadcast to all pods of the grid row)
    ofmap  : written once (M x N)
    """
    n_pod = math.ceil(N / pc["grid_cols"])
    col_folds = math.ceil(n_pod / pc["C"])
    ifmap_size = M * K * if_bytes
    refetch = 1 if ifmap_size <= pc["ifmap_sram"] * RD_BUF_ACTIVE_FRAC else col_folds
    return {"ifmap": ifmap_size * refetch, "filter": K * N * fil_bytes, "ofmap": M * N * of_bytes,
            "ifmap_refetch": refetch}


def run_scalesim_gemm(M, K, N, pc, if_bytes, fil_bytes, of_bytes, work_dir):
    """Run the (modified) SCALE-Sim scale-out simulator for one GEMM. Returns cycles and traffic (bytes)."""
    if SCALESIM_DIR not in sys.path:
        sys.path.insert(0, SCALESIM_DIR)
    from Scale_out_sim import scaled_out_simulator  # noqa: E402
    os.makedirs(work_dir, exist_ok=True)
    cfg = os.path.join(work_dir, f"pod_{pc['R']}x{pc['C']}.cfg")
    # The modified SCALE-Sim uses a word size of 1 and interprets the SRAM fields as word counts
    write_scalesim_cfg(cfg, pc, if_bytes)
    topo = os.path.join(work_dir, f"gemm_{M}_{K}_{N}.csv")
    with open(topo, "w") as f:
        f.write("Layer, M, N, K,\n")
        f.write(f"gemm, {M}, {N}, {K},\n")
    sim = scaled_out_simulator()
    with contextlib.redirect_stdout(io.StringIO()):
        sim.set_params(topology_filename=topo, single_arr_config_file=cfg, grid_rows=pc["grid_rows"],
                       grid_cols=pc["grid_cols"], dataflow="ws", mnk_input=True, batch_size=1)
        sim.run_simulations_all_layers()
        sim.calc_overall_stats_all_layer()
    cycles = float(max(sim.stats_compute_cycles[0]))
    # ifmap is fetched once per grid row and broadcast to the pods of the row (SCALE-Sim copies the value
    # of the first pod of the row into every pod), so count it once per grid row
    if_words = float(sum(sim.stats_ifmap_dram_reads[0][r * pc["grid_cols"]] for r in range(pc["grid_rows"])))
    fil_words = float(sum(sim.stats_filter_dram_reads[0]))
    return {"cycles": cycles, "ifmap": if_words * if_bytes, "filter": fil_words * fil_bytes,
            "ofmap": M * N * of_bytes, "ifmap_refetch": if_words / max(M * K, 1)}


def write_scalesim_cfg(path, pc, word_bytes=1, run_name="atnv"):
    with open(path, "w") as f:
        f.write(f"""[general]
run_name = {run_name}

[architecture_presets]
ArrayHeight:    {pc['R']}
ArrayWidth:     {pc['C']}
IfmapSramSzkB:    {pc['ifmap_sram'] // word_bytes}
FilterSramSzkB:   {pc['filter_sram'] // word_bytes}
OfmapSramSzkB:    {pc['ofmap_sram'] // word_bytes}
IfmapOffset:    0
FilterOffset:   10000000
OfmapOffset:    20000000
Dataflow : ws
Bandwidth : 10
MemoryBanks: 1

[run_presets]
InterfaceBandwidth: CALC
""")


class ScaleSimRunner:
    def __init__(self, exp):
        self.exp = exp
        self.pc = pod_config(exp)
        sc = exp.exp.get("scalesim", {})
        self.backend = sc.get("backend", "auto")
        self.max_scalesim_elems = int(sc.get("max_operand_elements", 2_000_000))
        self.cache_path = os.path.join(OUTPUT_DIR, "scalesim_results", "gemm_cache.json")
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        self.cache = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path) as f:
                self.cache = json.load(f)
        self.work_dir = os.path.join(OUTPUT_DIR, "scalesim_results", "work")

    def _key(self, M, K, N, b):
        pc = self.pc
        return f"{M}x{K}x{N}|{pc['R']}x{pc['C']}|{pc['grid_rows']}x{pc['grid_cols']}|{pc['ifmap_sram']}|{b}|{self.backend}"

    def gemm(self, M, K, N, if_bytes, fil_bytes, of_bytes):
        key = self._key(M, K, N, (if_bytes, fil_bytes, of_bytes))
        if key in self.cache:
            return self.cache[key]
        use_sim = self.backend == "scalesim" or (
            self.backend == "auto" and (M * K + K * N + M * N) <= self.max_scalesim_elems)
        if use_sim:
            r = run_scalesim_gemm(M, K, N, self.pc, if_bytes, fil_bytes, of_bytes, self.work_dir)
            r["backend"] = "scalesim"
        else:
            r = gemm_traffic_analytical(M, K, N, self.pc, if_bytes, fil_bytes, of_bytes)
            r["cycles"] = gemm_cycles(M, K, N, self.pc)
            r["backend"] = "analytical"
        self.cache[key] = r
        return r

    def save(self):
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f, indent=1)

    # ------------------------------------------------------------------
    def annotate_window(self, window):
        """Fill compute cycles and off-chip operands of every op of the window (steps 1-2)."""
        b = self.exp.dtype_bytes()
        pc = self.pc
        T = window.tensors
        for op in window.ops:
            ops = []
            for wname in op.gathers:  # ZeRO-3 all-gather of the weight shard (full overwrite of the buffer)
                ops.append(_operand(wname, "w", T[wname].size, full_write=True))
            if op.kind == "gemm":
                r = self.gemm(op.M, op.K, op.N, b, b, b)
                op.compute_cycles = r["cycles"] * op.count
                ops.append(_operand(op.roles["ifmap"], "r", r["ifmap"] * op.count))
                ops.append(_operand(op.roles["filter"], "r", r["filter"] * op.count))
                ops.append(_operand(op.roles["ofmap"], "w", r["ofmap"] * op.count, full_write=True))
            else:
                S, hd = op.M, op.K
                if op.kind == "attn_fwd":   # QK^T, PV per head (fused: score stays on chip)
                    shapes = [(S, hd, S), (S, S, hd)]
                else:                       # recompute QK^T, dV, dP, dQ, dK per head
                    shapes = [(S, hd, S), (S, S, hd), (S, hd, S), (S, S, hd), (S, S, hd)]
                op.compute_cycles = sum(self.gemm(m, k, n, b, b, b)["cycles"] for (m, k, n) in shapes) * op.count
                q_bytes = S * hd * b
                q_tile = pc["pods"] * pc["ifmap_sram"] * RD_BUF_ACTIVE_FRAC
                kv_refetch = max(1, math.ceil(q_bytes / q_tile))
                qkv_bytes = op.count * S * hd * b * (1 + 2 * kv_refetch)
                ops.append(_operand(op.roles["qkv"], "r", qkv_bytes))
                if op.kind == "attn_fwd":
                    ops.append(_operand(op.roles["out"], "w", op.count * q_bytes, full_write=True))
                else:
                    ops.append(_operand(op.roles["O"], "r", op.count * q_bytes))
                    ops.append(_operand(op.roles["g_O"], "r", op.count * q_bytes))
                    ops.append(_operand(op.roles["g_qkv"], "w", op.count * 3 * q_bytes, full_write=True))
            op.operands = ops
        return window

    def write_topology(self, window, tag):
        """Write the SCALE-Sim inputs (GEMMs of layer 0, forward and backward) and the accelerator cfg."""
        topo_dir = os.path.join(INPUT_DIR, "topologies", self.exp.name)
        os.makedirs(topo_dir, exist_ok=True)
        paths = []
        for phase in ("fwd", "bwd"):
            path = os.path.join(topo_dir, f"{tag}_{window.split}_{phase}.csv")
            with open(path, "w") as f:
                f.write("Layer, M, N, K,\n")
                for op in window.ops:
                    if op.layer != 0 or op.phase != phase:
                        continue
                    if op.kind == "gemm":
                        for i in range(min(op.count, 1)):
                            f.write(f"{op.name}(x{op.count}), {op.M}, {op.N}, {op.K},\n")
                    else:
                        S, hd = op.M, op.K
                        shapes = [("qk", S, hd, S), ("pv", S, S, hd)] if op.kind == "attn_fwd" else \
                            [("qk", S, hd, S), ("dv", S, S, hd), ("dp", S, hd, S), ("dq", S, S, hd), ("dk", S, S, hd)]
                        for (nm, m, k, n) in shapes:
                            f.write(f"{op.name}.{nm}(x{op.count}), {m}, {n}, {k},\n")
            paths.append(path)
        cfg = os.path.join(INPUT_DIR, "scalesim_config", f"{self.exp.name}.cfg")
        write_scalesim_cfg(cfg, self.pc, self.exp.dtype_bytes(), run_name=self.exp.name)
        return paths, cfg

    def write_results(self, window, tag):
        out = self.exp.output_dir("scalesim_results")
        path = os.path.join(out, f"{tag}.csv")
        with open(path, "w") as f:
            f.write("op,layer,kind,M,K,N,count,compute_cycles,offchip_read_bytes,offchip_write_bytes\n")
            for op in window.ops:
                rd = sum(o.bytes for o in op.operands if o.rw == "r")
                wr = sum(o.bytes for o in op.operands if o.rw == "w")
                f.write(f"{op.name},{op.layer},{op.kind},{op.M},{op.K},{op.N},{op.count},{op.compute_cycles:.0f},{rd:.0f},{wr:.0f}\n")
        return path


def _operand(tensor, rw, nbytes, part=None, full_write=False):
    from .model_graph import Operand
    return Operand(tensor, rw, int(nbytes), part, full_write)


def validate(exp, shapes=None):
    """Compare the analytical backend with real SCALE-Sim runs on small GEMMs."""
    pc = pod_config(exp)
    shapes = shapes or [(16, 1024, 2048), (256, 1024, 2048), (512, 2048, 1024), (1024, 512, 1024)]
    rows = []
    ab = exp.dtype_bytes()
    wb = exp.dtype_bytes()
    for (M, K, N) in shapes:
        a = gemm_traffic_analytical(M, K, N, pc, ab, wb, ab)
        a["cycles"] = gemm_cycles(M, K, N, pc)
        s = run_scalesim_gemm(M, K, N, pc, ab, wb, ab, os.path.join(OUTPUT_DIR, "scalesim_results", "work"))
        rows.append(((M, K, N), a, s))
    return rows
