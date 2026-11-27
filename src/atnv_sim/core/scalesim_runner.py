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
Compute cycles always use the SCALE-Sim equation above. The pod grid is 1 x (arrays per core): one core is
simulated and the cores of a chip work in parallel on their own share of the batch.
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
    """SCALE-Sim pods = the systolic arrays of one core (the cores of a chip run in parallel on their own share of
    the batch). SRAM per pod = local buffer share + global buffer share."""
    acc = exp.accel
    R, C = acc["array_dim"]
    cores = int(acc.get("cores_per_chip", 1))
    grid_rows, grid_cols = 1, int(acc["arrays_per_core"])
    pods = grid_rows * grid_cols
    sram_pod = (acc["local_buffer_mb_per_core"] * MB / acc["arrays_per_core"]
                + acc["global_buffer_mb"] * MB / (cores * pods))
    split = acc["sram_per_pod_split"]
    return {
        "R": R, "C": C, "grid_rows": grid_rows, "grid_cols": grid_cols, "pods": pods, "cores": cores,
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
        """Fill compute cycles and off-chip operands of every op of the window (steps 1-2).

        Every GEMM runs on all cores of the chip in parallel (each core on its own sequences): the compute time is
        that of one core, the off-chip traffic is the sum over the cores."""
        b = self.exp.dtype_bytes()
        cores = window.cores
        for op in window.ops:
            acc = {}       # (tensor, part, rw) -> Operand, in the order of first use

            def put(tensor, part, rw, nbytes, full=False, epoch=None, output=False):
                key = (tensor, part, rw)
                if key in acc:
                    acc[key].bytes += int(nbytes)
                else:
                    acc[key] = _operand(tensor, rw, nbytes, part, full, epoch, output)

            for o in op.pre:
                put(o.tensor, o.part, o.rw, o.bytes, o.full_write, o.epoch)
            cycles = 0.0
            for g in op.gemms:
                r = self.gemm(g.M, g.K, g.N, b, b, b)
                cycles += r["cycles"] * g.count
                if g.ifmap:
                    put(g.ifmap[0], g.ifmap[1], "r", r["ifmap"] * g.count * cores)
                if g.filter:
                    put(g.filter[0], g.filter[1], "r", r["filter"] * g.count * cores)
                if g.ofmap:
                    put(g.ofmap[0], g.ofmap[1], "w", r["ofmap"] * g.count * cores, full=(g.ofmap[1] is None),
                        epoch=g.ofmap[2], output=True)
            for o in op.post:
                put(o.tensor, o.part, o.rw, o.bytes, o.full_write, o.epoch)
            op.compute_cycles = cycles
            op.operands = list(acc.values())
        return window

    def write_topology(self, window, tag):
        """Write the SCALE-Sim inputs (GEMMs of the first layer period, one file per phase: forward / backward of a
        training iteration, prefill / decode steps of an inference request; one core) and the accelerator cfg."""
        topo_dir = os.path.join(INPUT_DIR, "topologies", self.exp.name)
        os.makedirs(topo_dir, exist_ok=True)
        paths = []
        for phase in dict.fromkeys(op.phase for op in window.ops):
            path = os.path.join(topo_dir, f"{tag}_{window.split}_{phase}.csv")
            with open(path, "w") as f:
                f.write("Layer, M, N, K,\n")
                for op in window.ops:
                    if op.layer >= window.layer_period or op.phase != phase:
                        continue
                    for g in op.gemms:
                        f.write(f"{op.name}.{g.name}(x{g.count}), {g.M}, {g.N}, {g.K},\n")
            paths.append(path)
        cfg = os.path.join(INPUT_DIR, "scalesim_config", f"{self.exp.name}.cfg")
        write_scalesim_cfg(cfg, self.pc, self.exp.dtype_bytes(), run_name=self.exp.name)
        return paths, cfg

    def write_results(self, window, tag):
        out = self.exp.output_dir("scalesim_results")
        path = os.path.join(out, f"{tag}.csv")
        with open(path, "w") as f:
            f.write("op,layer,phase,class,gemms,compute_cycles,offchip_read_bytes,offchip_write_bytes\n")
            for op in window.ops:
                rd = sum(o.bytes for o in op.operands if o.rw == "r")
                wr = sum(o.bytes for o in op.operands if o.rw == "w")
                f.write(f"{op.name},{op.layer},{op.phase},{op.op_class},{len(op.gemms)},{op.compute_cycles:.0f},{rd:.0f},{wr:.0f}\n")
        return path


def _operand(tensor, rw, nbytes, part=None, full_write=False, epoch=None, output=False):
    from .model_graph import Operand
    return Operand(tensor, rw, int(nbytes), part, full_write, epoch, output)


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
