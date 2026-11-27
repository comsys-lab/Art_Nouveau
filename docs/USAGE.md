# Art Nouveau: Detailed Usage

A system-level simulator for evaluating DNN training performance on flash-based tiered memory (Tier 1 HBM + Tier 2 SSD).
It simulates the accelerator with [SCALE-Sim](https://github.com/scalesim-project/scale-sim-v2) and the SSDs with an extended version of [MQSim](https://github.com/CMU-SAFARI/MQSim), then combines the two to report training iteration time, a time breakdown, and memory cost.

The bundled experiments train ViT-22B, Chinchilla 70B, GPT-3 175B, PaLM 540B, and Llama 4 400B on a TPU v4-like accelerator.

## Requirements

- Python 3 (tested with 3.12), `numpy`, `pyyaml`
- A C++ compiler (g++) and `make`

```bash
pip install numpy pyyaml
pip install -r src/scalesim/requirements.txt
```

SCALE-Sim is included in `src/scalesim`, so it does not need to be installed separately.

## Quick start

```bash
# 1. Build MQSim (once)
cd src/mqsim && make -j16 && cd ..

# 2. Run the smoke-test experiment (GPT-3, 2 layers)
python3 -m atnv_sim.run run gpt3_train_quick.yaml

# 3. Check the results
cat ../output_files/total_results/gpt3_train_quick/summary.csv
```

All commands below are run from `src/`.

## Usage

### Running an experiment

```bash
python3 -m atnv_sim.run run <experiment.yaml> [options]
```

`<experiment.yaml>` is a file name in `input_files/atnv_config/experiments/`.

| Option | Description |
|---|---|
| `--archs A [B ...]` | Architectures to run (default: `archs` in the experiment file) |
| `--tier1 R [R ...]` | Sweep the Tier 1 capacity ratio (fraction of total off-chip memory) |
| `--force` | Ignore cached MQSim results and rerun |

Examples:

```bash
# Default experiment: GPT-3, Tier 1 = 12.5%, 8 layers simulated (a few minutes)
python3 -m atnv_sim.run run gpt3_train.yaml

# Tier 1 ratio sweep
python3 -m atnv_sim.run run gpt3_train.yaml --tier1 0.5 0.25 0.125 0.05 0.025

# Another model, selected architectures
python3 -m atnv_sim.run run palm_train.yaml --archs hbm_only dpts art_nouveau

# Inference request (prefill + decode steps) instead of a training iteration
python3 -m atnv_sim.run run gpt3_infer.yaml
```

### Reproducing the paper figures

```bash
# Section 2: Fig. 4 / Fig. 5 (breakdown over the Tier 1 ratio), Fig. 6 (migration count distribution with LRU)
python3 -m atnv_sim.experiments.sec2_motivation [experiment.yaml] [--lru-only | --no-lru]

# Section 4: Fig. 10/11/12/13 (several experiments), Fig. 14/15 (Tier 1 sweep), Fig. 17 (SSD page size),
# Fig. 18 (OS page size), Table 5
python3 -m atnv_sim.experiments.sec4_evaluation [experiment.yaml ...] [--sweep] [--cost] [--ssd-page] [--os-page]

# Fig. 16: input sequence length of an inference workload (1K to 1M tokens, chunked prefill)
python3 -m atnv_sim.experiments.sec4_evaluation llama4_infer.yaml --seq-len
```

Both scripts take training (`*_train.yaml`) and inference (`*_infer.yaml`) experiments.

### Validating against SCALE-Sim

To keep runs fast, large GEMMs are computed with an analytical model (`scalesim.backend: auto`). The following command compares the analytical model against SCALE-Sim:

```bash
python3 -m atnv_sim.run validate-scalesim gpt3_train.yaml
```

## Architectures

| arch | Data movement | Address translation | SSD FTL |
|---|---|---|---|
| `hbm_only` | All data in HBM (normalization baseline) | IOMMU | – |
| `dp` | Always migrate / demote; migration issued on demand | IOMMU, conventional translation (page walk + FTL lookup) | conventional |
| `baseline` | Always migrate / demote; migration issued one operator ahead | IOMMU + unified translation (Section 2) | conventional |
| `dpts` | Always migrate / demote; migration issued as early as the prefetch buffer allows | NeuMMU + unified translation | conventional |
| `art_nouveau` | DTM manager chooses copy / migrate and evict / demote | NeuMMU + unified translation | conventional |
| `ideal` | Same decisions as `art_nouveau` | NeuMMU + unified translation | zero FTL cost |

`ideal` removes only the FTL overhead itself: the SSD's FTL costs nothing, and mapping updates are avoided wherever a reusable mapping can avoid them (the copy / evict decisions of the DTM manager). All remaining data movement is kept: promotion reads, demotion writes of new, modified, or non-copyable data, and GC. It is therefore a lower bound for `art_nouveau`.

The translation latencies of the paper alone do not separate `dp`, `baseline`, and `dpts`, because Tier 2 is always slower than the translation unit. The architectures therefore also differ in how far ahead the translation unit lets inter-tier migration be issued (`translation.*.migration_lookahead_ops` in the system file). This is a modeling assumption of this simulator, not a value from the paper.

All tiered architectures use the same data placement (Belady replacement with proactive migration; `placement.policy: lru` for the migration count study).
The architectures listed in `mqsim.breakdown_archs` additionally run MQSim's `ideal_tiers`, `ideal`, and `nogc` modes; GC, FTL_OnChip, and FTL_Tiers costs are separated by comparing these modes.

## Timing model

An operator fetches its operands from off-chip memory, computes, and writes its results back:

- fetch = max(bytes / HBM bandwidth, address translation time), compute = SCALE-Sim cycles, write-back = 0 with `output_write: hidden`.
- With HBM only, the iteration time is the sum over all operators.
- With tiered memory, an operator additionally waits for the Tier 2 requests it needs: the promotions of its operands, the demotions that make room for them, and direct Tier 2 reads. Inter-tier migration is issued ahead of time (as far as the prefetch buffer allows) and runs in the background, so it is hidden as long as Tier 2 keeps up.
- This closed loop runs inside MQSim (operator-synchronized trace replay): the iteration time is measured by MQSim, not derived from an average bandwidth.

An inference request is a prefill followed by one decode step per output token. Every step reads the parameters of the chip and the KV cache generated so far and appends to the KV cache. Only a few decode steps are simulated (`simulation.decode_steps_simulated`): the first and the last step as they are, and sampled steps in between that each stand for a range of steps. In Art Nouveau, parameters and immutable KV blocks are copied on promotion and evicted without a Tier 2 write; KV blocks that are still written and promoted parameters of routed MoE experts are migrated.

## Configuration

An experiment file combines a model, a system, and a workload file and sets the simulation options. To evaluate a new model or system, add a YAML file to the corresponding directory and reference it from an experiment file.

```
input_files/atnv_config/
├── experiments/   # experiment files (example below)
├── models/        # layers, hidden size, heads, K/V heads, FFN size and type, mixture of experts
├── system/        # PE arrays, buffers, HBM bandwidth, SSD count and MQSim config, OS/SSD page size, translation latency
└── workloads/     # sequence length, global batch, parallelism, and the selectable techniques below
```

| Experiment | Model | Chips (TP x DP) | Sequences per chip |
|---|---|---|---|
| `vit_train.yaml` | ViT-22B | 2 x 512 | 128 images of 256 patches |
| `chinchilla_train.yaml` | Chinchilla 70B | 2 x 512 | 4 x 2,048 tokens |
| `gpt3_train.yaml` | GPT-3 175B | 4 x 512 | 4 x 2,048 tokens |
| `palm_train.yaml` | PaLM 540B | 12 x 512 | 4 x 2,048 tokens |
| `llama4_train.yaml` | Llama 4 400B (MoE) | 32 x 64 | 32 x 8,192 tokens, micro-batches of 2 |

| Experiment | Model | Chips (DP / TP / PP / EP) | On one chip |
|---|---|---|---|
| `vit_infer.yaml` | ViT-22B | 1 / 4 / 1 / – | 48 layers, 16 images of 256 patches, one forward pass |
| `chinchilla_infer.yaml` | Chinchilla 70B | 1 / 8 / 2 / – | 40 layers, 16 sequences |
| `gpt3_infer.yaml` | GPT-3 175B | 1 / 8 / 4 / – | 24 layers, 16 sequences |
| `palm_infer.yaml` | PaLM 540B | 1 / 16 / 4 / – | 30 layers, 16 sequences |
| `llama4_infer.yaml` | Llama 4 400B (MoE) | 1 / 8 / 1 / 4 | 48 layers, 4 sequences, 32 of the 128 experts |

LLM inference uses 1,024 input and 512 output tokens with a batch of 16.

The accelerator chip is the same for every workload (`system/tpuv4_like.yaml`); the parallelism of the workload determines what one chip computes and stores. A chip of a pipeline-parallel workload holds one pipeline stage; the stages are identical, so the reported time is that of one stage and the end-to-end latency is PP times that value (the normalized latency is unchanged).

### Workload options

| Option | Values | Meaning |
|---|---|---|
| `weight_sharding` | `none` / `zero3` | `none`: the tensor-parallel shard of the weights stays in the tiered memory of the chip and is overwritten by the optimizer update. `zero3`: weights are sharded over data parallelism and all-gathered before every use. |
| `activation_recompute` | `true` / `false` | `true`: only the input of every layer is kept for the backward pass; the activations of a layer are recomputed before its backward. `false`: all activations are kept. |
| `store_attention_scores` | `true` / `false` | `true`: attention matrices are written to off-chip memory. `false`: fused attention, the matrix stays on chip. |
| `micro_batch_seqs` | integer / `null` | Sequences per chip processed at once. `null` uses global batch / DP; a smaller value means gradient accumulation. |
| `output_write` | `hidden` / `modeled` | `hidden`: writing accelerator results to off-chip memory costs no time (output buffering). `modeled`: the write-back is timed. |
| `gemm_split` | `pathways` / `megatron` | `pathways`: every chip computes all heads with head_dim / TP. `megatron`: heads / TP per chip. |

Inference workloads (`mode: inference`) use these options instead of the training-only ones (`output_write` and `gemm_split` apply to both):

| Option | Values | Meaning |
|---|---|---|
| `input_len`, `output_len`, `batch` | integers | Prefill tokens, decode steps (0: single forward pass without a KV cache), and batch size. |
| `parallelism` | `{dp, tp, pp, ep}` | Data / tensor / pipeline / expert parallelism. With `ep`, a chip runs the non-expert layers for batch / EP sequences and hosts num_experts / EP experts. |
| `batching` | `per_sequence` / `batched` | `per_sequence`: every sequence of the batch is processed by its own GEMM (a GEMV in a decode step). `batched`: the sequences of a core form the rows of one GEMM. |
| `kv_layout` | `contiguous` / `paged` | Granularity of the KV blocks that the runtime registers. `contiguous` (default for the LLMs): one block per sequence and head, sized for the whole context and updated in place by every decode step, so no block is full (immutable) before the request ends. `paged`: blocks of consecutive tokens; full blocks are immutable and copy-eligible. |
| `moe_expert_access` | `promote` / `direct` | `promote` (default): the parameters of routed experts are promoted like other data; Art Nouveau migrates them instead of copying, because their reuse depends on run-time routing (Section 3.1). `direct`: the accelerator reads them from Tier 2 without promotion; Art Nouveau, which receives the routing from the runtime, starts these reads as soon as the routing is known. |
| `moe_expert_promotion` | `migrate` / `copy` | With `moe_expert_access: promote`, how Art Nouveau promotes the parameters of routed MoE experts: `migrate` (default) or `copy` (like the other parameters). |
| `prefill_chunk_tokens` | integer / `null` | Chunked prefill; `null` processes the whole input in one pass. |
| `attention_segment_mb` | number | KV cache bytes scanned by one attention operator. |
| `histogram_requests` | integer | Requests over which the per-address migration count is taken (10 for ViT, 1 otherwise). |

### Model options

| Option | Meaning |
|---|---|
| `kv_heads` | Number of K/V projections (`null`: one per head, 1: multi-query attention, other: grouped-query attention) |
| `ffn_type` | `mlp` (FF1, FF2) or `swiglu` (gate, up, down) |
| `moe` | Mixture of experts: `every`, `num_experts`, `experts_per_token`, `expert_ffn_hidden`, `shared_expert` |

### Experiment file

```yaml
name: gpt3_train
system: system/tpuv4_like.yaml
model: models/gpt3_175b.yaml
workload: workloads/gpt3_train.yaml

tier1_ratio: 0.125                 # Tier 1 capacity ratio
archs: [hbm_only, dp, baseline, dpts, art_nouveau, ideal]

simulation:
  layers_simulated: 8              # simulate a scaled-down stack of the identical layers and extrapolate
  # inference only:
  # decode_steps_simulated: 8      # first and last decode step plus sampled steps in between, weighted
  # prefill_chunks_simulated: 4    # same for the chunks of a chunked prefill
  # seed: 0                        # MoE router of the decode steps

scalesim: {backend: auto}          # auto | scalesim | analytical
placement:
  policy: belady                   # belady | lru
  access_mode: promote             # promote | direct
  prefetch_buffer_ratio: 0.125     # share of Tier 1 reserved for data promoted ahead of its use

mqsim:
  modes: [full, ideal_tiers, ideal, nogc]
  breakdown_archs: [baseline]      # architectures that get the Fig. 4 breakdown
  parallel: 8                      # number of concurrent MQSim processes
  steady_state: {window: 5, tolerance: 0.05, report_runs: 5, max_replays: 15}

cost: {hbm_per_gb: 13.4, ssd_per_gb: 0.1}   # used for the memory cost ($/GB)
```

`system_overrides` and `workload_overrides` in an experiment file change individual values of the referenced system and workload files.
The SSD model is selected with `memory.tier2.mqsim_config` in the system file, from the XML files in `input_files/mqsim_config/`.

## Output

```
output_files/
├── scalesim_results/<exp>/   # per-operator cycles and traffic
├── mqsim_results/<exp>/      # per-run window time, latency, flash transaction statistics
└── total_results/<exp>/
    ├── summary.csv           # final results
    └── results.json          # final results plus all intermediate metrics
```

`summary.csv` has one row per (tier1_ratio, arch). The main columns are:

| Column | Meaning |
|---|---|
| `iteration_time_s` | Time of one training iteration, or of one inference request on one chip (one pipeline stage) |
| `normalized_to_hbm_only` | Iteration time relative to `hbm_only` |
| `computation_s`, `data_mig_s`, `gc_s`, `ftl_onchip_s`, `ftl_tiers_s` | Iteration time breakdown (GC and FTL columns only for `mqsim.breakdown_archs`; otherwise `data_mig_s` holds everything except computation) |
| `memory_cost_per_gb` | Cost per GB of Tier 1 + Tier 2 memory |
| `footprint_gb_per_chip` | Off-chip memory footprint of the workload on one chip |
| `inter_tier_migration_gb`, `promotion_gb`, `demotion_gb` | Data moved between tiers per iteration |
| `ftl_ops_migration` | FTL mapping updates caused by inter-tier migration (SSD pages per iteration) |
| `ftl_translations_migration` | LPN-to-PPN translations of the promotion reads (SSD pages per iteration) |
| `migrations_1` … `migrations_ge5` | Share of the migration volume by how often the same address migrates in one iteration |
| `promotions_copy`, `promotions_migrate`, `demotions`, `evictions_free` | Counts of each data movement type (simulated layers) |
| `dtm_prediction_accuracy_first_layer`, `dtm_prediction_accuracy` | Prediction accuracy of the DTM manager (`art_nouveau` only) |
| `steady_state_reached` | Whether the MQSim replays reached steady state |

## Directory layout

```
art_nouveau/
├── input_files/         # configuration files, plus topologies and traces generated at run time
├── output_files/        # simulation results
└── src/
    ├── atnv_sim/        # the simulator (Python)
    ├── scalesim/        # SCALE-Sim v2
    └── mqsim/           # MQSim (Art Nouveau extension: src/ssd/Atnv_Ext.{h,cpp})
```

The internal pipeline and the MQSim extensions are described in [src/atnv_sim/README.md](../src/atnv_sim/README.md).

## License

`src/scalesim` and `src/mqsim` are distributed under their own projects' licenses ([src/mqsim/LICENSE](../src/mqsim/LICENSE), [src/scalesim/README.md](../src/scalesim/README.md)).
