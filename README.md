# Art Nouveau

## About

Art Nouveau is a flash-based heterogeneous memory system for transformer-based DNN workloads. Art Nouveau integrates a flash-based memory architecture with a new page migration technique and a unified address translation scheme. Tier 1 consists of HBM DRAM, and Tier 2 with flash memory provides cost-effective storage for less frequently accessed data.

Both training and inference workloads repeatedly access the same data with long reuse intervals. Limited capacity in Tier 1 incurs frequent promotion and demotion of the same data across memory tiers. This movement triggers repeated Flash Translation Layer (FTL) updates, which increase memory access latency and overall execution time. Art Nouveau reduces the frequency of page migrations and the impact of FTL operations through two core concepts:

- **Workload-aware prediction of data reuse.** The DTM manager determines the optimal data handling strategy based on data type and workload progress. During a promotion, it determines whether to promote or copy data. During a demotion, it decides whether to demote or evict data based on DTM table hits or misses and the workload stage.
- **Storage of reusable FTL mappings.** The Data Transfer Mode (DTM) table stores critical mappings for copied data, reducing redundant FTL operations at runtime.

## Art Nouveau Overview
The figure below shows an overview of Art Nouveau.

<p align="center">
    <img src="docs/art_nouveau_overview.png" width="800"/>
</p>

## Requirements

- Python 3 (tested with 3.12), `numpy`, `pyyaml`
- A C++ compiler (g++) and `make` (to build MQSim)

```bash
pip install numpy pyyaml
pip install -r src/scalesim/requirements.txt
```

SCALE-Sim v2 and MQSim are included under `src/`, so they do not need to be installed separately.

## Input

Each experiment is set by YAML files in `input_files/atnv_config/`:

- `System Configuration` (`system/`): TPU v4-like accelerator (PE arrays, buffers), HBM bandwidth, number of SSDs, OS / SSD page size, and address translation latency.
- `Model Configuration` (`models/`): number of layers, hidden size, attention / K/V heads, FFN size and type, and mixture-of-experts settings.
- `Workload Configuration` (`workloads/`): training or inference, sequence length, batch size, parallelism, and techniques such as activation recomputation or a paged KV cache.
- `SSD Configuration` (`input_files/mqsim_config/`): MQSim device models.
- `Experiment Configuration` (`experiments/`): combines the files above and sets the Tier 1 capacity ratio, the architectures to compare, the data placement policy, and the memory cost per GB.

Bundled workloads:

| Model | Training | Inference |
|---|---|---|
| ViT-22B | `vit_train.yaml` | `vit_infer.yaml` |
| Chinchilla 70B | `chinchilla_train.yaml` | `chinchilla_infer.yaml` |
| GPT-3 175B | `gpt3_train.yaml` | `gpt3_infer.yaml` |
| PaLM 540B | `palm_train.yaml` | `palm_infer.yaml` |
| Llama 4 400B (MoE) | `llama4_train.yaml` | `llama4_infer.yaml` |

## Output

Results are written to `output_files/`:

```
output_files/
├── scalesim_results/<exp>/   # per-operator cycles and traffic
├── mqsim_results/<exp>/      # per-run time, latency, flash transaction statistics
└── total_results/<exp>/
    ├── summary.csv           # final results
    └── results.json          # final results plus all intermediate metrics
```

- `Execution Time`: time of one training iteration or one inference request, also normalized to the HBM-only system.
- `Time Breakdown`: computation, data migration, garbage collection (GC), and FTL overhead (on-chip translation and inter-tier migration).
- `Data Movement`: inter-tier migration volume (promotion / demotion) and how often the same address migrates.
- `FTL Operations`: FTL mapping updates and LPN-to-PPN translations caused by inter-tier migration.
- `Memory Cost`: off-chip memory footprint and cost per GB of Tier 1 + Tier 2.

## Quick Start

All commands run from `src/`.

```bash
cd src

# 1. Build MQSim (once)
cd mqsim && make -j16 && cd ..

# 2. Full experiments (Tier 1 = 12.5% of off-chip memory)
python3 -m atnv_sim.run run gpt3_train.yaml
python3 -m atnv_sim.run run gpt3_infer.yaml

# 3. Sweep the Tier 1 capacity ratio
python3 -m atnv_sim.run run gpt3_train.yaml --tier1 0.5 0.25 0.125 0.05 0.025
```

Compared architectures:

| arch | Description |
|---|---|
| `hbm_only` | All data in HBM (normalization baseline) |
| `baseline` | Data migration with unified address translation (Section 2) |
| `dp` | Data migration with on-demand migration and conventional address translation |
| `dpts` | Prior work (DPTS) |
| `art_nouveau` | Art Nouveau |
| `ideal` | Art Nouveau with zero FTL cost |