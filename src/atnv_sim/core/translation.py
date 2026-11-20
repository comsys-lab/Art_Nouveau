"""Address translation latency model (SIMULATOR_PLAN Q14).

Average translation latency per OS page access (values measured in Section 3.5 of the paper):
  Tier 1: 25 cycles (conventional IOMMU and NeuMMU)
  Tier 2: conventional IOMMU 201 cycles; NeuMMU + unified VA->PPN translation 29 cycles
Translation throughput is limited by the number of page table walkers (Table 1 IOMMU: assumed 16, NeuMMU: 128).
The translation time of an op = (pages x cycles) / PTWs / clock; it proceeds in parallel with compute and data
transfer, so only the part exceeding them is exposed (T_i = max(C, M1, M2, X)).
"""


def translation_time(exp, unit, t1_bytes, t2_bytes):
    tr = exp.system["translation"][unit]
    page = exp.memory.get("os_page_kb", 4) * 1024
    cycles = (t1_bytes / page) * tr["tier1_cycles"] + (t2_bytes / page) * tr["tier2_cycles"]
    return cycles / tr["ptws"] / exp.clock_hz()
