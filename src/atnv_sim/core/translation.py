"""Address translation latency model.

Average translation latency per OS page (Section 3.5 of the paper):
  Tier 1: 25 cycles (conventional IOMMU and the dedicated IOMMU)
  Tier 2: conventional translation (IOMMU page walk followed by the FTL lookup) 201 cycles,
          unified VA -> PPN translation 29 cycles
Translations are served by the page table walkers (PTWs) of the translation unit: 8 for the baseline IOMMU (the
IOMMU configuration evaluated by NeuMMU) and 128 for the dedicated IOMMU (NeuMMU). The translation of a transfer
proceeds in parallel with the transfer itself, so a transfer of n pages takes
    max(bytes / bandwidth, n x cycles / PTWs / clock).
The translation unit also bounds how far ahead inter-tier migration can be issued (`migration_lookahead_ops`,
a modeling assumption of this simulator): proactive migration translates the pages of several upcoming operators
in a burst. The conventional IOMMU with the conventional translation (DP) does not absorb this burst and issues
migration on demand (0 operators ahead); with the cheaper unified translation (Section 2 baseline) it is issued
one operator ahead; the dedicated IOMMU (128 PTWs, pending request merging) issues it as far ahead as the
prefetch buffer allows. The placement decisions, and so the number of FTL operations and the migrated data, are
the same for all of them.
Profiles (system YAML `translation`): iommu_conventional (DP), iommu (Section 2 baseline: IOMMU + unified
translation), neummu (DPTS, Art Nouveau, ideal).
"""


def profile(exp, unit):
    return exp.system["translation"][unit]


def pages(exp, nbytes):
    return nbytes / (exp.memory.get("os_page_kb", 4) * 1024)


def translation_time(exp, unit, t1_bytes, t2_bytes):
    tr = profile(exp, unit)
    cycles = pages(exp, t1_bytes) * tr["tier1_cycles"] + pages(exp, t2_bytes) * tr["tier2_cycles"]
    return cycles / tr["ptws"] / exp.clock_hz()


def migration_translation_time(exp, unit, nbytes):
    """Translation of an inter-tier transfer: every page is translated once in each tier."""
    tr = profile(exp, unit)
    return pages(exp, nbytes) * (tr["tier1_cycles"] + tr["tier2_cycles"]) / tr["ptws"] / exp.clock_hz()
