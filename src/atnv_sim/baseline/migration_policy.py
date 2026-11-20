"""Section 2 baseline: conventional flash-based tiered memory.

Every promotion migrates the data (Tier 2 read, then the Tier 2 copy is invalidated -> mapping update) and every
eviction of data that is still needed demotes it (Tier 2 write -> mapping update).
"""
from ..core.t2_policy_base import MigrationPolicy


class BaselineMigrationPolicy(MigrationPolicy):
    name = "baseline"

    def promote_mode(self, block, g):
        return "migrate"

    def evict_mode(self, block, g, t2_valid, truly_reusable):
        if t2_valid:
            return "evict"
        return "demote" if truly_reusable else "evict"
