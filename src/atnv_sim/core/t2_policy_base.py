"""Migration policy interface (promotion: copy vs migrate, demotion: evict vs demote).

The data placement policy (core/placement) decides WHEN a block moves between the tiers; the migration policy
decides HOW. The baseline (Section 2) and Art Nouveau (Section 3) only differ in this policy.

  promote_mode(block, g) -> "migrate": Tier 2 read + invalidation of the Tier 2 copy (mapping update)
                            "copy"   : Tier 2 read only; the Tier 2 copy and its FTL mapping are kept
  evict_mode(block, g, t2_valid, reusable) -> "evict" : drop from Tier 1 without Tier 2 traffic
                                              "demote": Tier 2 write (+ mapping update)
MQSim trace flags (src/mqsim/src/ssd/Atnv_Ext.h)
"""
FLAG_UNIFIED_READ = 0x1   # read with unified address translation (PPN known, FTL lookup bypassed)
FLAG_MIGRATION = 0x4      # request caused by inter-tier data migration


class MigrationPolicy:
    name = "base"

    def __init__(self, exp, window, aspace, accesses=None):
        self.exp = exp
        self.window = window
        self.aspace = aspace
        self.copy = 0

    def begin_replica(self, copy):
        self.copy = copy

    def on_op(self, op_index, op):
        """Called before the accesses of every op (workload progress tracking)."""

    def promote_mode(self, block, g):
        return "migrate"

    def evict_mode(self, block, g, t2_valid, truly_reusable):
        if t2_valid:
            return "evict"
        return "demote" if truly_reusable else "evict"

    def direct_read_issue_op(self, op_index, op):
        """Op at whose start a direct Tier 2 read needed by `op` is issued (default: the op itself)."""
        return op_index

    def on_t1_write(self, block):
        """A block resident in Tier 1 is modified: a retained Tier 2 copy becomes stale."""

    def on_drop(self, block):
        """The block is dropped (dead) or its Tier 2 copy invalidated."""

    def stats(self):
        return {}
