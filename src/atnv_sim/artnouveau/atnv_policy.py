"""Art Nouveau migration policy: copy / migrate on promotion, evict / demote on demotion (DTM manager)."""
from ..core.t2_policy_base import MigrationPolicy
from .dtm_manager import DTMManager
from .dtm_table import DTMTable


class ArtNouveauPolicy(MigrationPolicy):
    name = "art_nouveau"

    def __init__(self, exp, window, aspace):
        super().__init__(exp, window, aspace)
        self.dtm = DTMTable(int(exp.memory.get("os_page_kb", 4) * 1024))
        self.mgr = DTMManager(window, aspace, self.dtm)

    def begin_replica(self, copy):
        super().begin_replica(copy)
        self.mgr.begin_replica(copy)

    def on_op(self, op_index, op):
        self.mgr.set_op(op_index)
        if op is not None:
            if op.op_class == "SDP":
                self.mgr.sdp += op.count
            elif op.op_class == "FFN":
                self.mgr.ffn += 1

    def promote_mode(self, block, g):
        return self.mgr.promotion(block)

    def evict_mode(self, block, g, t2_valid, truly_reusable):
        return self.mgr.demotion(block, t2_valid)

    def on_t1_write(self, block):
        self.dtm.remove(block)

    def on_drop(self, block):
        self.dtm.remove(block)

    def stats(self):
        s = self.mgr.stats()
        s.update(self.dtm.stats())
        return s
