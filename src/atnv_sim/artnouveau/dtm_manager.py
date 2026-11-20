"""DTM manager (Section 3.3): Algorithm 1 (workload tracking), 2 (promotion), 3 (demotion).

Training (Algorithm 1): the number of layers L and SDP attentions per layer S are known. The manager counts SDP
attention and FFN operations (3 FFN-class ops per layer: output projection, FF1, FF2; forward and backward) and
predicts, for every data item (tensor), the counter values of its last use (Predict_Last_Ops). Check_Reusability
marks a tensor reusable while the current counters do not exceed its predicted last use. A tensor's lifetime ends
when it is overwritten (e.g., ZeRO-3 weights are re-gathered for backward), so the prediction is per lifetime.

Algorithm 2 (promotion): a tensor in the misprediction list gets the opposite decision; reusable and copy-eligible
(immutable after production: stashed activations, gathered weights) -> copy (store the original mapping in the DTM
table), otherwise migrate (remember it in the promotion list).
Algorithm 3 (demotion):
  reusable & DTM miss -> demote (write + mapping update); misprediction if it was migrated at promotion
  reusable & DTM hit  -> remove the DTM entry, evict (no write, no mapping update)
  not reusable        -> evict; misprediction if it was copied (DTM hit)
"""


class DTMManager:
    def __init__(self, window, aspace, dtm_table):
        self.window = window
        self.aspace = aspace
        self.dtm = dtm_table
        self.L = window.layers_simulated
        self.S = window.heads_per_chip
        self.misprediction_list = set()
        self.promotion_list = set()
        self.sdp = 0
        self.ffn = 0
        self.decisions = 0
        self.mispredictions = 0
        self.mispredictions_by_replica = [0, 0, 0]
        self.copy = 0
        self._predict_last_ops()

    # ---------------- Algorithm 1 ----------------
    def _counters_per_op(self):
        sdp = ffn = 0
        out = []
        for op in self.window.ops:
            if op.op_class == "SDP":
                sdp += op.count
            elif op.op_class == "FFN":
                ffn += 1
            out.append((sdp, ffn))
        return out

    def _predict_last_ops(self):
        """Predict_Last_Ops: counter values at the last use of every lifetime of every tensor."""
        self.op_counters = self._counters_per_op()
        self.lifetimes = {}  # tensor -> list of (first op, last op, last_SDP, last_FFN)
        cur = {}
        for i, op in enumerate(self.window.ops):
            for o in op.operands:
                t = o.tensor
                if o.full_write and t in cur:
                    self.lifetimes.setdefault(t, []).append(cur.pop(t))
                if t not in cur:
                    cur[t] = [i, i]
                cur[t][1] = i
        for t, (s, e) in cur.items():
            self.lifetimes.setdefault(t, []).append([s, e])
        for t, lts in self.lifetimes.items():
            self.lifetimes[t] = [(s, e) + self.op_counters[e] for (s, e) in lts]

    def begin_replica(self, copy):
        self.copy = copy
        self.sdp = self.ffn = 0
        self.promotion_list = set()

    def track(self, op):
        """Track_Workload_Progress: count SDP / FFN operations."""
        if op is None:
            return
        if op.op_class == "SDP":
            self.sdp += op.count
        elif op.op_class == "FFN":
            self.ffn += 1
        self.cur_op = getattr(self, "cur_op", -1) + 1

    def set_op(self, i):
        self.cur_op = i

    def is_reusable(self, tensor):
        """Check_Reusability for the lifetime of `tensor` that contains the current op."""
        for (s, e, last_sdp, last_ffn) in self.lifetimes.get(tensor, []):
            if s <= self.cur_op <= e:
                return not (self.sdp > last_sdp or self.ffn > last_ffn)
        return False

    # ---------------- Algorithm 2 ----------------
    def promotion(self, block):
        info = self.aspace.blocks[block]
        reusable = self.is_reusable(info.tensor)
        if info.tensor in self.misprediction_list:
            reusable = not reusable
        self.decisions += 1
        # Copy_Eligible (Algorithm 1): only data that stays immutable after it is produced (stashed activations,
        # gathered weights) keeps a valid Tier 2 copy; mutable buffers (gradient flow) are always migrated
        copy_eligible = info.kind in ("act", "weight")
        if reusable and copy_eligible:
            t = self.aspace.tensors[info.tensor]
            self.dtm.store(block, self.aspace.block_va(block), info.nbytes)
            return "copy"
        self.promotion_list.add(info.tensor)
        return "migrate"

    # ---------------- Algorithm 3 ----------------
    def demotion(self, block, t2_valid):
        info = self.aspace.blocks[block]
        reusable = self.is_reusable(info.tensor)
        self.decisions += 1
        if reusable:
            if not self.dtm.hit(block):
                if info.tensor in self.promotion_list:
                    self._mispredicted(info.tensor)
                return "demote"
            self.dtm.remove(block)
            return "evict"
        if self.dtm.hit(block):
            self._mispredicted(info.tensor)
            self.dtm.remove(block)
        return "evict"

    def _mispredicted(self, tensor):
        self.misprediction_list.add(tensor)
        self.mispredictions += 1
        self.mispredictions_by_replica[self.copy] += 1

    def stats(self):
        return {"dtm_decisions": self.decisions, "dtm_mispredictions": self.mispredictions,
                "dtm_mispredictions_warmup": self.mispredictions_by_replica[0],
                "dtm_mispredictions_steady": self.mispredictions_by_replica[1],
                "dtm_prediction_accuracy": 1 - self.mispredictions / max(self.decisions, 1),
                "misprediction_list_size": len(self.misprediction_list)}
