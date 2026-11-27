"""DTM manager (Section 3.3): Algorithm 1 (workload tracking), 2 (promotion), 3 (demotion).

Algorithm 1 (training). The manager knows the computational graph (number of layers L, SDP attentions per layer S)
and tracks the workload progress by counting the executed SDP attention and FFN-class operations (3 per layer and
pass: output projection, FF1, FF2). Predict_Last_Ops gives the last operation that uses every data item. For data
kept from the forward to the backward pass this is the mirrored operation of the backward pass,
    last_SDP = L * S * 2 - (idx_L * S + idx_SDP)        last_FFN = L * 3 * 2 - (idx_L * 3 + idx_FFN)
(`closed_form_last_op`); in general (activation recomputation, transient buffers) it is the last operation of the
graph that reads the current generation of the data. Check_Reusability: a data item is reusable while the progress
has not reached its predicted last operation.
  * promotion: evaluated for the progress after the operation the promotion serves ("is the data used again after
    this access?")
  * demotion: evaluated for the operations completed so far.
After its last operation the data is dead (activations are regenerated; weights are overwritten by the optimizer
update that follows their weight-gradient GEMM).

Algorithm 2 (promotion): a data ID in the misprediction list gets the opposite decision; reusable and copy-eligible
(immutable after production: activations, weights) -> copy (store the original mapping in the DTM table),
otherwise migrate (remember it in the promotion list).
Algorithm 3 (demotion):
  reusable & DTM miss -> demote (write + mapping update); misprediction if it was migrated at promotion
  reusable & DTM hit  -> remove the DTM entry, evict (no write, no mapping update)
  not reusable        -> evict; misprediction if it was copied (DTM hit)
The data ID of the misprediction list is structural (tensor role, head, pass of the promotion) and does not include
the layer: layers have the same structure, so a misprediction observed in one layer corrects the following layers.

Algorithm 1 (inference, Track_Inference_State). The serving runtime provides the state instead of a prediction:
  MODEL_PARAMETER : reusable and copy-eligible (the parameters are reused by every step and every request).
  KV_UPDATE       : a KV block is reusable while it is live, i.e., until the last decode step of the request that
                    reads it; it is copy-eligible once it is immutable (no later step writes into it: full blocks
                    of a paged KV cache; with an in-place updated KV cache no block is immutable before the end).
  KV_RELEASE      : after the final decode step the KV cache is not reusable; its DTM entries are dropped and the
                    Tier 2 copies are invalidated when the next request overwrites the blocks.
  MOE_ROUTING     : the experts selected for a step are known right before the expert computation only, so the
                    parameters of the routed experts are migrated instead of copied (Section 3.1). The workload
                    option `moe_expert_promotion: copy` treats them as MODEL_PARAMETER instead.
In the simulator the runtime state is read from the operator graph of the request: the live range of a block is
the generation logic used for training, and `last_write` gives the step after which a KV block is immutable.
"""
import bisect


class DTMManager:
    def __init__(self, window, aspace, dtm_table, accesses, expert_copy=False):
        self.expert_copy = expert_copy     # inference: treat routed MoE experts like the other parameters
        self.window = window
        self.aspace = aspace
        self.dtm = dtm_table
        self.L = window.layers_simulated
        self.S = window.heads
        self.misprediction_list = set()
        self.promotion_list = set()
        self.promotion_id = {}             # block -> data ID used by its latest promotion decision
        self.decisions = [0, 0, 0]
        self.mispredictions = [0, 0, 0]
        self.first_layer = [0, 0]          # decisions / mispredictions of the first layer of the first iteration
        self.copy = 0
        self.cur_op = 0
        self._predict_last_ops(accesses)

    # ---------------- Algorithm 1 ----------------
    def _predict_last_ops(self, accesses):
        """Predict_Last_Ops from the computational graph: for every block, the first op of each generation of its
        data and the last op that reads that generation. A generation starts when the data is regenerated
        (overwritten activations, weights rewritten by the optimizer update). Data that enters the window from
        the previous one (weights, gradient accumulators) is used again by the next window, so the generation
        that is live at the end of the window never expires within the window."""
        self.gen_start = {}
        self.gen_last = {}
        self.last_write = {}               # block -> last op of the window that writes into it
        carried = set()
        blocks = self.aspace.blocks
        for i, acc in enumerate(accesses):
            for a in acc:
                if a.rw == "w":
                    self.last_write[a.block] = i
                st = self.gen_start.get(a.block)
                if st is None:
                    self.gen_start[a.block] = [i]
                    self.gen_last[a.block] = [i]
                    if a.rw == "r":
                        carried.add(a.block)
                elif a.rw == "w" and st[-1] != i and (a.full_write or blocks[a.block].kind == "weight"):
                    st.append(i)
                    self.gen_last[a.block].append(i)
                elif a.rw == "r":
                    self.gen_last[a.block][-1] = i
        for b in carried:
            self.gen_last[b][-1] = float("inf")
        # Track_Workload_Progress counters after every op (reported; the mirrored closed form is expressed in them)
        sdp = ffn = 0
        self.counters = []
        for op in self.window.ops:
            sdp += op.op_class == "SDP"
            ffn += op.op_class == "FFN"
            self.counters.append((sdp, ffn))

    def last_op(self, block):
        """Last op that reads the generation of the block's data that is live at the current op. Data of the
        previous iteration (resident weights before their first use) lives until its last use of this iteration."""
        st = self.gen_start.get(block)
        if not st:
            return -1
        k = bisect.bisect_right(st, self.cur_op) - 1
        return self.gen_last[block][max(k, 0)]

    def closed_form_last_op(self, info):
        """Algorithm 1, Predict_Last_Ops: (counter kind, last counter value) of data kept until the backward pass."""
        if info.track is None or info.layer < 0:
            return None
        kind, idx = info.track
        if kind == "sdp":
            return 0, self.L * self.S * 2 - (info.layer * self.S + idx)
        return 1, self.L * 3 * 2 - (info.layer * 3 + idx)

    def set_op(self, i):
        self.cur_op = i

    def is_reusable(self, block, at_promotion):
        last = self.last_op(block)
        return last > self.cur_op if at_promotion else last >= self.cur_op

    def _data_id(self, info):
        return (info.base, info.unit, self.window.ops[self.cur_op].phase)

    def begin_replica(self, copy):
        self.copy = copy
        self.promotion_list = set()

    def _count(self, mispredicted=False):
        self.decisions[self.copy] += 0 if mispredicted else 1
        self.mispredictions[self.copy] += 1 if mispredicted else 0
        if self.copy == 0 and self.window.ops[self.cur_op].layer == 0:
            self.first_layer[1 if mispredicted else 0] += 1

    # ---------------- Algorithm 2 ----------------
    def promotion(self, block):
        info = self.aspace.blocks[block]
        reusable = self.is_reusable(block, True)
        self.promotion_id[block] = self._data_id(info)
        # inference: Is_Reusable is the state reported by the runtime, not a prediction, so there is nothing to
        # correct (mispredictions, e.g., a copied KV block that stays in Tier 1 until its release, are only counted)
        if self.window.mode != "inference" and self.promotion_id[block] in self.misprediction_list:
            reusable = not reusable
        self._count()
        eligible = self.copy_eligible(block, info)
        if reusable and eligible:
            self.dtm.store(block, self.aspace.block_va(block), info.nbytes)
            return "copy"
        if eligible:
            self.promotion_list.add(block)   # migration chosen by the prediction (checked at demotion)
        return "migrate"

    def copy_eligible(self, block, info):
        """Copy_Eligible: only data that stays immutable after it is produced keeps a valid Tier 2 copy.
        training : activations and weights. inference: model parameters; KV blocks that are live and immutable;
        the parameters of routed MoE experts are not (their reuse depends on run-time routing)."""
        if info.kind == "kv":
            return self.cur_op > self.last_write.get(block, -1)
        if info.kind == "expert":
            return self.expert_copy
        return info.kind in ("act", "weight")

    # ---------------- Algorithm 3 ----------------
    def demotion(self, block, t2_valid):
        reusable = self.is_reusable(block, False)
        self._count()
        if reusable:
            if not self.dtm.hit(block):
                if block in self.promotion_list:
                    self.promotion_list.discard(block)
                    self._mispredicted(block)
                return "demote"
            self.dtm.remove(block)
            return "evict"
        if self.dtm.hit(block):
            self._mispredicted(block)
            self.dtm.remove(block)
        return "evict"

    def _mispredicted(self, block):
        # the ID is the one of the promotion decision that turned out to be wrong
        self.misprediction_list.add(self.promotion_id.get(block, self._data_id(self.aspace.blocks[block])))
        self._count(True)

    def stats(self):
        def acc(d, m):
            return 1 - m / max(d, 1)
        return {"dtm_decisions": sum(self.decisions), "dtm_mispredictions": sum(self.mispredictions),
                "dtm_mispredictions_first_iteration": self.mispredictions[0],
                "dtm_mispredictions_steady": self.mispredictions[1],
                "dtm_prediction_accuracy_first_layer": acc(self.first_layer[0], self.first_layer[1]),
                "dtm_prediction_accuracy_first_iteration": acc(self.decisions[0], self.mispredictions[0]),
                "dtm_prediction_accuracy": acc(self.decisions[1], self.mispredictions[1]),
                "misprediction_list_size": len(self.misprediction_list)}
