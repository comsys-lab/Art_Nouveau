"""DTM table (Section 3.3, Fig. 9): (VA, LPN, PPN) of copied data, one entry per OS page, sorted by VA.

The PPN itself is managed inside MQSim; here an entry keeps the page VA and its Tier 2 LPN. Each entry is three
64-bit values (24 B). The table lives in Tier 1 next to the page table.
"""
import bisect

ENTRY_BYTES = 24


class DTMTable:
    def __init__(self, os_page_bytes):
        self.os_page = os_page_bytes
        self.blocks = {}          # block id -> list of page VAs (sorted)
        self.n_entries = 0
        self.max_entries = 0
        self.stores = 0
        self.removes = 0
        self._sorted_va = []      # global VA index (kept sorted, used for lookups)

    def hit(self, block):
        return block in self.blocks

    def store(self, block, va_base, nbytes):
        if block in self.blocks:
            return
        vas = list(range(va_base, va_base + nbytes, self.os_page))
        self.blocks[block] = vas
        self.n_entries += len(vas)
        self.max_entries = max(self.max_entries, self.n_entries)
        self.stores += 1
        bisect.insort(self._sorted_va, va_base)

    def remove(self, block):
        vas = self.blocks.pop(block, None)
        if vas is None:
            return False
        self.n_entries -= len(vas)
        self.removes += 1
        i = bisect.bisect_left(self._sorted_va, vas[0])
        if i < len(self._sorted_va) and self._sorted_va[i] == vas[0]:
            self._sorted_va.pop(i)
        return True

    def stats(self):
        return {"dtm_max_entries": self.max_entries, "dtm_max_bytes": self.max_entries * ENTRY_BYTES,
                "dtm_stores": self.stores, "dtm_removes": self.removes}
