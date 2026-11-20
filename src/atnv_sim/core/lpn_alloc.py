"""Tier 2 physical address (= SSD LPN) allocators.

The LPN unit is the Tier 2 allocation unit (16 KB = one flash page, see SIMULATOR_PLAN Q18).
  * RandomAllocator    : host page frame allocator of an aged system -> (nearly) random PAs (Default)
  * ContiguousAllocator: free-range list, first-fit contiguous ranges
"""
import numpy as np


class RandomAllocator:
    def __init__(self, start, end, seed=1):
        rng = np.random.default_rng(seed)
        self.pool = rng.permutation(np.arange(start, end, dtype=np.int64))
        self.top = len(self.pool)  # pool[:top] are free

    def alloc(self, n):
        if n > self.top:
            raise RuntimeError("Tier 2 LPN space exhausted")
        out = self.pool[self.top - n:self.top][::-1].tolist()
        self.top -= n
        return out

    def free(self, units):
        for u in units:
            if self.top < len(self.pool):
                self.pool[self.top] = u
                self.top += 1


class ContiguousAllocator:
    def __init__(self, start, end):
        self.free_ranges = [[start, end]]  # sorted, non-overlapping [s, e)

    def alloc(self, n):
        for r in self.free_ranges:
            if r[1] - r[0] >= n:
                s = r[0]
                r[0] += n
                if r[0] == r[1]:
                    self.free_ranges.remove(r)
                return list(range(s, s + n))
        # fall back to the largest pieces (should be rare)
        out = []
        while len(out) < n and self.free_ranges:
            r = max(self.free_ranges, key=lambda x: x[1] - x[0])
            take = min(n - len(out), r[1] - r[0])
            out.extend(range(r[0], r[0] + take))
            r[0] += take
            if r[0] == r[1]:
                self.free_ranges.remove(r)
        if len(out) < n:
            raise RuntimeError("Tier 2 LPN space exhausted")
        return out

    def alloc_range(self, n):
        units = self.alloc(n)
        return units

    def free(self, units):
        if not units:
            return
        units = sorted(units)
        s = units[0]
        prev = s
        for u in units[1:] + [None]:
            if u is not None and u == prev + 1:
                prev = u
                continue
            self._insert(s, prev + 1)
            if u is not None:
                s = prev = u

    def _insert(self, s, e):
        fr = self.free_ranges
        fr.append([s, e])
        fr.sort()
        merged = [fr[0]]
        for r in fr[1:]:
            if r[0] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], r[1])
            else:
                merged.append(r)
        self.free_ranges = merged


def ranges_of(units):
    """Group a list of units into (start, count) runs of consecutive units (order preserved)."""
    out = []
    for u in units:
        if out and u == out[-1][0] + out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([u, 1])
    return [(s, c) for s, c in out]
