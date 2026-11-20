"""Data placement policy interface (Tier 1 <-> Tier 2).

A placement policy consumes the block-level access sequence and produces
  * Tier 1 traffic per op, and
  * Tier 2 events (promotion reads, demotion writes, direct reads/writes, trims) with the op index at which
    they are issued (proactive migrations are issued ahead of the access).
New policies (e.g., DeepTM, LRU) can be added by subclassing PlacementPolicy.
"""
from dataclasses import dataclass


@dataclass
class T2Event:
    copy: int          # window replica (0: warm-up / first window, 1: steady state)
    op: int            # op index (within the window) at which the event is issued
    kind: str          # read | write | trim
    block: int
    nbytes: float      # bytes transferred (0 for trim)
    cause: str         # promotion | demotion | direct | release
    hot: bool
    access_op: int     # op index of the access that caused the event


class PlacementPolicy:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, per_op_accesses, blocks, capacity_bytes, initial_location):
        """Returns (t1_bytes per op [copy1], list of T2Event, stats dict)."""
        raise NotImplementedError
