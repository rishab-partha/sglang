"""Hybrid role: split GPU time between prompt passes (own prompts + peers' prompt jobs) and own denoise steps.

The stock dLLM scheduler runs a prefill pass whenever any prefill request is waiting. On a hybrid, peers' prompt
jobs arrive continuously, so the hybrid's own admitted requests would never get a denoise step: they starve, keep
their KV and eventually fill the pool (D10, 2026-11-27). This tracker keeps a decaying wall-time share of each kind
and tells the scheduler to run a prompt pass only while the prompt share is below DDSERVE_HYBRID_PREFILL_SHARE.
"""

import math
import os
import time

PREFILL_SHARE = float(os.environ.get("DDSERVE_HYBRID_PREFILL_SHARE", "0.5"))
HALF_LIFE_S = float(os.environ.get("DDSERVE_HYBRID_SHARE_HALF_LIFE_S", "2.0"))
MAX_CHARGE_S = 1.0  # idle gaps between passes are not charged beyond this (arbitrary cap)


class HybridShare:
    def __init__(self, target: float = PREFILL_SHARE, half_life_s: float = HALF_LIFE_S, clock=time.perf_counter):
        self.target = target
        self.half_life_s = half_life_s
        self.clock = clock
        self.spent = {"prefill": 0.0, "decode": 0.0}
        self.last_kind = None
        self.last_t = None

    def prefill_turn(self) -> bool:
        """True if a prompt pass should run now while own denoise work is also waiting."""
        total = self.spent["prefill"] + self.spent["decode"]
        return total <= 0.0 or self.spent["prefill"] / total < self.target

    def start(self, kind: str) -> None:
        """Record that a pass of `kind` ('prefill' or 'decode') was just formed; charge the previous pass's time."""
        now = self.clock()
        if self.last_t is not None:
            dt = min(now - self.last_t, MAX_CHARGE_S)
            decay = math.pow(0.5, dt / self.half_life_s)
            for k in self.spent:
                self.spent[k] *= decay
            self.spent[self.last_kind] += dt
        self.last_kind, self.last_t = kind, now
