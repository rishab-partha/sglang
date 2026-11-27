"""Hybrid role: split GPU time between prompt passes (own prompts + peers' prompt jobs) and own denoise steps.

The stock dLLM scheduler runs a prefill pass whenever any prefill request is waiting. On a hybrid, peers' prompt
jobs arrive continuously, so the hybrid's own admitted requests can starve (D10, 2026-11-27). With
DDSERVE_HYBRID_PREFILL_SHARE set, this tracker keeps a decaying wall-time share of each kind and runs a prompt pass only
while the prompt share is below it. Unset (default) keeps stock prefill-first ordering: the perf model
(plots/ddserving_model/share.md) predicts any share lowers goodput, because the jobs serve the other GPUs' users.
"""

import math
import os
import time
from typing import Optional

PREFILL_SHARE = float(os.environ["DDSERVE_HYBRID_PREFILL_SHARE"]) if os.environ.get("DDSERVE_HYBRID_PREFILL_SHARE") else None
HALF_LIFE_S = float(os.environ.get("DDSERVE_HYBRID_SHARE_HALF_LIFE_S", "2.0"))
# Time between two pass formations is charged to the earlier pass, idle gaps included (capped; arbitrary), so the
# measured prompt share is biased upward after a prompt pass followed by idle.
MAX_CHARGE_S = 1.0


class HybridShare:
    def __init__(self, target: Optional[float] = PREFILL_SHARE, half_life_s: float = HALF_LIFE_S, clock=time.perf_counter):
        self.target = target
        self.half_life_s = half_life_s
        self.clock = clock
        self.spent = {"prefill": 0.0, "decode": 0.0}
        self.last_kind = None
        self.last_t = None

    def prefill_turn(self) -> bool:
        """True if a prompt pass should run now while own denoise work is also waiting."""
        if self.target is None:
            return True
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
