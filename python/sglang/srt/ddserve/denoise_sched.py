"""Step-aware denoise scheduling (enabled by DDSERVE_DENOISE_POLICY=srpt).

FDFO block diffusion runs one denoising step per scheduling pass for every request whose block is still open;
a block needs 1-32 steps (mean 7-24 depending on the workload, CV 0.3-1.0) and a request a few to tens of
blocks. Each pass this policy advances only the DDSERVE_DENOISE_CAP requests with the least predicted remaining
denoise steps (shortest-remaining-processing-time), so short requests are not stuck behind long ones:

  per-block steps  s = mean steps of the request's own resolved blocks, else the server's running mean
  blocks left      b = clamp(server's running mean blocks per request - resolved, 1, max_new_tokens budget)
  remaining steps  R = max(1, s - steps already spent on the open block) + (b - 1) * s
  first block      R = max(1, s - steps spent)  (only the open block counts, so TTFT is not penalised)
  score            R - DDSERVE_DENOISE_AGING * passes skipped   (aging: nothing starves)
  bound            DDSERVE_DENOISE_MAX_SKIP > 0: anything skipped that many passes in a row runs every pass
                   until its open block resolves (sticky)

A request left out of a pass keeps its partial block, exactly as when the staging budget truncates a batch.
"""

import logging
import os
import time

logger = logging.getLogger(__name__)

POLICY = os.environ.get("DDSERVE_DENOISE_POLICY") or None
CAP = int(os.environ.get("DDSERVE_DENOISE_CAP", "32"))
AGING = float(os.environ.get("DDSERVE_DENOISE_AGING", "1.0"))
# Sticky starvation bound (0 = off): a request left out of MAX_SKIP passes during its open block (counted per
# block, not consecutively) becomes sticky and runs in every pass until that block resolves. A block needing s
# steps then takes at most MAX_SKIP + s passes, independent of the SRPT scores -- as long as at most CAP
# requests are sticky at once; beyond that the sticky ones share the cap (logged as sticky overflow).
MAX_SKIP = int(os.environ.get("DDSERVE_DENOISE_MAX_SKIP", "0"))
EMA = 0.02  # Arbitrary smoothing of the server-wide means.


class DenoiseScheduler:
    def __init__(self, block_size: int):
        self.block = block_size
        self.mean_steps = 15.0  # Overwritten within a few blocks; picked from the middle of the measured range.
        self.mean_blocks = 8.0
        self.passes = 0
        self.overflow_passes = 0  # passes with more than CAP sticky requests (the bound no longer holds)
        self._last_log = time.time()

    def observe_block(self, req, steps: int) -> None:
        req.dllm_block_hist.append(steps)
        req.dllm_sticky = False
        req.dllm_block_skipped = 0
        self.mean_steps += EMA * (steps - self.mean_steps)

    def observe_finish(self, req) -> None:
        self.mean_blocks += EMA * (len(req.dllm_block_hist) - self.mean_blocks)

    def remaining_steps(self, req) -> float:
        hist = req.dllm_block_hist
        per_block = sum(hist) / len(hist) if hist else self.mean_steps
        open_block = max(1.0, per_block - req.dllm_block_steps)
        if not req.output_ids:
            return open_block
        budget = max(1, -(-(req.sampling_params.max_new_tokens - len(req.output_ids)) // self.block))
        blocks_left = min(budget, max(1.0, self.mean_blocks - len(hist)))
        return open_block + (blocks_left - 1) * per_block

    def select(self, reqs):
        if len(reqs) <= CAP:
            for r in reqs:
                r.dllm_skipped = 0
            return reqs
        if MAX_SKIP:
            for r in reqs:
                if r.dllm_block_skipped >= MAX_SKIP:
                    r.dllm_sticky = True
            sticky = sorted((r for r in reqs if r.dllm_sticky), key=lambda r: -r.dllm_block_skipped)
            self.passes += 1
            if len(sticky) > CAP:
                self.overflow_passes += 1
            if time.time() - self._last_log > 60 and self.overflow_passes:
                logger.info(f"ddserve srpt: sticky overflow in {self.overflow_passes}/{self.passes} capped passes")
                self._last_log = time.time()
            starved = sticky[:CAP]
        else:
            starved = []
        taken = set(map(id, starved))
        ranked = sorted((r for r in reqs if id(r) not in taken),
                        key=lambda r: self.remaining_steps(r) - AGING * r.dllm_skipped)
        chosen = starved + ranked[: CAP - len(starved)]
        rest = ranked[CAP - len(starved):]
        for r in chosen:
            r.dllm_skipped = 0
        for r in rest:
            r.dllm_skipped += 1
            r.dllm_block_skipped += 1
        return chosen
