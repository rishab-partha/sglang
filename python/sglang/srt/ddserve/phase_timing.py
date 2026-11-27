"""Per-phase busy-time counters for a scheduler process (enabled by DDSERVE_PHASE_TIMING=<dir>).

Every batch the scheduler loop runs is timed from launch to the end of result processing (dLLM and phase
servers run without the overlap scheduler, so batches do not overlap and the time is the batch's span on
the GPU plus its CPU bookkeeping). The time is attributed to a phase:

  prompt   causal prefill of a prompt              (no output tokens yet; on a phase server: ddserve_kind)
  refresh  causal re-encode of committed blocks    (has output tokens;   on a phase server: ddserve_kind)
  warm     prompt sent only to fill a refresh server's prefix cache (D3)
  denoise  DLLM_EXTEND batch (block denoising)
  other    anything else (e.g. AR decode)

A mixed prefill batch is split across phases by extend tokens. Cumulative counters are appended to
<dir>/<DDSERVE_NAME or "sglang">_dp<rank>_<pid>.jsonl every 2 s together with the wall clock, so busy time in
any window (one benchmark rate) is the difference of two lines; idle = window - busy. A denoise server also
records how long its requests waited on remote prompt / refresh jobs (remote_s, summed over requests).
"""

import json
import os
import time
from collections import defaultdict

DIR = os.environ.get("DDSERVE_PHASE_TIMING")
DUMP_EVERY_S = 2.0


def enabled() -> bool:
    return bool(DIR)


class PhaseTimer:
    def __init__(self, dp_rank=None):
        os.makedirs(DIR, exist_ok=True)
        name = os.environ.get("DDSERVE_NAME") or "sglang"
        self.path = os.path.join(DIR, f"{name}_dp{dp_rank or 0}_{os.getpid()}.jsonl")
        self.role = os.environ.get("DDSERVE_ROLE") or "colocated"
        self.busy = defaultdict(float)
        self.batches = defaultdict(int)
        self.tokens = defaultdict(int)
        self.last_dump = 0.0
        self.remote = None  # RemotePhases of a denoise server, for its remote wait stats

    def _kind(self, req):
        if self.role == "phase":
            cp = req.sampling_params.custom_params or {}
            return cp.get("ddserve_kind", "warm")
        return "prompt" if len(req.output_ids) == 0 else "refresh"

    @staticmethod
    def _extend_tokens(req):
        try:
            return max(1, req.extend_end - req.prefix_len)
        except Exception:  # noqa: BLE001  (AR requests have no extend_end)
            try:
                return max(1, len(req.fill_ids) - req.prefix_len)
            except Exception:  # noqa: BLE001
                return 1

    def record(self, batch, seconds):
        mode = batch.forward_mode
        if mode.is_dllm_extend():
            self.busy["denoise"] += seconds
            self.batches["denoise"] += 1
            self.tokens["denoise"] += len(batch.reqs)
        elif mode.is_extend_or_draft_extend_or_mixed():
            split = defaultdict(int)
            for req in batch.reqs:
                split[self._kind(req)] += self._extend_tokens(req)
            total = sum(split.values()) or 1
            for kind, ntok in split.items():
                self.busy[kind] += seconds * ntok / total
                self.batches[kind] += 1
                self.tokens[kind] += ntok
        else:
            self.busy["other"] += seconds
            self.batches["other"] += 1
        self.tick()

    def tick(self):
        now = time.time()
        if now - self.last_dump < DUMP_EVERY_S:
            return
        self.last_dump = now
        rec = {"t": now, "role": self.role, "busy_s": dict(self.busy), "batches": dict(self.batches),
               "tokens": dict(self.tokens)}
        if self.remote is not None:
            rec["remote"] = dict(self.remote.stats)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
