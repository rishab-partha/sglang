"""Scheduler load published for the router's `load` policy (enabled by DDSERVE_LOAD_REPORT=1).

The router only sees the user requests it sent; a P|C|C hybrid server also runs prompt jobs for the denoise servers,
which the router cannot see. Each dLLM scheduler therefore writes, at most every REPORT_EVERY_S, a tiny JSON file
<DDSERVE_IPC_DIR>/<DDSERVE_NAME>.load: {"t", "waiting_prefill_tokens", "waiting_prefill_reqs", "active_reqs"}.
waiting_prefill_* counts prompts not yet prefilled (incl. remote prompt jobs on a hybrid); active_reqs counts
requests the dLLM manager holds. Written via a temp file + os.replace, so readers never see a partial file.
"""

import json
import os
import time

ENABLED = os.environ.get("DDSERVE_LOAD_REPORT") == "1"
REPORT_EVERY_S = 0.05  # Arbitrary; well under a denoise block's ~0.3-1 s.
_last = [0.0]


def report(scheduler) -> None:
    now = time.time()
    if now - _last[0] < REPORT_EVERY_S:
        return
    _last[0] = now
    from sglang.srt.dllm.mixin.req import DllmReqPhase

    mgr = scheduler.dllm_manager
    pending = [r for r in scheduler.waiting_queue] + [
        r for r in mgr.waiting_queue if r.dllm_phase in (None, DllmReqPhase.INCOMING_PREFILL)
    ]
    rec = {"t": now, "waiting_prefill_tokens": sum(len(r.origin_input_ids) for r in pending),
           "waiting_prefill_reqs": len(pending), "active_reqs": len(mgr.waiting_queue)}
    path = os.path.join(os.environ["DDSERVE_IPC_DIR"], f"{os.environ['DDSERVE_NAME']}.load")
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(path + ".tmp", path)
