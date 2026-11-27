"""Per-stage timing of remote ddserve jobs (enabled by DDSERVE_JOB_TRACE=<dir>).

Every prompt / refresh job a denoise server sends to a phase server gets an id (custom_params ddserve_job).
Both sides append one JSON line per job to <dir>/<DDSERVE_NAME>_<pid>.jsonl, with wall-clock (time.time())
stamps, so the two files can be joined on the id (all servers run on one host, so the clocks agree):

  denoise side   t_dispatch  scheduler hands the job to the dispatcher
                 t_send      worker thread starts the HTTP POST
                 t_resp      HTTP response parsed (seed known)
                 t_pickup    denoise scheduler collects the result at its next pass
  phase side     t_queue     request enters the phase scheduler's waiting queue
                 t_fwd       its prefill batch is launched
                 t_push0     forward done (result synced), KV copy starts
                 t_push1     KV copy into the peer pool done (after cuda synchronize)

Stages: send->queue = HTTP + tokenizer manager + ZMQ; queue->fwd = phase scheduler wait; fwd->push0 = forward;
push0->push1 = KV copy; push1->resp = result processing + detokenizer + HTTP response; resp->pickup = wait for
the denoise scheduler's next pass. analysis/plotting/ddserve_job_trace.py joins and summarizes the files.
"""

import atexit
import json
import os
import threading
import time

DIR = os.environ.get("DDSERVE_JOB_TRACE")
FLUSH_EVERY_S = 2.0


def enabled() -> bool:
    return bool(DIR)


class _Writer:
    def __init__(self):
        os.makedirs(DIR, exist_ok=True)
        name = os.environ.get("DDSERVE_NAME") or "sglang"
        self.path = os.path.join(DIR, f"{name}_{os.getpid()}.jsonl")
        self.buf = []
        self.lock = threading.Lock()  # denoise side writes from the scheduler thread and dispatch workers
        self.last = time.time()

        atexit.register(self.flush)  # SIGKILL still loses the last <= FLUSH_EVERY_S of rows

    def write(self, row):
        with self.lock:
            self.buf.append(json.dumps(row))
            if time.time() - self.last >= FLUSH_EVERY_S or len(self.buf) >= 512:
                self._flush_locked()

    def flush(self):
        with self.lock:
            self._flush_locked()

    def _flush_locked(self):
        if self.buf:
            with open(self.path, "a") as f:
                f.write("\n".join(self.buf) + "\n")
            self.buf.clear()
        self.last = time.time()


_writer = None


def record(row):
    global _writer
    if _writer is None:
        _writer = _Writer()
    _writer.write(row)
