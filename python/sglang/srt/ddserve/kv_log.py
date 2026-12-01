"""KV movement log for offloaded prefill-phase jobs (enabled by DDSERVE_KV_LOG=<dir>).

Two record kinds, appended to <dir>/<DDSERVE_NAME or role>_<pid>.jsonl (buffered, flushed every 2 s and at exit):
  side "D": one per job a denoise server sends (remote.py): kind, rid, start/end token positions, pushed tokens,
            bytes (= pushed tokens x this pool's KV bytes per token), round trip s (dispatch to seed), batch size.
  side "H": one per peer per pushing pass on the job-running server (kv_ipc.push_batch): jobs, tokens, bytes, and
            the synchronous push wall time in s (the scheduler is blocked for it).
"""

import atexit
import json
import os
import threading
import time

DIR = os.environ.get("DDSERVE_KV_LOG")
_buf = []
_lock = threading.Lock()  # D records come from remote.py's worker threads
_last_flush = [0.0]
_path = None


def enabled() -> bool:
    return bool(DIR)


def bytes_per_token(k_buffers, v_buffers) -> int:
    return sum(t[0].numel() * t.element_size() for t in list(k_buffers) + list(v_buffers))


def _flush():
    global _path
    if not _buf:
        return
    if _path is None:
        os.makedirs(DIR, exist_ok=True)
        name = os.environ.get("DDSERVE_NAME") or os.environ.get("DDSERVE_ROLE") or "sglang"
        _path = os.path.join(DIR, f"{name}_{os.getpid()}.jsonl")
    with open(_path, "a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in _buf))
    _buf.clear()


def record(rec: dict) -> None:
    now = time.time()
    rec["t"] = now
    with _lock:
        _buf.append(rec)
        if now - _last_flush[0] >= 2.0:
            _flush()
            _last_flush[0] = now


def _flush_at_exit():
    with _lock:
        _flush()


if DIR:
    atexit.register(_flush_at_exit)
