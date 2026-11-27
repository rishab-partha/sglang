"""Denoising steps per block, per request (enabled by DDSERVE_STEP_LOG=<dir>).

One line per resolved block: {"t", "rid", "block", "steps", "prompt_len", "max_new", "masked"} (masked =
tokens of the block still masked after each of its steps), appended to
<dir>/<DDSERVE_NAME or "sglang">_<pid>.jsonl (buffered, flushed every 2 s). Used to study how variable and
how predictable the denoise work of a request is (analysis/denoise_steps.py).
"""

import json
import os
import time

DIR = os.environ.get("DDSERVE_STEP_LOG")
_buf = []
_last_flush = [0.0]
_path = None


def enabled() -> bool:
    return bool(DIR)


def record(req, block: int, steps: int, masked=None) -> None:
    global _path
    if _path is None:
        os.makedirs(DIR, exist_ok=True)
        _path = os.path.join(DIR, f"{os.environ.get('DDSERVE_NAME') or 'sglang'}_{os.getpid()}.jsonl")
    now = time.time()
    _buf.append({"t": now, "rid": req.rid, "block": block, "steps": steps,
                 "prompt_len": len(req.origin_input_ids), "max_new": req.sampling_params.max_new_tokens,
                 "masked": masked})
    if now - _last_flush[0] >= 2.0:
        with open(_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in _buf))
        _buf.clear()
        _last_flush[0] = now
