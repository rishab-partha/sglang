"""KV-pool sharing between ddserve server processes over CUDA IPC (single node, NVLink peer copies).

A denoise server exports CUDA IPC handles of its per-layer K/V buffers once; phase servers open them
lazily and write the causal KV they computed straight into the denoise server's slots.
"""

import logging
import os
import pickle
import time
from collections import defaultdict

import torch
from torch.multiprocessing.reductions import reduce_tensor

from sglang.srt.ddserve import job_trace
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.observability.req_time_stats import convert_time_to_realtime

logger = logging.getLogger(__name__)

_peers = {}


def _ipc_dir():
    d = os.environ.get("DDSERVE_IPC_DIR")
    if not d:
        raise RuntimeError("DDSERVE_IPC_DIR is not set")
    os.makedirs(d, exist_ok=True)
    return d


def _kv_buffers(allocator):
    kv = allocator.get_kvcache()
    if not isinstance(kv, MHATokenToKVPool):
        raise RuntimeError(f"ddserve needs an MHA KV pool, got {type(kv).__name__}")
    return list(kv.k_buffer), list(kv.v_buffer)


def export_pool(allocator, name):
    k, v = _kv_buffers(allocator)
    path = os.path.join(_ipc_dir(), f"{name}.pkl")
    with open(path + ".tmp", "wb") as f:
        pickle.dump({"k": [reduce_tensor(t) for t in k], "v": [reduce_tensor(t) for t in v],
                     "shape": tuple(k[0].shape), "dtype": str(k[0].dtype), "pid": os.getpid()}, f)
    os.replace(path + ".tmp", path)
    logger.info(f"ddserve: exported KV pool of {name}: {len(k)} layers x {tuple(k[0].shape)} -> {path}")


def _peer(name):
    if name not in _peers:
        path = os.path.join(_ipc_dir(), f"{name}.pkl")
        for _ in range(600):
            if os.path.exists(path):
                break
            time.sleep(0.1)
        with open(path, "rb") as f:
            h = pickle.load(f)
        _peers[name] = ([fn(*a) for fn, a in h["k"]], [fn(*a) for fn, a in h["v"]])
        logger.info(f"ddserve: opened KV pool of {name} on {_peers[name][0][0].device}")
    return _peers[name]


def push_batch(batch, allocator, req_to_token_pool):
    """After a prefill forward on a phase server: copy the requested token ranges of each request's KV
    into the peer pools named in its custom_params. Synchronous (returns once the copies are done)."""
    t_push0 = time.time()
    jobs = defaultdict(lambda: ([], []))  # peer -> (src slot tensors, dst slot lists)
    traced = []
    for req in batch.reqs:
        if req is batch.chunked_req:  # middle chunk: KV of the request is not complete yet
            continue
        cp = req.sampling_params.custom_params or {}
        peer = cp.get("ddserve_peer")
        if not peer:
            continue
        slots, start = cp["ddserve_slots"], int(cp["ddserve_start"])
        row = req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        jobs[peer][0].append(row[start:start + len(slots)])
        jobs[peer][1].extend(slots)
        if "ddserve_job" in cp:
            traced.append((cp["ddserve_job"], req.time_stats))
    if not jobs:
        return
    k, v = _kv_buffers(allocator)
    for peer, (src_parts, dst_slots) in jobs.items():
        pk, pv = _peer(peer)
        dev = pk[0].device
        src = torch.cat(src_parts).to(torch.int64)
        dst = torch.tensor(dst_slots, dtype=torch.int64, device=dev)
        for layer in range(len(k)):
            pk[layer].index_copy_(0, dst, k[layer].index_select(0, src).to(dev, non_blocking=True))
            pv[layer].index_copy_(0, dst, v[layer].index_select(0, src).to(dev, non_blocking=True))
        torch.cuda.synchronize(dev)
    if traced and job_trace.enabled():
        t_push1 = time.time()
        for job_id, ts in traced:
            job_trace.record({"side": "phase", "id": job_id, "batch_reqs": len(batch.reqs),
                              "t_queue": convert_time_to_realtime(ts.wait_queue_entry_time),
                              "t_fwd": convert_time_to_realtime(ts.forward_entry_time),
                              "t_push0": t_push0, "t_push1": t_push1})
