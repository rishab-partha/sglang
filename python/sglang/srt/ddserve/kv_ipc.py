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


# Tokens per staged chunk. The peer GPU is nearly full under load (its denoise server's allocator holds all but
# ~MBs), so a push must not allocate there: each peer gets fixed staging buffers (one K, one V, one index tensor),
# allocated once when the peer is opened, and every push streams through them in chunks of this many tokens.
STAGE_TOKENS = 4096  # 2 x 4096 x (kv heads x head dim) bf16 = 16 MB for Nemotron-8B; arbitrary, safe to change.
# Kernels this process launches on the peer GPU can still need memory there (index_copy_ temporaries come from our
# caching allocator on that device; a kernel's first launch loads its module). Both are made safe at open time,
# while the peer still has free memory: a reserve block is allocated and freed so our allocator keeps a private
# pool on the peer for temporaries, and the push kernels run once on dummy data.
PEER_RESERVE_BYTES = 64 << 20  # Arbitrary; comfortably above index_copy_'s temporaries for one STAGE_TOKENS chunk.
_staging = {}  # peer name -> (k staging, v staging, index staging), all on the peer's device
P2P = os.environ.get("DDSERVE_P2P") == "1"  # B-v2: scatter from our GPU into the peer pool (p2p_scatter.py)
_scatter = {}  # peer name -> PeerScatter


_pool_warned = set()


def _warn_pool_released(dev, peer):
    if peer not in _pool_warned:
        _pool_warned.add(peer)
        logger.warning(f"ddserve: private allocator pool on {dev} was released; pushes to {peer} continue without it")


def _warm_peer(dev, staging):
    """Reserve a private allocator pool on the peer device and load the push kernels there (see PEER_RESERVE_BYTES)."""
    sk, _, sidx = staging
    n = sk.shape[0]
    # Large pool (>= 1 MB requests) and small pool (< 1 MB, 2 MB segments) are separate; cache segments in both.
    reserve = torch.empty(PEER_RESERVE_BYTES, dtype=torch.uint8, device=dev)
    small = [torch.empty(512 << 10, dtype=torch.uint8, device=dev) for _ in range(8)]
    # Run the real scatter at full chunk size so its temporaries (either pool, real size) get cached too.
    dummy = torch.empty_like(sk)
    sidx.copy_(torch.arange(n))
    src = torch.zeros_like(sk, device=torch.cuda.current_device())
    sk.copy_(src)  # cross-device copy into staging
    dummy.index_copy_(0, sidx, sk)  # the scatter kernel, as used in pushes
    torch.cuda.synchronize(dev)
    del reserve, small, dummy, src  # freed into our caching allocator's pools on dev, not back to the driver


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
        k0 = _peers[name][0][0]
        _staging[name] = (torch.empty((STAGE_TOKENS, *k0.shape[1:]), dtype=k0.dtype, device=k0.device),
                          torch.empty((STAGE_TOKENS, *k0.shape[1:]), dtype=k0.dtype, device=k0.device),
                          torch.empty(STAGE_TOKENS, dtype=torch.int64, device=k0.device))
        _warm_peer(k0.device, _staging[name])
        logger.info(f"ddserve: opened KV pool of {name} on {k0.device} ({STAGE_TOKENS}-token staging buffers)")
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
    if P2P:
        _push_p2p(jobs, k, v)
    else:
        _push_staged(jobs, k, v)
    if traced and job_trace.enabled():
        t_push1 = time.time()
        for job_id, ts in traced:
            job_trace.record({"side": "phase", "id": job_id, "batch_reqs": len(batch.reqs),
                              "t_queue": convert_time_to_realtime(ts.wait_queue_entry_time),
                              "t_fwd": convert_time_to_realtime(ts.forward_entry_time),
                              "t_push0": t_push0, "t_push1": t_push1})


def _push_staged(jobs, k, v):
    for peer, (src_parts, dst_slots) in jobs.items():
        pk, pv = _peer(peer)
        sk, sv, sidx = _staging[peer]
        dev = pk[0].device
        if torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) < PEER_RESERVE_BYTES // 2:
            # Re-warming here would allocate on a full peer under load, the exact failure it guards against
            # (D9 main: OOM inside a re-warm), so only report it; the push proceeds without the private pool.
            _warn_pool_released(dev, peer)
        src = torch.cat(src_parts).to(torch.int64)  # on this (phase) server's own device
        dst = torch.tensor(dst_slots, dtype=torch.int64)  # CPU; copied into the peer's index staging per chunk
        for lo in range(0, len(dst_slots), STAGE_TOKENS):
            n = min(STAGE_TOKENS, len(dst_slots) - lo)
            sidx[:n].copy_(dst[lo:lo + n])
            src_chunk = src[lo:lo + n]
            for layer in range(len(k)):
                # index_select allocates on our device; copy_ into the peer's staging and index_copy_ inside the
                # peer pool allocate nothing on the peer's device.
                sk[:n].copy_(k[layer].index_select(0, src_chunk))
                pk[layer].index_copy_(0, sidx[:n], sk[:n])
                sv[:n].copy_(v[layer].index_select(0, src_chunk))
                pv[layer].index_copy_(0, sidx[:n], sv[:n])
        torch.cuda.synchronize(dev)


def _open_peer_p2p(name, k, v):
    """PeerScatter for a peer whose pool handles are mapped under OUR device (not torch's rebuild, which maps them
    under the peer's device, where our kernels cannot reach them)."""
    from sglang.srt.ddserve.p2p_scatter import PeerScatter, ipc_address_on_device

    path = os.path.join(_ipc_dir(), f"{name}.pkl")
    for _ in range(600):
        if os.path.exists(path):
            break
        time.sleep(0.1)
    with open(path, "rb") as f:
        h = pickle.load(f)
    ours = k[0].device.index
    shape, dtype = h["shape"], h["dtype"]
    assert dtype == "torch.bfloat16", f"P2P push needs a bf16 peer pool, got {dtype}"
    row = 1
    for d in shape[1:]:
        row *= d
    addrs_k = [ipc_address_on_device(args, ours) for _, args in h["k"]]
    addrs_v = [ipc_address_on_device(args, ours) for _, args in h["v"]]
    logger.info(f"ddserve: mapped KV pool of {name} on device {ours} for P2P pushes ({len(addrs_k)} layers)")
    return PeerScatter(k, v, addrs_k, addrs_v, row)


def _push_p2p(jobs, k, v):
    from sglang.srt.ddserve.p2p_scatter import PeerScatter

    dev = k[0].device
    if not _scatter:
        from sglang.srt.ddserve.p2p_scatter import enable_all_peers

        enable_all_peers(dev.index)
    # Side stream: with the overlap scheduler the NEXT batch's forward is already queued on the current stream, so a
    # sync on it (or an event recorded after it) would wait for that forward too (d6p2: 8K-token pushes measured
    # 107-142 ms instead of ~7). This batch's KV is complete: process_batch_result_prefill waited on its copy_done.
    side = _side_stream(dev)
    with torch.cuda.stream(side):
        for peer, (src_parts, dst_slots) in jobs.items():
            if peer not in _scatter:
                _scatter[peer] = _open_peer_p2p(peer, k, v)
            src = torch.cat(src_parts).to(torch.int64)
            dst = torch.tensor(dst_slots, dtype=torch.int64).to(dev, non_blocking=True)
            _scatter[peer].push(src, dst)
        done = torch.cuda.Event()
        done.record(side)
    done.synchronize()  # only the scatter: nothing was queued on the peer GPU, nothing waits on the next forward


_side = {}


def _side_stream(dev):
    if dev not in _side:
        _side[dev] = torch.cuda.Stream(device=dev)
    return _side[dev]
