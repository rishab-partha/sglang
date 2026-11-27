"""B-v2 KV push: scatter rows into a PEER GPU's KV pool with a kernel running on OUR GPU (enabled by DDSERVE_P2P=1).

The staged push (kv_ipc.push_batch) launches index_copy_ on the peer device from this process's CUDA context; the
peer is saturated by its own denoise process (another context, no MPS), so those kernels wait for GPU time-slices
and the synchronize(peer) blocks the phase scheduler (ctrltrace d4t: push p50 37 ms for ~2 x 32 tokens). Here one
Triton kernel on this server's device reads its own KV rows and stores them into the peer pool through NVLink
peer-to-peer writes (UVA addresses, peer access enabled), so nothing is ever scheduled on the peer GPU and only our
own stream is synchronized.

Kernel: grid (tokens, layers x {K, V}); each program copies one [kv_heads * head_dim] row. Per-layer buffers are
separate tensors, so the kernel takes int64 tables of their base addresses.
"""

import ctypes

import torch
import triton
import triton.language as tl

_peer_access = set()  # (our device, peer device) pairs with peer access enabled in this process


def enable_peer_access(ours: int, peer: int) -> None:
    if (ours, peer) in _peer_access or ours == peer:
        return
    from cuda.bindings import runtime as cudart

    with torch.cuda.device(ours):
        (err,) = cudart.cudaDeviceEnablePeerAccess(peer, 0)
        if err not in (cudart.cudaError_t.cudaSuccess, cudart.cudaError_t.cudaErrorPeerAccessAlreadyEnabled):
            raise RuntimeError(f"cudaDeviceEnablePeerAccess({ours} -> {peer}) failed: {err}")
    _peer_access.add((ours, peer))


def enable_all_peers(ours: int) -> None:
    """Enable peer access from our device to every other visible device. Must run BEFORE peer pools are opened
    from their CUDA IPC handles: an IPC mapping made before peer access is enabled is not guaranteed to become
    reachable from our device afterwards (d4p smoke: illegal address in _scatter_rows)."""
    from cuda.bindings import runtime as cudart

    for peer in range(torch.cuda.device_count()):
        if peer == ours:
            continue
        err, can = cudart.cudaDeviceCanAccessPeer(ours, peer)
        if err == cudart.cudaError_t.cudaSuccess and can:
            enable_peer_access(ours, peer)


def _raw_ipc_handle(shared: bytes) -> bytes:
    """The 64-byte cudaIpcMemHandle_t inside torch's shareable handle string. torch's CUDACachingAllocator
    (shareIpcHandle) writes [version byte][type byte][handle]; type 'c' is a plain cudaMalloc block, 'e' an
    expandable segment (cuMem VMM handles, which this path does not support). Older torch wrote the bare handle."""
    if len(shared) == 64:
        return shared
    if len(shared) == 66 and shared[1:2] == b"c":
        return shared[2:]
    raise RuntimeError(f"unsupported CUDA IPC handle format: length {len(shared)}, header {shared[:2]!r} "
                       "(expandable segments are not supported by the P2P push)")


_ipc_open = {}  # (our device, handle bytes) -> base address of that IPC block mapped in OUR device's context


def ipc_address_on_device(rebuild_args, ours: int) -> int:
    """Address of a peer tensor (from its reduce_tensor rebuild args) that kernels on device `ours` may access.

    torch's rebuild_cuda_tensor opens the IPC handle under the PEER's device, and a mapping opened in another
    device's context is not reachable from our kernels even with peer access on (IPC test take 2: illegal
    address). So the handle is opened again here under our own device with cudaIpcMemLazyEnablePeerAccess
    (a handle may be opened once per context). Layers that share an allocation block share one mapping."""
    from cuda.bindings import runtime as cudart

    (_, _, _, tensor_offset, _, dtype, _, handle, _, storage_offset_bytes, *_rest) = rebuild_args
    key = (ours, _raw_ipc_handle(bytes(handle)))
    if key not in _ipc_open:
        h = cudart.cudaIpcMemHandle_t()  # opaque 64-byte struct; cuda.bindings exposes only its address
        ctypes.memmove(h.getPtr(), key[1], 64)
        with torch.cuda.device(ours):
            err, ptr = cudart.cudaIpcOpenMemHandle(h, cudart.cudaIpcMemLazyEnablePeerAccess)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaIpcOpenMemHandle on device {ours} failed: {err}")
        _ipc_open[key] = int(ptr)
    return _ipc_open[key] + storage_offset_bytes + tensor_offset * torch.empty((), dtype=dtype).element_size()


@triton.jit
def _scatter_rows(src_base, dst_base, src_idx, dst_idx, ROW: tl.constexpr, BLOCK: tl.constexpr):
    tok = tl.program_id(0)
    buf = tl.program_id(1)  # 2 * layer + (0 for K, 1 for V)
    s = tl.load(src_idx + tok).to(tl.int64)
    d = tl.load(dst_idx + tok).to(tl.int64)
    src = tl.load(src_base + buf).to(tl.pointer_type(tl.bfloat16))
    dst = tl.load(dst_base + buf).to(tl.pointer_type(tl.bfloat16))
    for off in range(0, ROW, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < ROW
        tl.store(dst + d * ROW + cols, tl.load(src + s * ROW + cols, mask=mask), mask=mask)


class PeerScatter:
    """Address tables for one (our pool, peer pool) pair, built once."""

    def __init__(self, src_k, src_v, dst_k_addrs, dst_v_addrs, dst_row: int):
        """dst_*_addrs: peer pool layer addresses valid on OUR device (ipc_address_on_device)."""
        dev = src_k[0].device
        assert src_k[0].dtype == torch.bfloat16 and src_k[0].is_contiguous()
        self.device = dev
        self.row = src_k[0][0].numel()  # kv_heads * head_dim elements per token row
        assert self.row == dst_row, f"KV row size mismatch: ours {self.row}, peer {dst_row}"
        src = [t.data_ptr() for kv in zip(src_k, src_v) for t in kv]
        dst = [a for kv in zip(dst_k_addrs, dst_v_addrs) for a in kv]
        self.src_base = torch.tensor(src, dtype=torch.int64, device=dev)
        self.dst_base = torch.tensor(dst, dtype=torch.int64, device=dev)
        self.nbuf = 2 * len(src_k)

    def push(self, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> None:
        """src_idx / dst_idx: int64 token slots on OUR device. Enqueued on our current stream."""
        n = src_idx.numel()
        if n:
            _scatter_rows[(n, self.nbuf)](self.src_base, self.dst_base, src_idx, dst_idx, ROW=self.row, BLOCK=1024)
