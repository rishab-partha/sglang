"""LowConfidence with a separate refresh phase (ddserve validation sweep, SDAR).

Same unmasking rule as LowConfidence. Two differences, which together leave the committed tokens unchanged:
  - A block is done as soon as its last mask is committed. LowConfidence instead runs one more forward over the
    fully resolved block (its done test sees the block before that step's commits) and keeps that forward's KV.
  - The resolved block's KV is dropped and the block is re-encoded by a prefill-phase pass over its committed
    tokens (dllm/mixin/scheduler.py, refresh_resolved_blocks). That pass uses the same block attention as the
    dropped forward, so the next block sees the same context, but it runs as its own prefill batch, which pauses
    denoising like NemotronFastDiffuser's refresh and can be offloaded by ddserve.
"""

from typing import Any, List

import torch

from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class LowConfidenceRefresh(LowConfidence):
    refresh_resolved_blocks = True

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        super().step(forward_batch, full_logits, states)
        input_ids = forward_batch.input_ids.view(forward_batch.batch_size, self.block_size)
        masked = input_ids == self.mask_id
        prompt_mask = forward_batch.dllm_prompt_mask
        if prompt_mask is not None:
            masked = torch.where(prompt_mask, False, masked)
        return (masked.sum(dim=1) == 0).tolist()


Algorithm = LowConfidenceRefresh
