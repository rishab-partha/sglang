from __future__ import annotations

import enum
from array import array
from typing import TYPE_CHECKING, Optional

from sglang.srt.dllm.config import DllmConfig

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class DllmReqPhase(str, enum.Enum):
    STAGING_PREFILL = "staging_prefill"
    STAGING_DECODE = "staging_decode"
    INCOMING_PREFILL = "incoming_prefill"
    INCOMING_DECODE = "incoming_decode"


class ReqDllmMixin:
    def init_diffusion_llm(self: Req, dllm_config: DllmConfig):
        self.dllm_config = dllm_config
        self.dllm_block_offset = 0
        self.dllm_has_literal_mask = False
        # ddserve: True while this request's prefill-phase work runs on a remote phase server.
        self.ddserve_pending = False
        # Denoise steps spent on the current (unresolved) block; read by ddserve's step-aware scheduling.
        self.dllm_block_steps = 0
        self.dllm_block_masked = []  # masked tokens left after each step of the current block (step log only)
        self.dllm_block_hist = []  # steps each resolved block needed (step-aware denoise scheduling)
        self.dllm_skipped = 0  # consecutive scheduling passes this request was left out of
        self.reset_dllm_progress()

    def reset_dllm_progress(self: Req):
        self.dllm_initialized = False
        self.dllm_incomplete_ids = array("q")
        # refresh_resolved_blocks: the resolved block's slots are kept for its in-place re-encode pass.
        self.dllm_refresh_in_place = False
        self.dllm_algo_state = None
        self.dllm_phase: Optional[DllmReqPhase] = None
        if self.dllm_config is None:
            return
        # A retracted request re-encodes its output too.
        committed_len = len(self.origin_input_ids) + len(self.output_ids)
        if (
            self.dllm_config.requires_separate_context_encoding
            or committed_len >= self.dllm_config.block_size
        ):
            self.dllm_phase = DllmReqPhase.INCOMING_PREFILL
        else:
            self.dllm_phase = DllmReqPhase.INCOMING_DECODE

    def is_dllm(self: Req) -> bool:
        return self.dllm_config is not None

    def is_dllm_prefill(self: Req) -> bool:
        return self.dllm_phase in [
            DllmReqPhase.STAGING_PREFILL,
            DllmReqPhase.INCOMING_PREFILL,
        ]

    def determine_dllm_phase(self: Req):
        if self.dllm_incomplete_ids:
            self.dllm_phase = DllmReqPhase.STAGING_DECODE
            return

        prefix_length = self.prefix_len
        if self.dllm_config.requires_separate_context_encoding:
            self.dllm_phase = (
                DllmReqPhase.STAGING_PREFILL
                if prefix_length < self.dllm_block_offset
                else DllmReqPhase.STAGING_DECODE
            )
            return

        min_required_length = prefix_length + self.dllm_config.block_size
        if len(self.full_untruncated_fill_ids) < min_required_length:
            return

        # Retraction preserves output_ids while releasing KV. Re-encode all
        # committed tokens, including literal mask IDs, before generating more.
        committed_len = len(self.origin_input_ids) + len(self.output_ids)
        is_prefill_phase = min_required_length <= committed_len

        if is_prefill_phase:
            self.dllm_phase = DllmReqPhase.STAGING_PREFILL
        else:
            self.dllm_phase = DllmReqPhase.STAGING_DECODE

    def _init_fill_ids_for_dllm(self: Req):
        if self.dllm_incomplete_ids:
            prefix_len = self.prefix_len
            assert len(self.dllm_incomplete_ids) == self.dllm_config.block_size
            self.full_untruncated_fill_ids = (
                self.full_untruncated_fill_ids[:prefix_len] + self.dllm_incomplete_ids
            )
            # extend_end is (re)computed by the staging adder
            # (add_dllm_staging_req) before this req is scheduled, mirroring the
            # non-incomplete path which also defers it to the adder.
            return

        if not self.dllm_initialized:
            # Committed tokens are immutable, so a literal mask ID among them
            # needs the explicit prompt mask. Recomputed after retraction.
            mask_id = self.dllm_config.mask_id
            self.dllm_has_literal_mask = (
                mask_id in self.origin_input_ids or mask_id in self.output_ids
            )

        if self.dllm_config.requires_separate_context_encoding:
            self.refresh_fill_ids()
            self.dllm_block_offset = self.seqlen
            if self.dllm_initialized:
                self.full_untruncated_fill_ids.extend([0] * self.dllm_config.block_size)
        else:
            # The offset sets the forward positions; an in-place refresh pass re-encodes the block it already
            # points at (refresh_resolved_blocks), so it must not advance.
            self.dllm_block_offset = (
                0
                if not self.dllm_initialized
                else self.dllm_block_offset + (0 if self.dllm_refresh_in_place else self.dllm_config.block_size)
            )
            self.full_untruncated_fill_ids = (
                self.origin_input_ids
                + self.output_ids
                + array(
                    "q",
                    [self.dllm_config.mask_id] * self.dllm_config.block_size,
                )
            )
        self.dllm_initialized = True

    def _update_block_offset_for_dllm(self):
        prefix_len = self.prefix_len
        if self.dllm_config.requires_separate_context_encoding:
            assert prefix_len <= self.dllm_block_offset
        else:
            assert prefix_len % self.dllm_config.block_size == 0, (
                f"Unexpected prefix len: {prefix_len}"
            )
            if prefix_len > self.dllm_block_offset:
                self.dllm_block_offset = prefix_len
