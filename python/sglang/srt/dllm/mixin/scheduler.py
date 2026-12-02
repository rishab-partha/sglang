from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, Callable, List, Optional, Set, Union

from sglang.srt.ddserve import role as ddserve_role
from sglang.srt.ddserve import denoise_sched, load_report, step_log
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_exec, get_schedule

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


class SchedulerDllmMixin:
    def init_diffusion_llm(self: Scheduler):
        self.dllm_config = (
            DllmConfig.from_server_args(self.server_args)
            if get_exec().dllm.dllm_algorithm is not None
            else None
        )
        self.dllm_manager = DllmManager(
            dllm_config=self.dllm_config,
            abort=self._abort_dllm_req,
        )
        # ddserve RemotePhases, created on the first scheduling step of a DDSERVE_ROLE=denoise server.
        self.ddserve = None
        # ddserve HybridShare, created on the first scheduling step of a DDSERVE_ROLE=hybrid server.
        self.ddserve_share = None

    def _abort_dllm_req(self: Scheduler, req: Req) -> None:
        self.request_retirer.abort(req)
        logger.debug(f"Abort dLLM queued request. {req.rid=}")

    def validate_dllm_request(self: Scheduler, req: Req) -> Optional[str]:
        if self.dllm_config is None:
            return None
        return self.dllm_config.validate_request(req)

    def get_new_batch_dllm(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        """Generate a new batch for DLLM scheduling; ddserve denoise servers send prefill-phase work out."""
        if load_report.ENABLED:
            load_report.report(self)
        if ddserve_role() == "hybrid":
            return self._get_new_batch_dllm_hybrid(running_batch)
        if ddserve_role() != "denoise":
            return self._get_new_batch_dllm_local(running_batch)
        if self.ddserve is None:
            from sglang.srt.ddserve.remote import RemotePhases

            self.ddserve = RemotePhases(
                allocator=self.token_to_kv_pool_allocator,
                req_to_token_pool=self.req_to_token_pool,
            )
        self._ddserve_collect_done()
        self.dllm_manager.init_next_round()
        self._ddserve_dispatch_remote(running_batch)
        # Prompts kept local (D5/D6: short or over the remote budget) need the same KV admission control.
        self.dllm_manager.prefill_filter = self._ddserve_admission_filter(
            route=lambda req: not self.ddserve.is_remote(req), reclaimable=self.tree_cache.evictable_size()
        )
        try:
            return self._get_new_batch_dllm_local(running_batch)
        finally:
            self.dllm_manager.prefill_filter = None

    def _get_new_batch_dllm_hybrid(self: Scheduler, running_batch: ScheduleBatch) -> Optional[ScheduleBatch]:
        """Hybrid: own prompts get the same KV admission control as a denoise server's local prompts (peers' jobs
        have max_new_tokens=1, so they reserve almost nothing); see _process_dllm_batches for the time share."""
        if self.ddserve_share is None:
            from sglang.srt.ddserve.hybrid_share import HybridShare

            self.ddserve_share = HybridShare()
        self.dllm_manager.prefill_filter = self._ddserve_admission_filter(
            route=lambda req: True, reclaimable=self.tree_cache.evictable_size()
        )
        try:
            return self._get_new_batch_dllm_local(running_batch)
        finally:
            self.dllm_manager.prefill_filter = None

    def _ddserve_dispatch_remote(self: Scheduler, running_batch: ScheduleBatch) -> None:
        mgr = self.dllm_manager
        mgr.prefill_filter = self._ddserve_admission_filter(
            route=self.ddserve.is_remote, reclaimable=self.tree_cache.evictable_size()
        )
        mgr.decode_disabled = True
        # Block-aligned path (refresh_resolved_blocks): one job carries every committed block of the request, not
        # the single block a local pass would encode (the job server encodes them block by block itself).
        self._ddserve_multiblock = self.dllm_config.refresh_resolved_blocks
        try:
            batch = self._get_new_batch_dllm_local(running_batch)
        finally:
            mgr.prefill_filter, mgr.decode_disabled = None, False
            self._ddserve_multiblock = False
        if batch is None:
            return
        # Separate-context-encoding path: prefill-phase batches are EXTEND. Block-aligned path: they are DLLM_EXTEND
        # passes over committed blocks only (decode is disabled for this pass).
        assert self.dllm_config.refresh_resolved_blocks or not batch.forward_mode.is_dllm_extend(), (
            "ddserve remote pass built a denoise batch")
        self.ddserve.dispatch(batch)
        mgr.staging_queue = [req for req in mgr.staging_queue if not req.ddserve_pending]

    def _ddserve_admission_filter(
        self: Scheduler, route: Callable[[Req], bool], reclaimable: int = 0
    ) -> Callable[[Req], bool]:
        """Prefill filter for one pass (route selects its requests) that only admits a new prompt if its KV plus every admitted request's remaining
        output blocks still fit. Without it, prompts (sent out without waiting for local compute) fill the pool and
        the admitted requests can never allocate their next block: dLLM mode has no retraction, so it deadlocks."""
        block = self.dllm_config.block_size

        def out_need(req: Req) -> int:
            left = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
            return -(-left // block) * block + block

        held = [r for r in self.dllm_manager.waiting_queue if r.dllm_phase != DllmReqPhase.INCOMING_PREFILL]
        budget = self.token_to_kv_pool_allocator.available_size() + reclaimable - sum(out_need(r) for r in held)
        state = {"budget": budget, "blocked": False, "any_held": bool(held)}

        def admit(req: Req) -> bool:
            if not route(req):
                return False
            if req.dllm_phase != DllmReqPhase.INCOMING_PREFILL:
                return True  # refresh of an admitted request: its KV is already accounted for
            need = len(req.origin_input_ids) + out_need(req)
            if state["blocked"] or (need > state["budget"] and state["any_held"]):
                state["blocked"] = True  # FCFS: do not let smaller prompts overtake a waiting large one
                return False
            state["budget"] -= need
            state["any_held"] = True
            return True

        return admit

    def _ddserve_collect_done(self: Scheduler) -> None:
        for req, seed, err in self.ddserve.pop_done():
            req.ddserve_pending = False
            if err is not None:
                self.dllm_manager.take(lambda r, failed=req: r is failed)
                req.finish_outside_step(FINISH_ABORT(f"ddserve remote phase failed: {err!r}"))
                self._finish_dllm_request_if_needed(req)
                self.output_streamer.stream_output([req], False)
                continue
            # Same state FastDiffuser.run leaves after a local causal pass; the block-aligned path takes no seed.
            req.dllm_algo_state = (
                None if self.dllm_config.refresh_resolved_blocks else {"seed": seed, "started": False, "steps": 0})
            if self.dllm_config.refresh_resolved_blocks:
                # One job covered every whole block up to extend_end, but the block offset (the forward positions)
                # advanced once per pass; put it on the last encoded block so the next canvas starts at extend_end.
                req.dllm_block_offset = req.extend_end - self.dllm_config.block_size
            self.finish_dllm_forward(req)
            self.dllm_manager.staging_queue.append(req)

    def _get_new_batch_dllm_local(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        if self.enable_priority_preemption:
            running_batch.batch_is_full = False

        # Early exit if batch is full or no requests available
        if self._should_skip_prefill(running_batch=running_batch):
            return None

        running_bs = len(running_batch.reqs)
        self.waiting_queue.replace(self.policy.calc_priority(self.waiting_queue))

        # Create prefill adder with resource constraints
        adder = self._create_dllm_prefill_adder(running_bs, running_batch=running_batch)

        # Initialize DLLM manager and transfer requests
        self.dllm_manager.init_next_round()
        self._fetch_waiting_reqs()

        # Process batches
        forward_mode = self._process_dllm_batches(adder, running_batch=running_batch)

        can_run_list = adder.can_run_list
        if not can_run_list:
            return None

        # Record metrics and update state
        set_time_batch(can_run_list, "set_forward_entry_time")
        self._update_state_for_batch(can_run_list, adder)

        # Create and prepare batch
        new_batch = self._create_dllm_batch(
            can_run_list, forward_mode, adder=adder, running_batch=running_batch
        )
        return new_batch

    def process_batch_result_dllm(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        if result.copy_done is not None:
            result.copy_done.synchronize()

        if self.dllm_config.block_causal_prefill and not batch.forward_mode.is_dllm_extend():
            self._finish_block_causal_prefill(batch, result)
            return

        if (
            self.dllm_config.requires_separate_context_encoding
            and not batch.forward_mode.is_dllm_extend()
        ):
            # A causal context pass can seed the following denoising block.
            if result.dllm_algo_state is not None:
                for req, state in zip(batch.reqs, result.dllm_algo_state):
                    req.dllm_algo_state = state
            if ddserve_role() == "hybrid":
                self._ddserve_finish_prompt_jobs(batch)
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=result.can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            return

        fdfo_mode = self.dllm_config.first_done_first_out_mode
        assert not fdfo_mode or result.accept_length_per_req_cpu is not None, (
            "FDFO dLLM result is missing accept lengths."
        )

        # FDFO also commits unresolved blocks so their KV can be reused.
        if fdfo_mode or result.next_token_ids:
            block_size = self.dllm_config.block_size
            algo_states = result.dllm_algo_state

            self.token_to_kv_pool_allocator.free_group_begin()
            # Before the outputs: a job whose tokens are all encoded pushes now, whether this pass encoded its last
            # block or it was fully cached and got a denoise pass (whose output must not be taken).
            block_jobs = (
                self._ddserve_finish_block_jobs(batch)
                if self.dllm_config.refresh_resolved_blocks and ddserve_role() == "hybrid" else ()
            )
            for idx in range(batch.batch_size()):
                req = batch.reqs[idx]
                if block_jobs and any(req is j for j in block_jobs):
                    continue

                if not fdfo_mode:
                    next_token_ids = result.next_token_ids[idx].tolist()
                    new_tokens = len(next_token_ids)
                    if new_tokens == 0:
                        continue

                    req.full_untruncated_fill_ids[
                        req.extend_end - new_tokens : req.extend_end
                    ] = array("q", next_token_ids)
                    self.metrics_reporter.num_generated_tokens += new_tokens

                    req.output_ids.extend(next_token_ids)
                    req.update_finish_state(new_accepted_len=new_tokens)
                    self._finish_dllm_request_if_needed(req)
                    continue

                next_token_ids = result.next_token_ids[idx]
                assert len(next_token_ids) == block_size

                req.dllm_block_steps += 1
                if step_log.enabled():
                    req.dllm_block_masked.append(sum(t == self.dllm_config.mask_id for t in next_token_ids))
                if result.accept_length_per_req_cpu[idx] != 0:
                    self.dllm_manager.denoise_sched.observe_block(req, req.dllm_block_steps)
                    if step_log.enabled():
                        step_log.record(req, block=len(req.output_ids) // block_size, steps=req.dllm_block_steps,
                                        masked=req.dllm_block_masked)
                        req.dllm_block_masked = []
                    req.dllm_block_steps = 0

                if result.accept_length_per_req_cpu[idx] == 0:
                    # Unresolved: keep partial state and KV for the next FDFO round.
                    req.dllm_incomplete_ids = array("q", next_token_ids)
                    req.dllm_algo_state = (
                        algo_states[idx] if algo_states is not None else None
                    )
                    continue

                if self.dllm_config.retains_causal_prefix:
                    accepted = result.accept_length_per_req_cpu[idx]
                    assert 1 <= accepted <= block_size
                    next_token_ids = next_token_ids[:accepted]
                    start = req.extend_end - block_size
                    req.full_untruncated_fill_ids[start : req.extend_end] = array(
                        "q", next_token_ids
                    )
                    req.extend_end = start + accepted
                    req.dllm_incomplete_ids = array("q")
                    req.dllm_algo_state = algo_states[idx]
                    self.metrics_reporter.num_generated_tokens += accepted
                    req.output_ids.extend(next_token_ids)
                    req.update_finish_state(new_accepted_len=accepted)
                    self._finish_dllm_request_if_needed(req)
                    continue

                req.dllm_incomplete_ids = array("q")
                req.dllm_algo_state = None

                # Mirror the resolved block into the committed fill ids so the
                # prefix cache keys on the real tokens, not the mask block, next
                # round. Index relative to extend_end (the truncated/
                # committed length), which can be shorter than
                # full_untruncated_fill_ids when the staging adder truncates the
                # block to the KV budget.
                req.full_untruncated_fill_ids[
                    req.extend_end - block_size : req.extend_end
                ] = array("q", next_token_ids)

                # New tokens are the ones past everything already committed (prompt + output): a refresh pass
                # re-encodes a committed block (refresh_resolved_blocks) and must add none.
                committed = len(req.origin_input_ids) + len(req.output_ids)
                len_fill = req.extend_end
                if len_fill <= committed:
                    continue

                if len_fill - len(next_token_ids) < committed:
                    next_token_ids = next_token_ids[committed - len_fill :]

                self.metrics_reporter.num_generated_tokens += len(next_token_ids)
                req.output_ids.extend(next_token_ids)
                req.update_finish_state(new_accepted_len=len(next_token_ids))
                self._finish_dllm_request_if_needed(req)
                if req.finished():
                    self.dllm_manager.denoise_sched.observe_finish(req)

            self.output_streamer.stream_output(batch.reqs, batch.return_logprob)
            self.token_to_kv_pool_allocator.free_group_end()

        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _finish_block_causal_prefill(self: Scheduler, batch: ScheduleBatch, result: GenerationBatchResult) -> None:
        """block_causal_prefill: one EXTEND pass encoded every whole committed block up to extend_end. It commits no
        tokens; the block offset (forward positions) moves to the last encoded block, as after a multi-block job."""
        self.token_to_kv_pool_allocator.free_group_begin()
        jobs = self._ddserve_finish_block_jobs(batch) if ddserve_role() == "hybrid" else []
        for req in batch.reqs:
            if not any(req is j for j in jobs):
                req.dllm_block_offset = req.extend_end - self.dllm_config.block_size
        if jobs:
            self.output_streamer.stream_output(jobs, False)
        self.token_to_kv_pool_allocator.free_group_end()
        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _ddserve_finish_prompt_jobs(self: Scheduler, batch: ScheduleBatch) -> None:
        """Hybrid role (P|C|C GPU0): a request carrying ddserve_peer is another denoise server's prompt job.
        Its causal pass just ran; push the KV into the peer pool, return the seed as the only output token and
        retire it without denoising. Every other request in the batch is this server's own and continues."""
        jobs = [
            r
            for r in batch.reqs
            if (r.sampling_params.custom_params or {}).get("ddserve_peer") and r is not batch.chunked_req
        ]
        if not jobs:
            return
        from sglang.srt.ddserve.kv_ipc import push_batch

        push_batch(batch, self.token_to_kv_pool_allocator, self.req_to_token_pool)
        for req in jobs:
            req.output_ids.append(int(req.dllm_algo_state["seed"]))
            req.dllm_algo_state = None
            req.update_finish_state(new_accepted_len=1)
            if not req.finished():
                req.finish_outside_step(FINISH_LENGTH(length=1))
            self._finish_dllm_request_if_needed(req)
        self.output_streamer.stream_output(jobs, False)

    def _ddserve_finish_block_jobs(self: Scheduler, batch: ScheduleBatch) -> list:
        """Hybrid role, block-aligned path: a peer's job (prompt or refresh) is done once its last committed block
        is encoded (job tokens end on a block boundary). Push its KV into the peer pool and retire it without
        denoising; the one output token is a placeholder (the peer takes no seed on this path)."""
        jobs = [
            r for r in batch.reqs
            if (r.sampling_params.custom_params or {}).get("ddserve_peer")
            and not r.finished() and r.extend_end >= len(r.origin_input_ids)
        ]
        if not jobs:
            return jobs
        from types import SimpleNamespace

        from sglang.srt.ddserve.kv_ipc import push_batch

        push_batch(SimpleNamespace(reqs=jobs, chunked_req=None), self.token_to_kv_pool_allocator, self.req_to_token_pool)
        for req in jobs:
            req.output_ids.append(0)
            req.update_finish_state(new_accepted_len=1)
            if not req.finished():
                req.finish_outside_step(FINISH_LENGTH(length=1))
            req.dllm_incomplete_ids = array("q")
            self._finish_dllm_request_if_needed(req)
        return jobs

    def _finish_dllm_request_if_needed(self: Scheduler, req: Req) -> None:
        if (
            not req.finished()
            and req.seqlen + self.dllm_config.block_size > self.model_config.context_len
        ):
            req.finish_outside_step(FINISH_LENGTH(length=len(req.output_ids)))

        if req.finished():
            if self.dllm_config.refresh_resolved_blocks and not req.is_dllm_prefill() and not req.dllm_incomplete_ids:
                # Never cache KV that the refresh would have replaced. A first block with no whole block before it
                # cannot be shortened to an empty row (release requires a held row), so it is just not cached.
                if req.extend_end > self.dllm_config.block_size:
                    self._drop_resolved_block_kv(req)
                else:
                    req.skip_radix_cache_insert = True
            self.request_retirer.release(
                req,
                checkpoint=not self.dllm_config.requires_separate_context_encoding
                or not self.disable_radix_cache,
            )
            req.time_stats.set_completion_time()

    def _stash_dllm_context(self: Scheduler, req: Req) -> None:
        if self.dllm_config.retains_causal_prefix:
            context_len = req.extend_end
        else:
            context_len = req.dllm_block_offset
            assert req.extend_end == context_len + self.dllm_config.block_size
        assert req.kv is not None and req.kv.req_pool_idx is not None

        allocated_len = req.kv.kv_allocated_len
        page_size = self.token_to_kv_pool_allocator.page_size
        free_start = -(-context_len // page_size) * page_size
        if free_start < allocated_len:
            slots = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, free_start:allocated_len
            ]
            self.token_to_kv_pool_allocator.free_segment(slots, start_pos=free_start)

        req.kv.set_row_len(context_len)
        assert req.kv.max_evicted_seqlen <= context_len
        req.extend_end = context_len
        self.stash_chunked_request(req)

    def _drop_resolved_block_kv(self: Scheduler, req: Req) -> None:
        """refresh_resolved_blocks: free the just-resolved block's KV and shorten the row to its start, so the
        block is re-encoded by a prefill-phase pass (its committed tokens are already in output_ids)."""
        context_len = req.extend_end - self.dllm_config.block_size
        assert req.kv is not None and req.kv.req_pool_idx is not None and context_len >= 0
        page_size = self.token_to_kv_pool_allocator.page_size
        free_start = -(-context_len // page_size) * page_size
        allocated_len = req.kv.kv_allocated_len
        if free_start < allocated_len:
            slots = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, free_start:allocated_len]
            self.token_to_kv_pool_allocator.free_segment(slots, start_pos=free_start)
        req.kv.set_row_len(context_len)
        assert req.kv.max_evicted_seqlen <= context_len
        req.extend_end = context_len

    def finish_dllm_forward(self: Scheduler, req: Req) -> None:
        """Commit or discard KV after one scheduler-visible dLLM forward."""
        fdfo_mode = self.dllm_config.first_done_first_out_mode
        if fdfo_mode and req.dllm_incomplete_ids:
            return

        if req.is_dllm_prefill():
            req.dllm_refresh_in_place = False
            self.stash_chunked_request(req)
        elif self.dllm_config.requires_separate_context_encoding:
            self._stash_dllm_context(req)
        elif self.dllm_config.refresh_resolved_blocks:
            # Leave the resolved block's slots allocated and uncommitted to the tree (as for an unresolved FDFO
            # block): the next pass of this request is a prefill-phase pass over the block's committed tokens that
            # rewrites the same slots, and only then is the row checkpointed (is_dllm_prefill branch above).
            req.dllm_refresh_in_place = True
            return
        else:
            # The row stays with the request between blocks: a later abort
            # releases its KV and tree lock through it.
            self.stash_chunked_request(req)

    def _fetch_waiting_reqs(self: Scheduler):
        # Calculate how many requests can be added to DLLM manager
        max_dllm_capacity = self.dllm_config.max_running_requests - len(
            self.dllm_manager.waiting_queue
        )
        num_requests_to_add = min(max_dllm_capacity, len(self.waiting_queue))

        if num_requests_to_add > 0:
            requests_to_add = self.waiting_queue[:num_requests_to_add]
            self.dllm_manager.add_waiting_reqs(requests_to_add)
            self.waiting_queue.replace(self.waiting_queue[num_requests_to_add:])

    def _should_skip_prefill(self: Scheduler, running_batch: ScheduleBatch) -> bool:
        """Check if DLLM prefill should be skipped."""
        if (
            running_batch.batch_is_full or not self.waiting_queue
        ) and self.dllm_manager.is_empty():
            return True

        running_bs = len(running_batch.reqs)
        if (
            self.get_num_allocatable_reqs(running_bs) <= 0
            and self.dllm_manager.is_empty()
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            return True

        return False

    def _create_dllm_prefill_adder(
        self: Scheduler, running_bs: int, running_batch: ScheduleBatch
    ) -> PrefillAdder:
        """Create a prefill adder configured for DLLM scheduling."""
        adder = PrefillAdder(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
            running_bs if self.is_mixed_chunk else 0,
            self.priority_scheduling_preemption_threshold,
            prefill_max_requests=get_schedule().prefill_max_requests,
            dllm_config=self.dllm_config,
            request_retirer=self.request_retirer,
        )
        if getattr(self, "_ddserve_multiblock", False):
            adder.enable_dllm_multiblock_prefill()
        return adder

    def _process_dllm_batches(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> ForwardMode:
        """Process prefill or decode batches for DLLM."""
        if ddserve_role() == "hybrid":
            return self._process_dllm_batches_hybrid(adder, running_batch=running_batch)
        # Try prefill batch first
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        if prefill_reqs:
            if self.dllm_config.block_causal_prefill:
                adder.enable_dllm_multiblock_prefill()
            self._process_batch_by_phase(
                adder,
                prefill_reqs,
                DllmReqPhase.STAGING_PREFILL,
                DllmReqPhase.INCOMING_PREFILL,
                running_batch=running_batch,
            )
            return (
                ForwardMode.EXTEND
                if self.dllm_config.requires_separate_context_encoding or self.dllm_config.block_causal_prefill
                else ForwardMode.DLLM_EXTEND
            )
        else:
            # Fall back to decode batch
            decode_reqs = self.dllm_manager.get_decode_requests()
            self._process_batch_by_phase(
                adder,
                decode_reqs,
                DllmReqPhase.STAGING_DECODE,
                DllmReqPhase.INCOMING_DECODE,
                running_batch=running_batch,
            )
            return ForwardMode.DLLM_EXTEND

    def _process_dllm_batches_hybrid(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> ForwardMode:
        """Peers' prompt jobs never stop arriving: under stock prefill-first this server's own denoising requests
        starve until their KV fills the pool, and a prompt that no longer fits forms no batch, so nothing runs.
        Fall through to the other phase when the chosen one forms no batch; optionally pick the phase by time share."""
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        mgr = self.dllm_manager
        has_decode = not mgr.decode_disabled and any(
            not r.is_dllm_prefill() and not r.ddserve_pending for r in mgr.waiting_queue
        )
        order = ("prefill", "decode")
        if prefill_reqs and has_decode and not self.ddserve_share.prefill_turn():
            order = ("decode", "prefill")
        for kind in order:
            # get_decode_requests may age skipped requests (SRPT), so only call it for a pass that is attempted.
            reqs = prefill_reqs if kind == "prefill" else (mgr.get_decode_requests() if has_decode else [])
            if not reqs:
                continue
            if kind == "prefill":
                if self.dllm_config.block_causal_prefill:
                    adder.enable_dllm_multiblock_prefill()
                self._process_batch_by_phase(
                    adder, reqs, DllmReqPhase.STAGING_PREFILL, DllmReqPhase.INCOMING_PREFILL,
                    running_batch=running_batch,
                )
                if self.dllm_config.block_causal_prefill and not adder.can_run_list:
                    adder.disable_dllm_multiblock_prefill()
            else:
                self._process_batch_by_phase(
                    adder, reqs, DllmReqPhase.STAGING_DECODE, DllmReqPhase.INCOMING_DECODE,
                    running_batch=running_batch,
                )
            if adder.can_run_list:
                self.ddserve_share.start(kind)
                if kind == "decode" or not (
                    self.dllm_config.requires_separate_context_encoding or self.dllm_config.block_causal_prefill
                ):
                    return ForwardMode.DLLM_EXTEND
                return ForwardMode.EXTEND
            # A prompt that does not fit marks the batch full; a denoise block may still fit.
            running_batch.batch_is_full = False
        return ForwardMode.DLLM_EXTEND

    def _process_batch_by_phase(
        self,
        adder: PrefillAdder,
        batch: List[Req],
        staging_phase: DllmReqPhase,
        incoming_phase: DllmReqPhase,
        running_batch: ScheduleBatch,
    ) -> None:
        """Process a batch, separating staging and incoming requests."""
        staging_reqs = [req for req in batch if req.dllm_phase == staging_phase]
        if staging_reqs:
            staging_result = self.process_dllm_staging_reqs(adder, staging_reqs)
            if staging_result != AddReqResult.CONTINUE:
                return

        incoming_reqs = [req for req in batch if req.dllm_phase == incoming_phase]
        if incoming_reqs:
            self.process_dllm_incoming_reqs(
                adder, incoming_reqs, running_batch=running_batch
            )

    def _update_state_for_batch(
        self: Scheduler, can_run_list: List[Req], adder: PrefillAdder
    ) -> None:
        """Update state for the batch."""

        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

        if can_run_list:
            self.dllm_manager.add_staging_reqs(can_run_list)

    def _create_dllm_batch(
        self: Scheduler,
        can_run_list: List[Req],
        forward_mode: ForwardMode,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
    ) -> ScheduleBatch:
        """Create and prepare a new DLLM batch."""
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.enable_overlap,
            self.spec_algorithm,
            dllm_config=self.dllm_config,
        )
        new_batch.prepare_for_extend()
        if (
            forward_mode.is_extend()
            and not forward_mode.is_dllm_extend()
            and self.dllm_config.block_causal_prefill
            and all(n == self.dllm_config.block_size for n in new_batch.extend_lens)
        ):
            # Every request extends exactly one block (refresh re-encodes, one-block prompt tails): the stock
            # one-block DLLM_EXTEND pass is the same attention and replays the dLLM decode CUDA graphs (bs <= max_bs;
            # torch.compile'd under --enable-torch-compile), not the prefill graph (measured: refresh GPU time -41%).
            forward_mode = ForwardMode.DLLM_EXTEND
        new_batch.forward_mode = forward_mode
        new_batch.decoding_reqs = None

        # Record prefill stats for logging after forward
        from sglang.srt.managers.scheduler_components.metrics_reporter import (
            PrefillStats,
        )

        new_batch.prefill_stats = PrefillStats.from_adder(
            adder, running_batch.reqs, self.enable_priority_scheduling
        )

        return new_batch

    def process_dllm_incoming_reqs(
        self: Scheduler,
        adder: PrefillAdder,
        reqs: List[Req],
        running_batch: ScheduleBatch,
    ) -> AddReqResult:
        """Process incoming DLLM requests with resource allocation and preemption."""
        res = AddReqResult.CONTINUE
        for req in reqs:
            # Check if batch is full
            running_bs = len(running_batch.reqs)
            num_held_rows = sum(r.kv.holds_kv for r in adder.can_run_list)
            if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                running_bs, num_held_rows=num_held_rows
            ):
                running_batch.batch_is_full = True

            # Try preemption if batch is full
            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req
                ):
                    break

            # Prepare and add request
            req.init_next_round_input(self.tree_cache)
            res = adder.add_one_req(
                req,
                has_chunked_req=True,
                truncation_align_size=self.truncation_align_size,
            )

            if res != AddReqResult.CONTINUE:
                if res == AddReqResult.NO_TOKEN:
                    running_batch.batch_is_full = True
                break

        return res

    def process_dllm_staging_reqs(
        self: Scheduler, adder: PrefillAdder, reqs: List[Req]
    ) -> AddReqResult:
        """Process staging DLLM requests with resource allocation."""
        for req in reqs:
            res = adder.add_dllm_staging_req(req)
            if res == AddReqResult.NO_TOKEN:
                return res

        return AddReqResult.CONTINUE


class DllmManager:
    """
    Manager for Diffusion LLM request scheduling.

    Maintains two queues:
    - waiting_queue: The requests waiting to be scheduled with max running requests limit
    - staging_queue: Requests allocated resources by PrefillAdder
    """

    def __init__(
        self,
        dllm_config: Optional[DllmConfig],
        abort: Callable[[Req], None],
    ):
        self.dllm_config = dllm_config
        self.max_running_reqs = (
            dllm_config.max_running_requests if dllm_config is not None else 1
        )
        self.waiting_queue = IndexedReqList(ListKind.DLLM, abort=self._abort)
        # A subset of the waiting queue.
        self.staging_queue: List[Req] = []
        self._abort_one = abort
        # ddserve: restrict which prefill-phase requests a scheduling pass may take, or skip denoising.
        self.prefill_filter: Optional[Callable[[Req], bool]] = None
        self.decode_disabled = False
        self.denoise_sched = denoise_sched.DenoiseScheduler(
            dllm_config.block_size if dllm_config is not None else 32
        )

    def get_prefill_requests(self) -> List[Req]:
        """Get all prefill requests from waiting queue."""
        return [
            req
            for req in self.waiting_queue
            if req.is_dllm_prefill()
            and not req.ddserve_pending
            and (self.prefill_filter is None or self.prefill_filter(req))
        ]

    def get_decode_requests(self) -> List[Req]:
        """Get all decode requests from waiting queue."""
        if self.decode_disabled:
            return []
        reqs = [
            req
            for req in self.waiting_queue
            if not req.is_dllm_prefill() and not req.ddserve_pending
        ]
        return self.denoise_sched.select(reqs) if denoise_sched.POLICY else reqs

    def add_waiting_reqs(self, reqs: Union[Req, List[Req]]) -> None:
        """Add requests to waiting queue with redundancy check."""
        assert self.dllm_config is not None, "Diffusion LLM config is not set."

        reqs_to_add = reqs if isinstance(reqs, list) else [reqs]

        # Check for duplicate request IDs
        if self._has_duplicate_reqs(reqs_to_add):
            raise RuntimeError("Redundant requests detected in dLLM requests.")

        self.waiting_queue.join(reqs_to_add)

    def add_staging_reqs(self, reqs: Union[Req, List[Req]]) -> None:
        """Add requests to staging queue (allocated by PrefillAdder)."""
        reqs_to_add = reqs if isinstance(reqs, list) else [reqs]
        self.staging_queue.extend(reqs_to_add)

    def _has_duplicate_reqs(self, reqs: List[Req]) -> bool:
        """Check if any request ID already exists in waiting queue."""
        existing_rids: Set[str] = {r.rid for r in self.waiting_queue}
        return any(req.rid in existing_rids for req in reqs)

    def any_staging_reqs(self) -> bool:
        """Check if there are requests in staging queue."""
        return self.dllm_config is not None and len(self.staging_queue) > 0

    def is_empty(self) -> bool:
        """Check if both queues are empty or DLLM is not configured."""
        if self.dllm_config is None:
            return True
        return len(self.waiting_queue) == 0

    def filter_finished_reqs(self) -> None:
        """Remove finished requests from both queues."""
        self.take(lambda req: req.finished())

    def take(self, pred: Callable[[Req], bool]) -> List[Req]:
        """Drop and return requests matching `pred`; staging is a subset of waiting."""
        taken = self.waiting_queue.take(pred)
        leaving = set(taken)
        self.staging_queue = [req for req in self.staging_queue if req not in leaving]
        return taken

    def _abort(self, recv_req: AbortReq) -> None:
        for req in self.take(lambda req: recv_req.matches(req.rid)):
            self._abort_one(req)

    def init_next_round(self) -> None:
        """Initialize staging requests for next round and clear staging queue."""
        for req in self.staging_queue:
            req.init_next_round_input()
        self.staging_queue = []
