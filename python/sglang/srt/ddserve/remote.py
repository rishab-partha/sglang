"""Denoise-server side of ddserve: run prefill-phase work (prompt prefill, block refresh) on phase servers.

The dLLM scheduler builds prefill-phase batches exactly as for local execution (KV slots allocated,
fill ids prepared). Instead of a forward pass, each request of such a batch is sent to its phase server,
which computes the causal KV, writes it into this server's slots over CUDA IPC, and returns the seed (the
argmax next token). Until then the request is `ddserve_pending` and invisible to the dLLM queues; when the
seed arrives it gets the same bookkeeping a local prefill-phase forward would have given it.
"""

import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.ddserve import channel
from sglang.srt.ddserve.kv_ipc import export_pool

logger = logging.getLogger(__name__)


class RemotePhases:
    def __init__(self, *, allocator, req_to_token_pool):
        self.name = os.environ["DDSERVE_NAME"]
        self.prompt_url = os.environ.get("DDSERVE_PROMPT_URL") or None
        self.refresh_url = os.environ.get("DDSERVE_REFRESH_URL") or None
        self.warm_url = os.environ.get("DDSERVE_WARM_URL") or None
        self.req_to_token_pool = req_to_token_pool
        self._done = deque()
        self._local = threading.local()
        # Arbitrary; comfortably above --max-running-requests so dispatch never queues client-side.
        self._pool = ThreadPoolExecutor(max_workers=256, thread_name_prefix="ddserve")
        self.stats = {"prompt": 0, "refresh": 0, "remote_s": 0.0, "prompt_remote_s": 0.0, "refresh_remote_s": 0.0,
                      "errors": 0}
        self.num_pending = 0  # touched only by the scheduler thread (dispatch / pop_done)
        # D5/D6 options (unset = D2-D4 behaviour): one HTTP call per phase server per scheduling pass; prompts
        # shorter than LOCAL_PROMPT_MAX tokens, or that would push the prompt tokens in flight on the prompt
        # server past REMOTE_PROMPT_BUDGET, are prefilled locally on the denoise GPU instead.
        self.batch_dispatch = os.environ.get("DDSERVE_BATCH_DISPATCH") == "1"
        # Job kinds that are batched (D5b: "prompt" only, so a refresh never waits for a pass's slowest job).
        self.batch_kinds = set(os.environ.get("DDSERVE_BATCH_KINDS", "prompt,refresh").split(","))
        self.local_prompt_max = int(os.environ.get("DDSERVE_LOCAL_PROMPT_MAX", "0"))
        self.remote_prompt_budget = int(os.environ.get("DDSERVE_REMOTE_PROMPT_BUDGET", "0"))
        # Workload-aware size gate: prompts longer than this always prefill locally (0 = no upper bound), so a
        # long-context workload keeps its prefill on the denoise GPUs instead of queueing on one prompt server.
        self.remote_prompt_max = int(os.environ.get("DDSERVE_REMOTE_PROMPT_MAX", "0"))
        # Refresh size gate, in context tokens (0 = no bound): longer refreshes run locally, so long-context
        # sessions do not saturate the refresh server and stall every denoise GPU on it (mixhi D12, 2026-11-28).
        self.remote_refresh_max = int(os.environ.get("DDSERVE_REMOTE_REFRESH_MAX", "0"))
        # Load-adaptive refresh offload: refreshes go remote only while the refresh server's published prefill
        # backlog (load_report.py file, in prompt tokens) is <= this; unset = always (D13). toolhi D13, 2026-11-28.
        backlog_max = os.environ.get("DDSERVE_REFRESH_BACKLOG_MAX")
        self.refresh_backlog_max = int(backlog_max) if backlog_max is not None else None
        self.refresh_load_file = os.environ.get("DDSERVE_REFRESH_LOAD_FILE")
        assert self.refresh_backlog_max is None or self.refresh_load_file, "DDSERVE_REFRESH_LOAD_FILE is required"
        self._refresh_backlog = (0.0, None)  # (read time, waiting_prefill_tokens or None if missing/stale)
        # Per-server cap on refresh jobs in flight to the refresh server (unset = no cap). Local, immediate state, so
        # two denoise servers cannot lock into opposite modes on one shared, stale signal (toolhi_seed1 D14).
        cap = os.environ.get("DDSERVE_REFRESH_INFLIGHT_MAX")
        self.refresh_inflight_max = int(cap) if cap is not None else None
        # AIMD refresh cap (DDSERVE_REFRESH_AIMD="init,min,max,factor"): replaces the fixed cap with one that grows by
        # 1/cap per refresh whose smoothed round trip stays within factor x the smallest seen, and halves (at most once
        # per smoothed round trip) otherwise. Only this server's own round trips feed it, never a shared signal.
        aimd = os.environ.get("DDSERVE_REFRESH_AIMD")
        self.aimd = tuple(float(x) for x in aimd.split(",")) if aimd else None
        if self.aimd is not None:
            self.refresh_inflight_max = None
        self.rcap = self.aimd[0] if self.aimd is not None else None
        self.rtt_min = None  # all-time min (a windowed min drifts up under sustained overload); s; scheduler thread only
        self.srtt = None
        self.last_cut = -1e9
        self.refresh_inflight = 0  # scheduler thread only
        self.prompt_tokens_inflight = 0  # scheduler thread only
        # Direct channel (DDSERVE_CHANNEL=zmq): jobs go to phase/hybrid servers by name over ZMQ, not HTTP.
        self.phase_name = {self.prompt_url: os.environ.get("DDSERVE_PROMPT_NAME"),
                           self.refresh_url: os.environ.get("DDSERVE_REFRESH_NAME")}
        self.inflight = {}  # job id -> (req, job); scheduler thread only
        self.job_seq = 0  # scheduler thread only
        self.chan = channel.DenoiseChannel(self.name) if channel.ENABLED else None
        # A channel job has no HTTP timeout; one never answered would hold its cap slot and budget forever.
        self.chan_timeout_s = float(os.environ.get("DDSERVE_CHANNEL_TIMEOUT_S", "300"))  # Arbitrary; HTTP used 1800.
        self._last_sweep = 0.0
        self._last_state = None
        self._last_state_log = 0.0
        if self.chan is not None:
            for url, nm in self.phase_name.items():
                if url is not None and nm is None:
                    raise RuntimeError(f"DDSERVE_CHANNEL=zmq needs DDSERVE_PROMPT_NAME / DDSERVE_REFRESH_NAME for {url}")
        export_pool(allocator, self.name)
        logger.info(f"ddserve denoise server {self.name}: prompt={self.prompt_url} "
                    f"refresh={self.refresh_url} warm={self.warm_url}")

    def url_for(self, req):
        if len(req.output_ids) != 0:
            if self.remote_refresh_max and (req.extend_end or 0) > self.remote_refresh_max:
                return None
            if self.refresh_backlog_max is not None and self.refresh_url is not None:
                backlog = self._read_refresh_backlog()
                if backlog is None or backlog > self.refresh_backlog_max:
                    return None  # refresh server busy (or its load unknown): refresh locally
            if self.refresh_inflight_max is not None and self.refresh_inflight >= self.refresh_inflight_max:
                return None
            if self.rcap is not None and self.refresh_inflight >= max(1, int(self.rcap)):
                return None
            return self.refresh_url
        if self.prompt_url is None:
            return None
        n = len(req.origin_input_ids)
        if n < self.local_prompt_max:
            return None
        if self.remote_prompt_max and n > self.remote_prompt_max:
            return None
        if self.remote_prompt_budget and self.prompt_tokens_inflight + n > self.remote_prompt_budget:
            return None  # prompt server backlog is full: overflow to the local GPU
        return self.prompt_url

    def _read_refresh_backlog(self):
        now = time.time()
        t, val = self._refresh_backlog
        if now - t < 0.01:  # Arbitrary; the writer publishes every 50 ms, url_for runs several times per pass.
            return val
        try:
            with open(self.refresh_load_file) as f:
                rec = json.load(f)
            val = rec["waiting_prefill_tokens"] if now - rec["t"] < 1.0 else None  # Arbitrary staleness bound.
        except (OSError, ValueError, KeyError):
            val = None
        self._refresh_backlog = (now, val)
        return val

    def is_remote(self, req) -> bool:
        return self.url_for(req) is not None

    def dispatch(self, batch):
        groups = {}
        for req in batch.reqs:
            start, end = req.prefix_len, req.extend_end
            row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
            kind = "prompt" if len(req.output_ids) == 0 else "refresh"
            # Not url_for(): the in-flight budget it checks moves as this loop dispatches.
            job = {"url": self.prompt_url if kind == "prompt" else self.refresh_url,
                   "tokens": list(req.full_untruncated_fill_ids[:end]),
                   "start": start, "slots": row[start:end].tolist(), "kind": kind,
                   "prompt_tokens": len(req.origin_input_ids) if kind == "prompt" else 0}
            req.ddserve_pending = True
            self.num_pending += 1
            self.prompt_tokens_inflight += job["prompt_tokens"]
            self.refresh_inflight += kind == "refresh"
            if self.chan is not None:
                self._send_channel(req, job)
            elif self.batch_dispatch and kind in self.batch_kinds:
                groups.setdefault(job["url"], []).append((req, job))
            else:
                self._pool.submit(self._run_job, req, job)
            if kind == "prompt" and self.warm_url is not None:
                self._pool.submit(self._warm, job["tokens"])
        for url, items in groups.items():
            self._pool.submit(self._run_batch, url, items)

    def _send_channel(self, req, job):
        self.job_seq += 1
        job["id"] = f"{self.name}-{self.job_seq}"
        job["t_send"] = time.perf_counter()
        job["t_send_wall"] = time.time()
        self.inflight[job["id"]] = (req, job)
        self.chan.send(self.phase_name[job["url"]], {
            "id": job["id"], "peer": self.name, "tokens": job["tokens"], "slots": job["slots"],
            "start": job["start"], "kind": job["kind"]})

    def _drain_channel(self):
        for job_id, seed, err, t_reply in self.chan.drain():
            entry = self.inflight.pop(job_id, None)
            if entry is None:  # duplicate reply
                continue
            req, job = entry
            # Send to the phase server's reply: the refresh server's latency without this server's pickup delay.
            self._finish(req, job, seed, None if err is None else RuntimeError(err), t_reply - job["t_send_wall"])

    def _sweep_stale(self, now):
        if now - self._last_sweep < 10.0:  # Arbitrary scan period.
            return
        self._last_sweep = now
        for job_id in [j for j, (_, job) in self.inflight.items() if now - job["t_send"] > self.chan_timeout_s]:
            req, job = self.inflight.pop(job_id)
            self._finish(req, job, None, TimeoutError(f"channel job {job_id} unanswered for {self.chan_timeout_s:.0f} s"), 0.0)

    def _log_state(self, now):
        """One line whenever the in-flight state changed, at most every 5 s; the run's last line is its end state."""
        state = (len(self.inflight), self.num_pending, self.refresh_inflight, self.prompt_tokens_inflight, self.stats["errors"],
                 None if self.rcap is None else (round(self.rcap, 1), round(self.rtt_min or 0, 3)))
        # Reaching idle is logged at once: an idle server runs no further passes, so a deferred line could miss shutdown.
        idle = state[:4] == (0, 0, 0, 0)
        became_idle = idle and (self._last_state is None or self._last_state[:4] != (0, 0, 0, 0))
        if state != self._last_state and (became_idle or now - self._last_state_log >= 5.0):
            self._last_state, self._last_state_log = state, now
            aimd = "" if self.rcap is None else f" rcap={self.rcap:.2f} srtt_ms={1e3 * (self.srtt or 0):.1f} rtt_min_ms={1e3 * (self.rtt_min or 0):.1f}"
            logger.info("ddserve channel state: inflight=%d pending=%d refresh_inflight=%d prompt_tokens_inflight=%d errors=%d" % state[:5] + aimd)

    def pop_done(self):
        if self.chan is not None:
            self._drain_channel()
            self._sweep_stale(time.perf_counter())
        while self._done:
            self.num_pending -= 1
            req, seed, err, prompt_tokens, dt = self._done.popleft()
            self.prompt_tokens_inflight -= prompt_tokens
            self.refresh_inflight -= prompt_tokens == 0  # refresh jobs carry prompt_tokens=0 (dispatch)
            if self.aimd is not None and prompt_tokens == 0 and err is None:
                self._aimd_update(dt)
            yield req, seed, err
        if self.chan is not None:  # after settling, so the line reflects this pass's completions
            self._log_state(time.perf_counter())

    def _aimd_update(self, rtt):
        _, lo, hi, factor = self.aimd
        now = time.perf_counter()
        self.rtt_min = rtt if self.rtt_min is None else min(self.rtt_min, rtt)
        self.srtt = rtt if self.srtt is None else self.srtt + 0.2 * (rtt - self.srtt)  # Arbitrary EWMA weight.
        if self.srtt <= factor * self.rtt_min:
            self.rcap = min(hi, self.rcap + 1.0 / self.rcap)
        elif now - self.last_cut >= self.srtt:
            self.rcap = max(lo, self.rcap / 2.0)
            self.last_cut = now

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
        return s

    def _custom_params(self, job):
        return {"ddserve_peer": self.name, "ddserve_slots": job["slots"], "ddserve_start": job["start"],
                "ddserve_kind": job["kind"]}

    def _generate(self, url, tokens, custom_params=None):
        sp = {"temperature": 0, "max_new_tokens": 1}
        if custom_params:
            sp["custom_params"] = custom_params
        return self._post(url, {"input_ids": tokens, "sampling_params": sp})

    def _post(self, url, body):
        # A pooled keep-alive connection can be closed by the server just as it is reused; resending is safe
        # (the phase server rewrites the same KV into the same slots and returns the same seed).
        for attempt in range(4):
            try:
                r = self._session().post(url + "/generate", json=body, timeout=1800)
                break
            except requests.ConnectionError:
                if attempt == 3:
                    raise
                self._local.session = None
                time.sleep(0.05 * (attempt + 1))
        r.raise_for_status()
        return r.json()

    def _finish(self, req, job, seed, err, dt):
        if err is None:
            self.stats[job["kind"]] += 1
            self.stats["remote_s"] += dt
            self.stats[job["kind"] + "_remote_s"] += dt
        else:
            self.stats["errors"] += 1
            logger.error(f"ddserve {job['kind']} job for {req.rid} failed: {err!r}")
        self._done.append((req, seed, err, job["prompt_tokens"], dt))

    def _run_job(self, req, job):
        t0 = time.perf_counter()
        try:
            out = self._generate(job["url"], job["tokens"], self._custom_params(job))
            self._finish(req, job, int(out["output_ids"][0]), None, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            self._finish(req, job, None, e, 0.0)

    def _run_batch(self, url, items):
        """All of one pass's jobs for one phase server as a single batched /generate call."""
        t0 = time.perf_counter()
        sp = [{"temperature": 0, "max_new_tokens": 1, "custom_params": self._custom_params(job)}
              for _, job in items]
        try:
            outs = self._post(url, {"input_ids": [job["tokens"] for _, job in items], "sampling_params": sp})
            dt = time.perf_counter() - t0
            for (req, job), out in zip(items, outs):
                self._finish(req, job, int(out["output_ids"][0]), None, dt)
        except Exception as e:  # noqa: BLE001
            for req, job in items:
                self._finish(req, job, None, e, 0.0)

    def _warm(self, tokens):
        try:
            self._generate(self.warm_url, tokens)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"ddserve warm request failed: {e!r}")
