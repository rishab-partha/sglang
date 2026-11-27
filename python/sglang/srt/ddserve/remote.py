"""Denoise-server side of ddserve: run prefill-phase work (prompt prefill, block refresh) on phase servers.

The dLLM scheduler builds prefill-phase batches exactly as for local execution (KV slots allocated,
fill ids prepared). Instead of a forward pass, each request of such a batch is sent to its phase server,
which computes the causal KV, writes it into this server's slots over CUDA IPC, and returns the seed (the
argmax next token). Until then the request is `ddserve_pending` and invisible to the dLLM queues; when the
seed arrives it gets the same bookkeeping a local prefill-phase forward would have given it.
"""

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.ddserve import channel, job_trace
from sglang.srt.ddserve.kv_ipc import export_pool

logger = logging.getLogger(__name__)

# Channel jobs without a reply after TIMEOUT_S fail (the client gets an error, not a hang). Their KV slots are
# quarantined, not freed, until the late reply arrives or QUARANTINE_S passes, so a slow-but-alive phase server can
# never push into slots another request owns. Arbitrary: a LongBench prompt waits ~10 s at p90 under saturation.
CHANNEL_TIMEOUT_S = float(os.environ.get("DDSERVE_CHANNEL_TIMEOUT_S", "120"))
CHANNEL_QUARANTINE_S = float(os.environ.get("DDSERVE_CHANNEL_QUARANTINE_S", "600"))


class ChannelTimeout(RuntimeError):
    def __init__(self, job_id):
        super().__init__(f"no reply from the phase server within {CHANNEL_TIMEOUT_S:.0f} s (job {job_id})")
        self.job_id = job_id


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
        self.prompt_tokens_inflight = 0  # scheduler thread only
        self.trace = job_trace.enabled()
        self.job_seq = 0  # scheduler thread only
        # B-v1 direct channel (DDSERVE_CHANNEL=zmq): jobs go to phase servers by name over ZMQ, not HTTP.
        self.phase_name = {self.prompt_url: os.environ.get("DDSERVE_PROMPT_NAME"),
                           self.refresh_url: os.environ.get("DDSERVE_REFRESH_NAME")}
        self.inflight = {}  # job id -> (req, job); scheduler thread only
        self.quarantine = {}  # timed-out job id -> (req, release deadline); counted in num_pending until released
        self._released = []  # quarantined reqs whose KV may now be freed (collected by the scheduler)
        self.chan = channel.DenoiseChannel(self.name) if channel.ENABLED else None
        if self.chan is not None:
            for url, nm in self.phase_name.items():
                if url is not None and nm is None:
                    raise RuntimeError(f"DDSERVE_CHANNEL=zmq needs DDSERVE_PROMPT_NAME / DDSERVE_REFRESH_NAME for {url}")
        export_pool(allocator, self.name)
        logger.info(f"ddserve denoise server {self.name}: prompt={self.prompt_url} "
                    f"refresh={self.refresh_url} warm={self.warm_url}")

    def url_for(self, req):
        if len(req.output_ids) != 0:
            return self.refresh_url
        if self.prompt_url is None:
            return None
        n = len(req.origin_input_ids)
        if n < self.local_prompt_max:
            return None
        if self.remote_prompt_budget and self.prompt_tokens_inflight + n > self.remote_prompt_budget:
            return None  # prompt server backlog is full: overflow to the local GPU
        return self.prompt_url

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
            if self.trace or self.chan is not None:
                self.job_seq += 1
                job["id"] = f"{self.name}-{self.job_seq}"
                job["t_dispatch"] = time.time()
            req.ddserve_pending = True
            self.num_pending += 1
            self.prompt_tokens_inflight += job["prompt_tokens"]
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
        self.inflight[job["id"]] = (req, job)
        job["t_send"] = time.time()
        self.chan.send(self.phase_name[job["url"]], {
            "id": job["id"], "peer": self.name, "tokens": job["tokens"], "slots": job["slots"],
            "start": job["start"], "kind": job["kind"]})

    def _on_channel_result(self, job_id, seed, err):
        if job_id in self.quarantine:  # the late push has landed; the slots are safe to free now
            self._release_quarantined(job_id, "late reply")
            return
        entry = self.inflight.pop(job_id, None)
        if entry is None:  # duplicate reply
            return
        req, job = entry
        job["t_resp"] = time.time()
        self._finish(req, job, seed, None if err is None else RuntimeError(err),
                     job["t_resp"] - job["t_send"])

    def pop_done(self):
        if self.chan is not None:
            for job_id, seed, err in self.chan.drain():
                self._on_channel_result(job_id, seed, err)
            self._expire_channel_jobs(time.time())
        while self._done:
            self.num_pending -= 1
            req, seed, err, job = self._done.popleft()
            self.prompt_tokens_inflight -= job["prompt_tokens"]
            if self.trace and err is None:
                job_trace.record({"side": "denoise", "id": job["id"], "kind": job["kind"],
                                  "n_tokens": len(job["tokens"]), "n_slots": len(job["slots"]),
                                  "batch_n": job.get("batch_n", 1), "t_dispatch": job["t_dispatch"],
                                  "t_send": job["t_send"], "t_resp": job["t_resp"], "t_pickup": time.time()})
            yield req, seed, err

    def _expire_channel_jobs(self, now):
        for job_id, (req, job) in list(self.inflight.items()):  # insertion order = send order
            if now - job["t_send"] < CHANNEL_TIMEOUT_S:
                break
            del self.inflight[job_id]
            logger.error(f"ddserve channel timeout job={job_id} rid={req.rid}: aborting, KV quarantined")
            self._finish(req, job, None, ChannelTimeout(job_id), 0.0)
        for job_id, (_, deadline) in list(self.quarantine.items()):
            if now >= deadline:
                self._release_quarantined(job_id, "deadline")

    def quarantine_req(self, job_id, req):
        """Called by the scheduler after aborting a timed-out request without freeing its KV."""
        self.quarantine[job_id] = (req, time.time() + CHANNEL_QUARANTINE_S)
        self.num_pending += 1  # keeps the scheduler's idle / leak check from firing on the held slots

    def _release_quarantined(self, job_id, why):
        req, _ = self.quarantine.pop(job_id)
        self.num_pending -= 1
        self._released.append(req)
        logger.warning(f"ddserve channel job={job_id} rid={req.rid}: quarantined KV released after {why}")

    def take_released(self):
        out, self._released = self._released, []
        return out

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
        return s

    def _custom_params(self, job):
        cp = {"ddserve_peer": self.name, "ddserve_slots": job["slots"], "ddserve_start": job["start"],
              "ddserve_kind": job["kind"]}
        if "id" in job:
            cp["ddserve_job"] = job["id"]
        return cp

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
        self._done.append((req, seed, err, job))

    def _run_job(self, req, job):
        t0 = time.perf_counter()
        job["t_send"] = time.time()
        try:
            out = self._generate(job["url"], job["tokens"], self._custom_params(job))
            job["t_resp"] = time.time()
            self._finish(req, job, int(out["output_ids"][0]), None, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            self._finish(req, job, None, e, 0.0)

    def _run_batch(self, url, items):
        """All of one pass's jobs for one phase server as a single batched /generate call."""
        t0 = time.perf_counter()
        sp = [{"temperature": 0, "max_new_tokens": 1, "custom_params": self._custom_params(job)}
              for _, job in items]
        t_send = time.time()
        try:
            outs = self._post(url, {"input_ids": [job["tokens"] for _, job in items], "sampling_params": sp})
            dt = time.perf_counter() - t0
            t_resp = time.time()
            for _, job in items:
                job.update(t_send=t_send, t_resp=t_resp, batch_n=len(items))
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
