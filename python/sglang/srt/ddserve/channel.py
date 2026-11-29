"""Direct ZMQ job channel between denoise and phase servers (B-v1; enabled by DDSERVE_CHANNEL=zmq).

Replaces the HTTP /generate round trip (HTTP server + tokenizer manager + detokenizer + HTTP response) for
ddserve prompt / refresh jobs. All servers of a deployment share DDSERVE_IPC_DIR, so sockets are IPC files:

  <dir>/<phase name>.jobs   PULL on the phase server: job dicts from any denoise server
  <dir>/<denoise name>.done PULL on the denoise server: (job id, seed or error) from any phase server

A job becomes a TokenizedGenerateReqInput injected straight into the phase scheduler's intake (rid prefix
JOB_RID_PREFIX). The existing push_batch hook writes its KV into the peer pool after the prefill forward; the
output streamer then sends the seed back on the peer's .done socket instead of to the detokenizer.
"""

import logging
import os
import pickle
import time
from array import array

import zmq

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("DDSERVE_CHANNEL") == "zmq"
JOB_RID_PREFIX = "ddsv:"


def _path(name: str, kind: str) -> str:
    return "ipc://" + os.path.join(os.environ["DDSERVE_IPC_DIR"], f"{name}.{kind}")


# ===== Phase server side =====


class PhaseInbox:
    """Drains job messages and turns them into scheduler requests; sends seeds back to the job's peer."""

    def __init__(self):
        from sglang.srt.runtime_context import get_device

        # IdleSleeper polls only the tokenizer/rpc sockets, so an idle server would leave jobs queued for ~1 s.
        if get_device().sleep_on_idle:
            raise RuntimeError("DDSERVE_CHANNEL=zmq is incompatible with --sleep-on-idle")
        self.ctx = zmq.Context.instance()
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(_path(os.environ["DDSERVE_NAME"], "jobs"))
        self.peers = {}  # peer name -> PUSH socket (scheduler thread only)
        logger.info(f"ddserve channel: phase inbox at {_path(os.environ['DDSERVE_NAME'], 'jobs')}")

    def drain(self, limit: int = 4096) -> list:
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.sampling.sampling_params import SamplingParams

        out = []
        while len(out) < limit:
            try:
                msg = pickle.loads(self.pull.recv(zmq.NOBLOCK))
            except zmq.ZMQError:
                break
            sp = SamplingParams(max_new_tokens=1, temperature=0.0, custom_params={
                "ddserve_peer": msg["peer"], "ddserve_slots": msg["slots"], "ddserve_start": msg["start"],
                "ddserve_kind": msg["kind"], "ddserve_job": msg["id"]})
            sp.normalize(None)
            out.append(TokenizedGenerateReqInput(
                rid=f"{JOB_RID_PREFIX}{msg['peer']}:{msg['id']}", input_text=None,
                input_ids=array("q", msg["tokens"]), input_embeds=None, mm_inputs=None, token_type_ids=None,
                sampling_params=sp, return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
                token_ids_logprob=None, stream=False))
        return out

    def reply(self, req) -> None:
        """Send a finished job's seed to its denoise server (replaces streaming it to the detokenizer)."""
        cp = req.sampling_params.custom_params
        peer = cp["ddserve_peer"]
        sock = self.peers.get(peer)
        if sock is None:
            sock = self.peers[peer] = self.ctx.socket(zmq.PUSH)
            sock.connect(_path(peer, "done"))
        seed = int(req.output_ids[0]) if req.output_ids else None
        err = None if seed is not None else f"finished without output: {req.finished_reason!r}"
        # Wall-clock reply time: same host as the peer, so the peer's round trip can exclude its own pickup delay.
        sock.send(pickle.dumps((cp["ddserve_job"], seed, err, time.time())))


def is_job(req) -> bool:
    return req.rid is not None and req.rid.startswith(JOB_RID_PREFIX)


_inbox = None


def inbox() -> PhaseInbox:
    global _inbox
    if _inbox is None:
        _inbox = PhaseInbox()
    return _inbox


# ===== Denoise server side =====


class DenoiseChannel:
    """Sends jobs to phase servers by name; the denoise scheduler drains results itself (no thread, no GIL
    hand-off), once per scheduling pass in RemotePhases.pop_done."""

    def __init__(self, name: str):
        self.ctx = zmq.Context.instance()
        self.pushes = {}  # phase name -> PUSH socket (scheduler thread only)
        self.done = self.ctx.socket(zmq.PULL)
        self.done.bind(_path(name, "done"))

    def send(self, phase: str, msg: dict) -> None:
        sock = self.pushes.get(phase)
        if sock is None:
            sock = self.pushes[phase] = self.ctx.socket(zmq.PUSH)
            sock.connect(_path(phase, "jobs"))
        sock.send(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))

    def drain(self) -> list:
        out = []
        while True:
            try:
                out.append(pickle.loads(self.done.recv(zmq.NOBLOCK)))
            except zmq.ZMQError:
                return out
