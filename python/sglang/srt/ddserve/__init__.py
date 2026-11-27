"""ddserve: phase-disaggregated block-diffusion serving on top of SGLang (copy of PR #49014 @ e35d19b).

Roles, selected per server process by environment variables (all servers of one deployment share the
same CUDA_VISIBLE_DEVICES list and pick their GPU with --base-gpu-id, so CUDA IPC handles line up):

  DDSERVE_ROLE=denoise   a NemotronFastDiffuser server. Its prefill-phase batches (prompt prefill and/or
                         block refresh) are not run locally: the scheduler allocates their KV slots as usual,
                         sends the tokens to a phase server, and resumes the requests when the seed comes
                         back. The phase server writes the causal KV directly into this server's KV pool.
      DDSERVE_NAME         unique name; the KV pool's CUDA IPC handles go to $DDSERVE_IPC_DIR/<name>.pkl
      DDSERVE_PROMPT_URL   phase server for prompt prefill   (unset -> prompt prefill runs locally)
      DDSERVE_REFRESH_URL  phase server for block refresh    (unset -> refresh runs locally)
      DDSERVE_WARM_URL     also send each prompt here (no KV push) so a separate refresh server has the
                           prompt in its prefix cache before the first refresh

  DDSERVE_ROLE=hybrid    a NemotronFastDiffuser server that serves its own requests colocated AND acts as a
                         prompt server for denoise servers: a request with ddserve_peer custom_params runs only
                         its causal prompt pass, pushes the KV, returns the seed and is retired (P|C|C GPU0)

  DDSERVE_ROLE=phase     an AR-mode SGLang server (causal prefill, radix prefix cache on). A request whose
                         sampling_params.custom_params carry ddserve_peer / ddserve_slots / ddserve_start
                         gets the KV of tokens [start, start + len(slots)) copied into that peer's KV pool
                         at those slots right after its prefill forward; its single output token is the seed.

See kv_ipc.py (KV export / push) and remote.py (denoise-side dispatch).
"""

import os


def role():
    return os.environ.get("DDSERVE_ROLE")
