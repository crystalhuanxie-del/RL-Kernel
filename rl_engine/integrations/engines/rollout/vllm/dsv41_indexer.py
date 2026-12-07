# SPDX-License-Identifier: Apache-2.0
"""Route the pinned vLLM DSV4.1 ROCm indexer through the actor's stable Top-K.

vLLM's candidate and Top-512 kernels leave ties at the cut unspecified. Every selection
in rocm_aiter_sparse_attn_indexer is replaced by stable_topk, which the actor also uses.
gfx942 monokernel hooks, DCP merges and the MXFP4 index cache are rejected.
"""

import inspect
from contextlib import contextmanager

import torch

from rl_engine.backends.rocm.attention.v41_topk import candidate_block_ids, stable_topk

_INDEXER_ARGS = (
    "hidden_states",
    "k_cache_prefix",
    "kv_cache",
    "q_fp8",
    "k",
    "weights",
    "quant_block_size",
    "scale_fmt",
    "topk_tokens",
    "head_dim",
    "max_model_len",
    "total_seq_lens",
    "topk_indices_buffer",
    "skip_k_cache_insert",
    "compress_ratio",
    "candidate_blocks",
    "candidate_block_size",
    "candidate_write",
    "use_pcp",
    "pcp_shard_decode_requests",
    "cache_layout",
    "dcp_rank",
    "dcp_world_size",
    "cp_interleave",
)


def _local_rows(logits, starts, ends):
    """Each row's [start, end) moved to column 0, -inf elsewhere."""
    width = logits.shape[1]
    cols = torch.arange(width, device=logits.device)
    source = (starts[:, None] + cols).clamp_max(width - 1)
    rows = logits.float().gather(1, source)
    return rows.masked_fill(cols >= (ends - starts)[:, None], -torch.inf)


def _write(select, scores, k, out):
    out.fill_(-1)
    if scores.shape[1]:
        picked = select(scores, min(k, scores.shape[1]))
        out[:, : picked.shape[1]] = picked


def top_k_per_row_prefill(logits, row_starts, row_ends, indices, rows, stride0, stride1, k):
    scores = _local_rows(logits[:rows], row_starts[:rows].long(), row_ends[:rows].long())
    _write(stable_topk, scores, k, indices[:rows])


def top_k_per_row_decode(logits, next_n, seq_lens, indices, rows, stride0, stride1, k):
    logits = logits[:rows]
    if seq_lens.dim() == 2:
        ends = seq_lens.reshape(-1)[:rows].long()
    else:
        offset = torch.arange(rows, device=logits.device) % next_n
        ends = seq_lens.long().repeat_interleave(next_n)[:rows] - next_n + offset + 1
    scores = _local_rows(logits, torch.zeros_like(ends), ends.clamp_min(0))
    _write(stable_topk, scores, k, indices[:rows])


def select_candidate_blocks(logits, row_ks, row_ke, topk_blocks, block_size, out, row_repeat=1):
    rows = logits.shape[0]
    if not rows:
        return
    ends = row_ke.long().repeat_interleave(row_repeat)[:rows]
    starts = (
        torch.zeros_like(ends)
        if row_ks is None
        else row_ks.long().repeat_interleave(row_repeat)[:rows]
    )
    scores = _local_rows(logits, starts, ends)

    def select(s, k):
        return candidate_block_ids(s, (ends - starts)[:, None], k, block_size)

    _write(select, scores, topk_blocks, out)


class _Forward:
    def __init__(self, base, **overrides):
        self._base = base
        vars(self).update(overrides)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _torch_with_stable_topk():
    """`torch` for rocm_aiter_mla_sparse, with torch.ops._C's two top-k ops replaced."""
    native = _Forward(
        torch.ops._C,
        top_k_per_row_prefill=top_k_per_row_prefill,
        top_k_per_row_decode=top_k_per_row_decode,
    )
    return _Forward(torch, ops=_Forward(torch.ops, _C=native))


def _refuse(*args, **kwargs):
    raise RuntimeError("AITER indexer top-k is disabled for DSV4.1 parity")


@contextmanager
def stable_indexer_selection(vllm_config):
    """Install the stable selections for the lifetime of a rollout engine."""
    from vllm._aiter_ops import rocm_aiter_ops as aiter
    from vllm.model_executor.layers import sparse_attn_indexer as layer
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if vllm_config.kernel_config.monokernel:
        raise RuntimeError("gfx942 monokernel top-k hooks are not validated for DSV4.1 parity")
    if vllm_config.parallel_config.decode_context_parallel_size != 1:
        raise RuntimeError("DCP indexer merge is not validated for DSV4.1 parity")
    if vllm_config.attention_config.resolve_indexer_kv_dtype("fp8") != "fp8":
        raise RuntimeError("only the FP8 indexer K cache is validated for DSV4.1 parity")
    params = tuple(inspect.signature(ops.rocm_aiter_sparse_attn_indexer).parameters)
    if params != _INDEXER_ARGS:
        raise RuntimeError(f"unsupported rocm_aiter_sparse_attn_indexer ABI: {params}")

    patches = [
        (ops, "torch", _torch_with_stable_topk()),
        (layer, "_select_candidate_blocks", select_candidate_blocks),
        (aiter, "is_indexer_top_k_supported", classmethod(lambda cls, **_: False)),
        (aiter, "indexer_top_k_decode", staticmethod(_refuse)),
        (aiter, "indexer_top_k_prefill", staticmethod(_refuse)),
    ]
    originals = [(owner, name, vars(owner)[name]) for owner, name, _ in patches]
    for owner, name, value in patches:
        setattr(owner, name, value)
    try:
        yield
    finally:
        for owner, name, value in originals:
            setattr(owner, name, value)
