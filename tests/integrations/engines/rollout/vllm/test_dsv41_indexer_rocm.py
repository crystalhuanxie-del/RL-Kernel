# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def require_rocm():
    if not torch.version.hip or not torch.cuda.is_available():
        if os.environ.get("RLK_REQUIRE_ROCM") == "1":
            pytest.fail("ROCm GPU required")
        pytest.skip("ROCm GPU required")


def _ties(rows, width, seed):
    torch.manual_seed(seed)
    return torch.randint(-3, 4, (rows, width), device="cuda").float()


def test_decode_matches_actor_selection():
    from rl_engine.backends.rocm.attention.v41_topk import stable_topk
    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import top_k_per_row_decode

    next_n, width, k = 2, 3000, 512
    logits = _ties(6, width, 7)
    seq_lens = torch.tensor([3000, 700, 1], device="cuda", dtype=torch.int32)
    out = torch.empty((6, k), device="cuda", dtype=torch.int32)
    top_k_per_row_decode(logits, next_n, seq_lens, out, 6, width, 1, k)
    for row in range(6):
        end = max(int(seq_lens[row // next_n]) - next_n + row % next_n + 1, 0)
        expected = torch.full((k,), -1, device="cuda", dtype=torch.int32)
        if end:
            picked = stable_topk(logits[row : row + 1, :end].contiguous(), min(k, end))[0]
            expected[: picked.numel()] = picked
        assert torch.equal(out[row], expected), row


def test_prefill_is_row_local():
    from rl_engine.backends.rocm.attention.v41_topk import stable_topk
    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import top_k_per_row_prefill

    width, k = 1024, 512
    logits = _ties(3, width, 11)
    starts = torch.tensor([0, 100, 900], device="cuda", dtype=torch.int32)
    ends = torch.tensor([1024, 700, 1000], device="cuda", dtype=torch.int32)
    out = torch.empty((3, k), device="cuda", dtype=torch.int32)
    top_k_per_row_prefill(logits, starts, ends, out, 3, width, 1, k)
    for row in range(3):
        s, e = int(starts[row]), int(ends[row])
        picked = stable_topk(logits[row : row + 1, s:e].contiguous(), min(k, e - s))[0]
        assert torch.equal(out[row, : picked.numel()], picked)
        assert bool((out[row, picked.numel() :] == -1).all())


def test_candidate_blocks_match_actor_mask():
    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import select_candidate_blocks
    from rl_engine.models.deepseek_v41.attention import candidate_blocks

    block, topk = 8, 16
    logits = _ties(4, 512, 13)
    ends = torch.tensor([512, 300, 9, 1], device="cuda", dtype=torch.int32)
    out = torch.empty((4, topk), device="cuda", dtype=torch.int32)
    select_candidate_blocks(logits, None, ends, topk, block, out)
    for row in range(4):
        end = int(ends[row])
        scores = logits[row : row + 1, :end]
        mask = candidate_blocks(scores, torch.tensor([[end]], device="cuda"), topk, block)[0]
        ids = out[row][out[row] >= 0]
        assert torch.equal(ids, ids.sort().values)
        expected = torch.zeros(end, device="cuda", dtype=torch.bool)
        for i in ids.tolist():
            expected[i * block : (i + 1) * block] = True
        assert torch.equal(mask, expected), row


def test_installs_and_restores_on_pinned_vllm():
    pytest.importorskip("vllm.v1.attention.ops.rocm_aiter_mla_sparse")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers import sparse_attn_indexer as layer
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer

    config = SimpleNamespace(
        kernel_config=SimpleNamespace(monokernel=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda default: default),
    )
    before = (ops.torch, layer._select_candidate_blocks)
    aiter_before = dict(vars(rocm_aiter_ops))
    with dsv41_indexer.stable_indexer_selection(config):
        assert ops.torch.ops._C.top_k_per_row_decode is dsv41_indexer.top_k_per_row_decode
        assert ops.torch.ops._C.top_k_per_row_prefill is dsv41_indexer.top_k_per_row_prefill
        assert ops.torch.float32 is torch.float32
        assert layer._select_candidate_blocks is dsv41_indexer.select_candidate_blocks
        assert not rocm_aiter_ops.is_indexer_top_k_supported(is_prefill=False)
        with pytest.raises(RuntimeError):
            rocm_aiter_ops.indexer_top_k_decode()
    assert (ops.torch, layer._select_candidate_blocks) == before
    assert dict(vars(rocm_aiter_ops)) == aiter_before


@pytest.mark.parametrize(
    "field,value",
    [
        ("kernel_config", SimpleNamespace(monokernel=True)),
        ("parallel_config", SimpleNamespace(decode_context_parallel_size=2)),
        ("attention_config", SimpleNamespace(resolve_indexer_kv_dtype=lambda default: "mxfp4")),
    ],
)
def test_unvalidated_modes_fail_closed(field, value):
    pytest.importorskip("vllm.v1.attention.ops.rocm_aiter_mla_sparse")
    from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer

    config = SimpleNamespace(
        kernel_config=SimpleNamespace(monokernel=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda default: default),
    )
    setattr(config, field, value)
    with pytest.raises(RuntimeError):
        with dsv41_indexer.stable_indexer_selection(config):
            pass


def test_vllm_kernel_agrees_without_ties():
    pytest.importorskip("vllm._C")
    import vllm._custom_ops  # noqa: F401

    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import top_k_per_row_decode

    torch.manual_seed(3)
    rows, width, k = 4, 4096, 512
    logits = torch.randperm(rows * width, device="cuda").float().reshape(rows, width)
    seq_lens = torch.tensor([4096, 2000, 600, 100], device="cuda", dtype=torch.int32)
    ours = torch.empty((rows, k), device="cuda", dtype=torch.int32)
    theirs = torch.empty_like(ours)
    top_k_per_row_decode(logits, 1, seq_lens, ours, rows, width, 1, k)
    torch.ops._C.top_k_per_row_decode(logits, 1, seq_lens, theirs, rows, width, 1, k)
    for row in range(rows):
        assert set(ours[row].tolist()) == set(theirs[row].tolist()), row
