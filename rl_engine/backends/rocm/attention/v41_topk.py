# SPDX-License-Identifier: Apache-2.0
"""V4.1 Indexer selection on the item 17 stable Top-K kernel; ties go to the smaller column."""

import torch
import triton

from .indexer_topk import TritonIndexerTopKBackend

_backends = {}


def stable_topk(scores, k):
    """Best k non -inf columns of scores[..., N], ascending with -1 padding last."""
    *lead, width = scores.shape
    if scores.dtype != torch.float32 or scores.device.type != "cuda" or not torch.version.hip:
        raise ValueError("stable top-k requires FP32 scores on AMD ROCm")
    if not 0 < k <= width or (k < width and k & (k - 1)):
        raise ValueError("k must be a power of two unless it covers every column")
    flat = scores.reshape(-1, width).contiguous()
    backend = _backends.get(flat.device)
    if backend is None:
        with torch.cuda.device(flat.device):
            backend = _backends[flat.device] = TritonIndexerTopKBackend()
    lengths = torch.full((flat.shape[0],), width, dtype=torch.int32, device=flat.device)
    picked = backend.select(flat, lengths, triton.next_power_of_2(k))[:, :k]
    picked = torch.where(picked < 0, width, picked).sort(-1).values
    return torch.where(picked == width, -1, picked).reshape(*lead, k)
