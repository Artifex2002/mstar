"""Opt-in attention preserves dtype and suffix-aligned causal semantics."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from mstar.engine.resources import StepContext
from mstar.engine.resources.attn.base import AttentionManager, resolve_attn_backend
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.attn.ragged.base import RaggedAttnManager, resolve_ragged_attn_backend
from mstar.engine.resources.attn.ragged.config import RaggedAttentionConfig, RaggedAttentionSpec, RaggedAttnBackend
from mstar.engine.resources.attn.torch_reference import TorchPagedAttention, TorchRaggedAttention, reference_attention
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.step import Segment


@pytest.mark.parametrize("queries,keys,causal", [(1, 7, True), (3, 7, True), (7, 7, True), (3, 7, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_attention_matches_explicit_sdpa_mask(queries, keys, causal, dtype):
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(queries, 4, 16, dtype=dtype, generator=generator)
    k = torch.randn(keys, 2, 16, dtype=dtype, generator=generator)
    v = torch.randn(keys, 2, 16, dtype=dtype, generator=generator)
    mask = torch.arange(keys)[None, :] <= torch.arange(queries)[:, None] + keys - queries if causal else None
    expected = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.repeat_interleave(2, 1).transpose(0, 1),
        v.repeat_interleave(2, 1).transpose(0, 1), attn_mask=mask,
    ).transpose(0, 1)
    actual = reference_attention(q, k, v, causal)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)


def test_factories_are_opt_in_and_refuse_unsupported_layouts():
    device = torch.device("cpu")
    assert resolve_attn_backend(AttnBackend.AUTO, device) is AttnBackend.FLASHINFER
    assert resolve_ragged_attn_backend(RaggedAttnBackend.AUTO, device) is RaggedAttnBackend.FLASHINFER
    kv = KVSpec("kv", {"world"}, PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=16, max_seq_len=32))
    spec = AttentionSpec("attn", {"world"}, AttentionConfig(kv_cache="kv", backend=AttnBackend.TORCH))
    info = EngineResourceInfo(device=device, kv_dtype=torch.float32, dependencies={"kv": kv})
    assert isinstance(AttentionManager.build(spec, info), TorchPagedAttention)
    kv.config.layout = KVLayout.MLA
    with pytest.raises(ValueError, match="NHD"):
        AttentionManager.build(spec, info)
    ragged = RaggedAttentionSpec("image", {"encoder"}, RaggedAttentionConfig(
        num_qo_heads=1, num_kv_heads=1, head_dim=16, backend=RaggedAttnBackend.TORCH,
    ))
    assert isinstance(RaggedAttnManager.build(ragged, EngineResourceInfo(device=device)), TorchRaggedAttention)


def test_ragged_labels_and_request_segments_do_not_mix():
    manager = TorchRaggedAttention()
    segments = [Segment(1, "small", 2), Segment(2, "small", 3), Segment(1, "large", 5)]
    manager.plan(AttentionStep(segments=segments, causal=False), StepContext((1, 2), "image", 0, False))
    q, k, v = (torch.randn(5, 1, 16) for _ in range(3))
    expected = torch.cat([reference_attention(q[:2], k[:2], v[:2]),
                          reference_attention(q[2:], k[2:], v[2:])])
    torch.testing.assert_close(manager.run(q, k, v, label="small"), expected)
    torch.testing.assert_close(manager.run(q, k, v, label="large"), reference_attention(q, k, v))
    assert not manager.can_capture()
    with pytest.raises(ValueError, match="eager-only"):
        manager.plan(AttentionStep(), StepContext((1,), "image", 0, True))


def test_paged_plan_owns_its_index_tensors():
    manager = TorchPagedAttention("kv", torch.device("cpu"))
    pages = [2, 0]
    ctx = StepContext((1,), "world", 0, False)
    ctx.plan_results["kv"] = {
        "epoch": SimpleNamespace(views=[SimpleNamespace(page_idxs=pages, length=5, to_compute=1)])
    }
    manager.plan(AttentionStep(causal=True), ctx)
    pages[:] = [1, 1]
    cache = torch.randn(3, 2, 4, 1, 16)
    q = torch.randn(1, 1, 16)
    selected = cache[[2, 0]]
    expected = reference_attention(q, selected[:, 0].flatten(0, 1)[:5], selected[:, 1].flatten(0, 1)[:5], True)
    torch.testing.assert_close(manager.run(q, label="epoch", kv_cache_layer=cache), expected)
    assert not manager.can_capture()
    with pytest.raises(ValueError, match="eager-only"):
        manager.plan(AttentionStep(), StepContext((1,), "world", 0, True))
