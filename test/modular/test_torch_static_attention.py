"""Fixed-layout attention: independent rows, masked storage, and slotted plans."""

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources import BucketKey, Segment, SlotLease, StepContext
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.attn.torch_reference import reference_attention
from mstar.engine.resources.attn.torch_static import TorchStaticPagedAttention, TorchStaticRaggedAttention
from mstar.engine.resources.kv.config import PagedKVConfig


def context(slot=0, capture=False, preplan=False):
    bucket = BucketKey("world", 2, 2, ("action",))
    ctx = StepContext((1, 2), "world", slot, capture, is_preplan=preplan, slot_lease=SlotLease(slot, bucket))
    ctx.plan_results["kv"] = {"epoch": SimpleNamespace(views=[
        SimpleNamespace(request_id=1, page_idxs=[2, 0], length=5, to_compute=1, start=0),
        SimpleNamespace(request_id=2, page_idxs=[1], length=3, to_compute=1, start=0),
    ])}
    return ctx


def manager():
    return TorchStaticPagedAttention("kv", "cpu", PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=16, page_size=4, max_seq_len=8,
    ))


def test_different_contexts_and_unwritten_nan_tail_match_independent_attention():
    resource = manager()
    cache = torch.randn(4, 2, 4, 1, 16)
    cache[0, :, 1:] = float("nan")
    q = torch.randn(2, 1, 16)
    resource.plan(AttentionStep(causal=True), context(capture=True))
    expected = torch.cat([
        reference_attention(q[:1], cache[[2, 0], 0].flatten(0, 1)[:5], cache[[2, 0], 1].flatten(0, 1)[:5], True),
        reference_attention(q[1:], cache[1, 0, :3], cache[1, 1, :3], True),
    ])
    torch.testing.assert_close(resource.run(q, "epoch", cache), expected)


def test_preplan_uses_another_slot_and_promotes_without_replacing_buffers():
    resource = manager()
    resource.plan(AttentionStep(), context(capture=True))
    original = resource._current["epoch"]
    original_indices = original.indices.clone()
    next_ctx = context(slot=1, preplan=True)
    next_ctx.plan_results["kv"]["epoch"].views[0].page_idxs = [3, 1]
    resource.plan(AttentionStep(), next_ctx)
    assert resource._current["epoch"] is original
    torch.testing.assert_close(original.indices, original_indices)
    resource.plan(AttentionStep(), context(slot=1))
    promoted = resource._current["epoch"]
    assert promoted is not original
    address = promoted.indices.data_ptr()
    resource.plan(AttentionStep(), context(slot=1))
    assert resource._current["epoch"].indices.data_ptr() == address
    assert resource.force_double_buffer


def test_padding_rows_are_finite_zero_and_bad_contexts_are_refused():
    resource = manager()
    ctx = context(capture=True)
    ctx.plan_results["kv"]["epoch"].views[1].request_id = -100
    ctx.request_ids = (1,)
    ctx.set_padded_rids((1, -100))
    cache = torch.randn(4, 2, 4, 1, 16)
    cache[0] = float("nan")
    # The real row uses page 2 alone, so NaNs exist only in masked/sink storage.
    view = ctx.plan_results["kv"]["epoch"].views[0]
    view.page_idxs, view.length = [2], 4
    resource.plan(AttentionStep(), ctx)
    output = resource.run(torch.randn(2, 1, 16), "epoch", cache)
    assert output.isfinite().all()
    assert output[1].count_nonzero() == 0
    view.start = 1
    with pytest.raises(ValueError, match="non-windowed"):
        resource.plan(AttentionStep(), ctx)


def test_ragged_uniform_rows_match_independent_reads_and_reject_layout_changes():
    resource = TorchStaticRaggedAttention(0.25, "cpu")
    ctx = context(capture=True)
    step = AttentionStep(segments=[Segment(1, "image", 3), Segment(2, "image", 3)], causal=False)
    resource.plan(step, ctx)
    q, k, v = (torch.randn(6, 2, 16) for _ in range(3))
    expected = torch.cat([reference_attention(q[:3], k[:3], v[:3], scale=0.25),
                          reference_attention(q[3:], k[3:], v[3:], scale=0.25)])
    torch.testing.assert_close(resource.run(q, k, v, "image"), expected)
    with pytest.raises(ValueError, match="layout changed"):
        resource.plan(AttentionStep(segments=[Segment(1, "image", 4)], causal=False), ctx)
