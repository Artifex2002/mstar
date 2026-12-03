"""IRIS input selection, state effects, strict loading, and serialization."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from mstar.model.iris.async_model import IRISAsyncModel
from mstar.model.iris.checkpoint import inference_state, resolve_checkpoint
from mstar.model.iris.components import WorldNetwork
from mstar.model.iris.frame_model import IRISFrameModel
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.split_model import IRISSplitModel
from mstar.model.iris.submodules import WorldSubmodule


def info(frame=0, index=0):
    return SimpleNamespace(step_metadata={"iris_horizon": 20},
                           dynamic_loop_iter_counts={"rollout_loop": frame, "token_loop": index})


def signals(device="cpu"):
    return {
        "observation_tokens": [torch.arange(16, device=device)],
        "reward_class": [torch.ones(1, dtype=torch.int64, device=device)],
        "ending_class": [torch.zeros(1, dtype=torch.int64, device=device)],
        "actions": [torch.arange(20, device=device) % 4],
    }


@pytest.fixture
def node():
    return WorldSubmodule(WorldNetwork())


@pytest.mark.parametrize("frame,index,expected,span,samplers", [
    (0, 0, list(range(16)), 16, set()),
    (0, 1, [0], 1, {"observation_sampler", "reward_sampler", "ending_sampler"}),
    (0, 2, [0], 1, {"observation_sampler"}),
    (0, 17, [15], 1, set()),
    (1, 0, [1], 1, {"observation_sampler", "reward_sampler", "ending_sampler"}),
    (19, 0, list(range(16)), 16, set()),
])
def test_preparation_and_sampler_participation(node, frame, index, expected, span, samplers):
    inputs = signals()
    row = node.prepare_inputs("imagine", info(frame, index), inputs)
    assert row.input_ids.tolist() == expected
    assert row.input_seq_len == span
    assert node.get_input_sequence_len("imagine", info(frame, index), inputs).seq_len == span
    step = node.declare_step("imagine", [1], [row])
    assert set(step.state) == {"world_kv", *samplers}
    assert step.segments[0].label == ("epoch_1" if frame == 19 else "epoch_0")
    assert all(not step.state[key].apply_filters for key in samplers)
    assert all(row.tensor_inputs[name] is inputs[name][0] for name in row.tensor_inputs)


def test_metadata_only_preparation_and_invalid_schedules(node):
    assert node.prepare_inputs("imagine", info(), signals("meta")).input_ids.device.type == "meta"
    for metadata in (info(-1), info(20), info(0, 18), info(1, 17), info(True)):
        with pytest.raises(ValueError):
            node.prepare_inputs("imagine", metadata, signals())
    with pytest.raises(ValueError, match="Unknown"):
        node.prepare_inputs("other", info(), signals())
    bad = signals()
    bad["actions"] = [torch.zeros(19, dtype=torch.int64)]
    with pytest.raises(ValueError, match="shaped"):
        node.prepare_inputs("imagine", info(), bad)
    row = node.prepare_inputs("imagine", info(), signals())
    assert len(node.declare_step("imagine", [1, 2], [row, row]).segments) == 2
    with pytest.raises(ValueError, match="batch key"):
        node.declare_step("imagine", [1, 2], [row, node.prepare_inputs("imagine", info(0, 1), signals())])


def test_concrete_model_dummy_mode_and_cached_factory(monkeypatch):
    from mstar.model.iris import checkpoint

    assert not inspect.isabstract(IRISModel)
    assert IRISModel(skip_weight_loading=True).get_submodule("world_model") is None
    calls = []
    sentinel = object()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint", lambda *args: "cached.pt")
    monkeypatch.setattr(checkpoint, "load_submodule", lambda *args: calls.append(args) or sentinel)
    model = IRISModel()
    assert model.get_submodule("world_model") is sentinel
    assert model.get_submodule("world_model") is sentinel
    assert len(calls) == 1
    with pytest.raises(ValueError, match="FP32"):
        model.get_submodule("world_model", autocast_dtype=torch.float16)
    with pytest.raises(ValueError, match="Unknown"):
        model.get_submodule("unknown")


@pytest.mark.parametrize("model_cls", [IRISModel, IRISSplitModel, IRISAsyncModel, IRISFrameModel])
@pytest.mark.parametrize("checkpoint_file", [None, "local-breakout.pt"])
def test_weight_override_preserves_engine_checkpoint_hook(monkeypatch, model_cls, checkpoint_file):
    from mstar.model.base import names_checkpoint
    from mstar.model.iris import checkpoint

    resolved, loaded = [], []
    sentinel = object()
    monkeypatch.setattr(checkpoint, "resolve_checkpoint", lambda *args: resolved.append(args) or "validated.pt")
    monkeypatch.setattr(checkpoint, "load_submodule", lambda *args: loaded.append(args) or sentinel)
    model = model_cls(checkpoint_path=checkpoint_file)
    # This is the engine's startup call. The .pt input must not shadow it or
    # opt IRIS into directory-manifest prefix fingerprinting.
    assert model.checkpoint_path() is None
    assert not names_checkpoint(model)
    assert model.get_submodule("world_model") is sentinel
    assert model.get_submodule("world_model") is sentinel
    assert resolved == [(checkpoint_file, model.model_path_hf, model.cache_dir)]
    assert len(loaded) == 1 and loaded[0][0] == "validated.pt"


def test_checkpoint_refuses_corruption_and_unexpected_keys(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        resolve_checkpoint(path)
    with pytest.raises(ValueError, match="Unknown"):
        inference_state({"unexpected.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="Invalid"):
        inference_state({"tokenizer.encoder.weight": "not a tensor"})


def test_client_bytes_and_frame_rate():
    model = IRISModel()
    assert model.get_output_frame_rate() == 15
    assert len(model.postprocess(torch.zeros(1, 64, 64, 3, dtype=torch.uint8), "video_frame")) == 12288
    assert model.postprocess(torch.tensor([True]), "tensor") == b"\x01"
    assert model.postprocess(torch.tensor([1.0]), "scalar") == b"\x00\x00\x80\x3f"
    for value, modality in ((torch.zeros(3, 64, 64), "video_frame"), (torch.tensor([2.0]), "scalar"),
                            (torch.tensor([1]), "tensor")):
        with pytest.raises(ValueError):
            model.postprocess(value, modality)
