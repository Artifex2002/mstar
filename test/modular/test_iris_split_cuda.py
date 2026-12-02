"""CUDA capture/replay parity for the additional backbone/head graph boundary."""

from copy import deepcopy

import pytest
import torch
from test_iris_cuda_graphs import capture_all
from test_iris_execution import CHECKPOINT, carry, info
from test_iris_execution import execution as _execution

from mstar.model.iris.checkpoint import load_submodule
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.split_graph import WORLD_HEADS
from mstar.model.iris.split_model import IRISSplitModel

execution = _execution
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device and torch build required"),
    pytest.mark.skipif(not CHECKPOINT.is_file(), reason="Pinned Breakout checkpoint not cached"),
]


@pytest.mark.parametrize("execution", [
    {"device": "cuda", "greedy": True, "model_cls": IRISSplitModel, "config": "iris_split.yaml"},
    {"device": "cuda", "model_cls": IRISSplitModel, "config": "iris_split.yaml"},
], indirect=True)
def test_split_captured_rollout_matches_fused_eager(execution):
    device = execution.device
    backbone = execution.bind(load_submodule(CHECKPOINT, "world_backbone", 20, device), "world_model")
    heads = execution.bind(load_submodule(CHECKPOINT, WORLD_HEADS, 20, device), WORLD_HEADS)
    fused = load_submodule(CHECKPOINT, "world_model", 20, device)
    fused.bind_node_state({**backbone.state_handles, **heads.state_handles})
    graphs = capture_all(execution, {"world_model": backbone, WORLD_HEADS: heads})
    actual = [{**carry(), "observation_tokens": [(torch.arange(16) + row * 31) % 512]} for row in range(3)]
    reference = deepcopy(actual[0])
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    count = 0
    for frame in range(20):
        for index, _call in enumerate(frame_calls(frame)):
            order = [2, 0, 1] if index % 2 else [0, 1, 2]
            metadata = [info(frame, index)] * 3
            hidden = execution.execute_batch(backbone, [
                {**actual[row], "actions": [actions[row]]} for row in order
            ], metadata, [row + 1 for row in order], graphs["world_model"], slot=count % 2)
            outputs = execution.execute_batch(heads, hidden, metadata, [row + 1 for row in order],
                                              graphs[WORLD_HEADS], slot=count % 2)
            for row, output in zip(order, outputs, strict=True):
                actual[row] = output
            reference = execution.execute_batch(fused, [
                {**reference, "actions": [actions[0]]}
            ], [info(frame, index)], [4])[0]
            for name in reference:
                torch.testing.assert_close(actual[0][name][0], reference[name][0], rtol=0, atol=0)
            count += 1
    assert count == 342
