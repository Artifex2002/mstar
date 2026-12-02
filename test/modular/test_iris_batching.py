"""IRIS compatible-row batching and the three-way capture-key contract."""

from types import SimpleNamespace

import pytest
import torch
from test_iris_execution import (
    carry,
    info,
)
from test_iris_execution import execution as _execution

from mstar.model.iris.components import Tokenizer, WorldNetwork
from mstar.model.iris.config import IRISConfig
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.submodules import ImageSubmodule, WorldSubmodule

execution = _execution


def signals(row):
    return {**carry(), "observation_tokens": [(torch.arange(16) + row * 31) % 512],
            "actions": [(torch.arange(20) + row) % 4]}


@pytest.mark.parametrize("bad", [True, 0, -1, 2.5])
def test_invalid_batch_limit(bad):
    with pytest.raises(ValueError, match="max_batch_size"):
        IRISConfig(max_batch_size=bad)


def test_capture_keys_agree_and_ignore_request_context_length():
    node = WorldSubmodule(WorldNetwork())
    batch = SimpleNamespace(graph_walk="imagine")
    a = node.prepare_inputs("imagine", info(0, 1), signals(0))
    b = node.prepare_inputs("imagine", info(1, 0), signals(1))
    assert node.can_batch(batch, [a, b])
    assert node.split_batches_by_capture_key("imagine")
    assert node.cg_key_info("imagine", {1: info(0, 1), 2: info(1, 0)}) == a.resource_step_info.batch_key
    assert not node.can_batch(batch, [a, node.prepare_inputs("imagine", info(), signals(1))])
    assert node.cg_key_info("imagine", {1: info()}, {
        1: SimpleNamespace(dynamic_loop_iter_counts={"rollout_loop": 0, "token_loop": 1}),
    }) == a.resource_step_info.batch_key
    configs = node.get_accelerator_graph_configs("cpu")
    assert len(configs) == 36
    for config in configs:
        rows = config.get_node_inputs(3, 3 * config.single_request_inputs.input_seq_len)
        step = node.declare_step("imagine", [1, 2, 3], rows)
        assert config.additional_key_info == step.cg_key_info == rows[0].resource_step_info.batch_key
        assert config.capture_batch_sizes == [1, 2, 4]
        assert config.compile is False
        assert config.input_seq_dims["tokens"] == 0
    assert not WorldSubmodule(WorldNetwork(), enable_cuda_graphs=False).get_accelerator_graph_configs("cpu")


def test_batched_world_matches_independent_rows_and_reordered_state(execution):
    node = execution.bind(WorldSubmodule(WorldNetwork()), "world_model")
    batched, independent = [signals(0), signals(1)], [signals(0), signals(1)]
    # Bring one request a frame ahead, then batch compatible phases at different KV lengths.
    for index in range(len(frame_calls(0))):
        for rid, rows in ((1, batched), (3, independent)):
            rows[0] = {**execution.execute_batch(node, [rows[0]], [info(0, index)], [rid])[0],
                       "actions": signals(0)["actions"]}
    for index in range(len(frame_calls(0))):
        if index == 0:
            for rid, rows in ((2, batched), (4, independent)):
                rows[1] = {**execution.execute_batch(node, [rows[1]], [info(0, 0)], [rid])[0],
                           "actions": signals(1)["actions"]}
            continue
        metadata = [info(1, index - 1), info(0, index)]
        # Reverse row order every other step; identities still own the same KV and positions.
        order = [1, 0] if index % 2 else [0, 1]
        result = execution.execute_batch(node, [batched[i] for i in order], [metadata[i] for i in order],
                                         [i + 1 for i in order])
        for row, output in zip(order, result, strict=True):
            single = execution.execute_batch(node, [independent[row]], [metadata[row]], [row + 3])[0]
            for name in output:
                torch.testing.assert_close(output[name][0], single[name][0])
            batched[row] = {**output, "actions": signals(row)["actions"]}
            independent[row] = {**single, "actions": signals(row)["actions"]}
    assert execution.resources["world_pos"].position(1, "epoch_0") == 50
    assert execution.resources["world_pos"].position(2, "epoch_0") == 33


def test_image_batches_match_single_rows(execution):
    tokenizer = Tokenizer()
    images = [{"initial_image": [torch.rand(3, 64, 64)]} for _ in range(3)]
    encoder = execution.bind(ImageSubmodule(tokenizer), "image_encoder")
    decoder = execution.bind(ImageSubmodule(tokenizer, decode=True), "image_decoder")
    codes = execution.execute_batch(encoder, images, [info()] * 3)
    frames = execution.execute_batch(decoder, codes, [info()] * 3)
    for row in range(3):
        single_codes = execution.execute(encoder, images[row], info())
        torch.testing.assert_close(codes[row]["observation_tokens"][0], single_codes["observation_tokens"][0])
        single = execution.execute(decoder, codes[row], info())
        assert (frames[row]["frames"][0].float() - single["frames"][0].float()).abs().max() <= 1
