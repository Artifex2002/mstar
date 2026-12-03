"""Captured split nodes must match independent complete image rollouts."""

from collections import Counter

import pytest
import torch
from iris_qualification import audit_replays, compare_carry, compare_decoded, reference_rollouts, reset_request
from test_iris_cuda_graphs import capture_all
from test_iris_execution import CHECKPOINT, info
from test_iris_execution import execution as _execution

from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.split_graph import WORLD_HEADS
from mstar.model.iris.split_model import IRISSplitModel

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay"),
              pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


@pytest.mark.parametrize("execution", [
    {"device": "cuda", "greedy": True, "model_cls": IRISSplitModel, "config": "iris_split.yaml"},
    {"device": "cuda", "model_cls": IRISSplitModel, "config": "iris_split.yaml"},
], indirect=True)
@torch.no_grad()
def test_split_captured_rollout_matches_fused_eager(execution, monkeypatch):
    model = IRISSplitModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    nodes = {name: execution.bind(model.get_submodule(name, device=execution.device), name)
             for name in ("image_encoder", "world_model", WORLD_HEADS, "image_decoder")}
    fused = reference.get_submodule("world_model", device=execution.device)
    fused.bind_node_state({**nodes["world_model"].state_handles, **nodes[WORLD_HEADS].state_handles})
    graphs = capture_all(execution, nodes)
    replays, expected_replays = audit_replays(graphs, monkeypatch), Counter()
    generator = torch.Generator().manual_seed(11)
    images = [{"initial_image": [torch.rand(3, 64, 64, generator=generator)]} for _ in range(3)]
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    expected = reference_rollouts(execution, nodes["image_encoder"], fused, nodes["image_decoder"], images, actions)
    actual = execution.execute_batch(nodes["image_encoder"], images, [info()] * 3, graphs=graphs["image_encoder"])
    expected_replays["image_encoder", 4, 0, None] += 1
    for row in range(3):
        compare_carry(actual[row], expected[row]["initial"], f"initial row={row}")
    count = 0
    for frame in range(20):
        for index, call in enumerate(frame_calls(frame)):
            order = [2, 0, 1] if index % 2 else [0, 1, 2]
            metadata = [info(frame, index)] * 3
            hidden = execution.execute_batch(nodes["world_model"], [
                {**actual[row], "actions": [actions[row]]} for row in order
            ], metadata, [row + 1 for row in order], graphs["world_model"], slot=count % 2)
            outputs = execution.execute_batch(nodes[WORLD_HEADS], hidden, metadata, [row + 1 for row in order],
                                              graphs[WORLD_HEADS], slot=count % 2)
            for row, output in zip(order, outputs, strict=True):
                actual[row] = output
                compare_carry(output, expected[row]["calls"][count], f"frame={frame} call={index} row={row}")
            for name in ("world_model", WORLD_HEADS):
                expected_replays[name, 4, count % 2, call.batch_key] += 1
            count += 1
        decoded = execution.execute_batch(nodes["image_decoder"], actual, [info(frame)] * 3,
                                          graphs=graphs["image_decoder"], slot=frame % 2)
        expected_replays["image_decoder", 4, frame % 2, None] += 1
        for row in range(3):
            compare_decoded(decoded[row], expected[row]["frames"][frame], f"frame={frame} row={row}")
    assert count == 342 and replays == expected_replays
    for rid in (1, 2, 3):
        assert execution.resources["world_pos"].position(rid, "epoch_0") == 339
        assert execution.resources["world_pos"].position(rid, "epoch_1") == 33

    reset_request(execution, 2)
    fresh = execution.execute_batch(nodes["image_encoder"], [images[1]], [info()], [2], graphs["image_encoder"])[0]
    expected_replays["image_encoder", 1, 0, None] += 1
    for index, call in enumerate(frame_calls(0)):
        hidden = execution.execute_batch(nodes["world_model"], [{**fresh, "actions": [actions[1]]}],
                                          [info(0, index)], [2], graphs["world_model"], slot=index % 2)
        fresh = execution.execute_batch(nodes[WORLD_HEADS], hidden, [info(0, index)], [2],
                                         graphs[WORLD_HEADS], slot=index % 2)[0]
        compare_carry(fresh, expected[1]["calls"][index], f"reused handle call={index}")
        for name in ("world_model", WORLD_HEADS):
            expected_replays[name, 1, index % 2, call.batch_key] += 1
    decoded = execution.execute_batch(nodes["image_decoder"], [fresh], [info()], [2], graphs["image_decoder"])[0]
    expected_replays["image_decoder", 1, 0, None] += 1
    compare_decoded(decoded, expected[1]["frames"][0], "reused handle")
    assert replays == expected_replays and sum(replays.values()) == 743
    print("Split: all nodes replayed, all three rows matched, 743 audited launches including handle reuse")
