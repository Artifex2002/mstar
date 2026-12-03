"""Captured async snapshots must survive a full producer-before-consumer backlog."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from iris_qualification import audit_replays, compare_carry, compare_decoded, reference_rollouts, reset_request
from test_iris_cuda_graphs import capture_all
from test_iris_execution import CHECKPOINT, info
from test_iris_execution import execution as _execution

from mstar.model.iris.async_model import DECODE_WALK, FRAME_STREAMS, IRISAsyncModel
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.streaming.stream_buffer import StreamChunkInfo

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay"),
              pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


def chunk_metadata(offset, final=False, count=1):
    return SimpleNamespace(stream_chunks={
        name: StreamChunkInfo(offset, 0, count, final) for name in FRAME_STREAMS
    })


@pytest.mark.parametrize("execution", [
    {"device": "cuda", "greedy": True, "model_cls": IRISAsyncModel, "config": "iris_async.yaml"},
    {"device": "cuda", "model_cls": IRISAsyncModel, "config": "iris_async.yaml"},
], indirect=True)
@torch.no_grad()
def test_captured_producer_snapshots_survive_a_decoder_backlog(execution, monkeypatch):
    model = IRISAsyncModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    nodes = {name: execution.bind(model.get_submodule(name, device=execution.device), name)
             for name in ("image_encoder", "world_model", "image_decoder")}
    fused = execution.bind(reference.get_submodule("world_model", device=execution.device), "world_model")
    serial_decoder = execution.bind(reference.get_submodule("image_decoder", device=execution.device), "image_decoder")
    graphs = capture_all(execution, nodes)
    replays, expected_replays = audit_replays(graphs, monkeypatch), Counter()
    generator = torch.Generator().manual_seed(11)
    images = [{"initial_image": [torch.rand(3, 64, 64, generator=generator)]} for _ in range(3)]
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    expected = reference_rollouts(execution, nodes["image_encoder"], fused, serial_decoder, images, actions)
    actual = execution.execute_batch(nodes["image_encoder"], images, [info()] * 3, graphs=graphs["image_encoder"])
    expected_replays["image_encoder", 4, 0, None] += 1
    queued, calls = [], 0
    for frame in range(20):
        for index, call in enumerate(frame_calls(frame)):
            order = [2, 0, 1] if index % 2 else [0, 1, 2]
            outputs = execution.execute_batch(nodes["world_model"], [
                {**actual[row], "actions": [actions[row]]} for row in order
            ], [info(frame, index)] * 3, [row + 1 for row in order], graphs["world_model"], slot=calls % 2)
            for row, output in zip(order, outputs, strict=True):
                actual[row] = output
                compare_carry(output, expected[row]["calls"][calls], f"frame={frame} call={index} row={row}")
                stop = nodes["world_model"].check_stop(row + 1, info(frame, index), output)
                assert set(stop.withheld) == (set() if index == len(frame_calls(frame)) - 1 else set(FRAME_STREAMS))
            expected_replays["world_model", 4, calls % 2, call.batch_key] += 1
            calls += 1
        # Keep the engine's snapshots themselves: subsequent replays must not overwrite them.
        queued.append([{name: row[name] for name in FRAME_STREAMS} for row in actual])
    assert calls == 342
    for frame, inputs in enumerate(queued):
        metadata = chunk_metadata(frame, final=frame == 19)
        fwd = replace(info(frame), graph_walk=DECODE_WALK)
        decoded = execution.execute_batch(nodes["image_decoder"], inputs, [fwd] * 3, [1, 2, 3],
                                          graphs["image_decoder"], slot=frame % 2, input_metadata=[metadata] * 3)
        expected_replays["image_decoder", 4, frame % 2, None] += 1
        for row in range(3):
            compare_decoded(decoded[row], expected[row]["frames"][frame], f"delayed frame={frame} row={row}")
    assert nodes["image_decoder"].prepare_inputs(DECODE_WALK, replace(info(), graph_walk=DECODE_WALK), {},
                                                input_metadata=chunk_metadata(20, final=True, count=0)) is None
    assert replays == expected_replays

    reset_request(execution, 2)
    fresh = execution.execute_batch(nodes["image_encoder"], [images[1]], [info()], [2], graphs["image_encoder"])[0]
    expected_replays["image_encoder", 1, 0, None] += 1
    for index, call in enumerate(frame_calls(0)):
        fresh = execution.execute_batch(nodes["world_model"], [{**fresh, "actions": [actions[1]]}],
                                         [info(0, index)], [2], graphs["world_model"], slot=index % 2)[0]
        compare_carry(fresh, expected[1]["calls"][index], f"reused handle call={index}")
        expected_replays["world_model", 1, index % 2, call.batch_key] += 1
    decoded = execution.execute_batch(nodes["image_decoder"], [{name: fresh[name] for name in FRAME_STREAMS}],
                                      [replace(info(), graph_walk=DECODE_WALK)], [2], graphs["image_decoder"],
                                      input_metadata=[chunk_metadata(0)])[0]
    expected_replays["image_decoder", 1, 0, None] += 1
    compare_decoded(decoded, expected[1]["frames"][0], "reused handle")
    assert replays == expected_replays and sum(replays.values()) == 383
    print("Async: 20 queued frames per row survived later replays; FIFO, terminal flush and handle reuse passed")
