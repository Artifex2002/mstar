"""Captured async outputs must remain valid while the producer runs ahead."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_iris_cuda_graphs import capture_all
from test_iris_execution import CHECKPOINT, carry, info
from test_iris_execution import execution as _execution

from mstar.model.iris.async_model import DECODE_WALK, FRAME_STREAMS, IRISAsyncModel
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.streaming.stream_buffer import StreamChunkInfo

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture"),
              pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


@pytest.mark.parametrize("execution", [{"device": "cuda", "greedy": True}, {"device": "cuda"}], indirect=True)
def test_captured_producer_snapshots_survive_a_decoder_backlog(execution):
    model = IRISAsyncModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    nodes = {name: execution.bind(model.get_submodule(name, device=execution.device), name)
             for name in ("world_model", "image_decoder")}
    fused = execution.bind(reference.get_submodule("world_model", device=execution.device), "world_model")
    serial_decoder = execution.bind(reference.get_submodule("image_decoder", device=execution.device), "image_decoder")
    graphs = capture_all(execution, nodes)
    actual = [carry() for _ in range(3)]
    target = carry()
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    queued, expected = [], []
    calls = 0
    for frame in range(20):
        for index in range(len(frame_calls(frame))):
            order = [2, 0, 1] if index % 2 else [0, 1, 2]
            outputs = execution.execute_batch(nodes["world_model"], [
                {**actual[row], "actions": [actions[row]]} for row in order
            ], [info(frame, index)] * 3, [row + 1 for row in order], graphs["world_model"], slot=calls % 2)
            for row, output in zip(order, outputs, strict=True):
                actual[row] = output
            target = execution.execute_batch(fused, [{**target, "actions": [actions[0]]}],
                                              [info(frame, index)], [4])[0]
            for name in WORLD_CARRY:
                torch.testing.assert_close(actual[0][name][0], target[name][0], rtol=0, atol=0)
            stop = nodes["world_model"].check_stop(1, info(frame, index), actual[0])
            final = index == len(frame_calls(frame)) - 1
            assert set(stop.withheld) == (set() if final else set(FRAME_STREAMS))
            calls += 1
        # Retain the engine's actual output views, without a test-side clone.
        queued.append([{name: row[name] for name in FRAME_STREAMS} for row in actual])
        expected.append(execution.execute_batch(serial_decoder, [target], [info(frame)], [4])[0])
    assert calls == 342
    for frame, inputs in enumerate(queued):
        metadata = SimpleNamespace(stream_chunks={
            name: StreamChunkInfo(frame, 0, 1, frame == 19) for name in FRAME_STREAMS
        })
        fwd = replace(info(frame), graph_walk=DECODE_WALK)
        decoded = execution.execute_batch(nodes["image_decoder"], inputs, [fwd] * 3, [1, 2, 3],
                                          graphs["image_decoder"], slot=frame % 2, input_metadata=[metadata] * 3)
        for name in ("reward", "ending"):
            torch.testing.assert_close(decoded[0][name][0], expected[frame][name][0], rtol=0, atol=0)
        assert (decoded[0]["frames"][0].float() - expected[frame]["frames"][0].float()).abs().max() <= 1
