"""Frame scheduling with real captured regions must match fused eager IRIS."""

import pytest
import torch
from test_iris_execution import CHECKPOINT, carry, info
from test_iris_execution import execution as _execution
from test_iris_frame import regions

from mstar.model.iris.frame_model import IRISFrameModel
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture"),
              pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


@pytest.mark.parametrize("execution", [{"device": "cuda", "greedy": True}, {"device": "cuda"}], indirect=True)
@torch.inference_mode()
def test_frame_regions_capture_all_buckets_and_match_token_scheduling(execution):
    model = IRISFrameModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    frame = execution.bind(model.get_submodule("world_model", device=execution.device), "world_model")
    token = execution.bind(reference.get_submodule("world_model", device=execution.device), "world_model")
    decoder = execution.bind(model.get_submodule("image_decoder", device=execution.device), "image_decoder")
    runners = regions(execution, frame, capture=True)
    assert len(runners) == 36
    actual, target = [carry() for _ in range(3)], carry()
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    for index in range(20):
        for runner in runners.values():
            runner.set_slot(index % 2)
        order = [2, 0, 1] if index % 2 else [0, 1, 2]
        output = execution.execute_batch(frame, [{**actual[row], "actions": [actions[row]]} for row in order],
                                         [info(index)] * 3, [row + 1 for row in order], piecewise_runners=runners)
        for row, produced in zip(order, output, strict=True):
            actual[row] = produced
        for call_index in range(len(frame_calls(index))):
            target = execution.execute_batch(token, [{**target, "actions": [actions[0]]}],
                                              [info(index, call_index)], [4])[0]
        for name in WORLD_CARRY:
            torch.testing.assert_close(actual[0][name][0], target[name][0], rtol=0, atol=0)
        decoded = execution.execute_batch(decoder, actual, [info(index)] * 3)
        expected = execution.execute_batch(decoder, [target], [info(index)], [4])[0]
        assert (decoded[0]["frames"][0].float() - expected["frames"][0].float()).abs().max() <= 1
