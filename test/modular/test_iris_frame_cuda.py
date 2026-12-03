"""Frame scheduling with real captured regions must match fused eager IRIS."""

from collections import Counter
from copy import deepcopy

import pytest
import torch
from test_iris_execution import CHECKPOINT, info
from test_iris_execution import execution as _execution
from test_iris_frame import audit_region_replays, regions

from mstar.model.iris.frame_model import IRISFrameModel, _region_name
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture"),
              pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


@pytest.mark.parametrize("execution", [{"device": "cuda", "greedy": True}, {"device": "cuda"}], indirect=True)
@torch.no_grad()
def test_frame_regions_capture_all_buckets_and_match_token_scheduling(execution, monkeypatch):
    model = IRISFrameModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    frame = execution.bind(model.get_submodule("world_model", device=execution.device), "world_model")
    token = execution.bind(reference.get_submodule("world_model", device=execution.device), "world_model")
    encoder = execution.bind(model.get_submodule("image_encoder", device=execution.device), "image_encoder")
    decoder = execution.bind(model.get_submodule("image_decoder", device=execution.device), "image_decoder")
    runners = regions(execution, frame, capture=True)
    assert len(runners) == 36
    replays = audit_region_replays(runners, monkeypatch)
    generator = torch.Generator().manual_seed(11)
    images = [{"initial_image": [torch.rand(3, 64, 64, generator=generator)]} for _ in range(3)]
    actual = execution.execute_batch(encoder, images, [info()] * 3)
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]

    def reset(rid):
        execution.runner.remove_request(rid)
        execution.runner.ingest_request(rid, deepcopy(execution.request_configs))

    # Keep reference rollouts sequential: six simultaneous 20-frame KV histories
    # would change the matched 128-page deployment's admission requirements.
    expected_rows = []
    for row in range(3):
        reset(4)
        target = execution.execute_batch(encoder, [images[row]], [info()], [4])[0]
        for name in WORLD_CARRY:
            torch.testing.assert_close(actual[row][name][0], target[name][0], rtol=0, atol=0)
        expected = []
        for index in range(20):
            for call_index in range(len(frame_calls(index))):
                target = execution.execute_batch(token, [{**target, "actions": [actions[row]]}],
                                                  [info(index, call_index)], [4])[0]
            decoded = execution.execute_batch(decoder, [target], [info(index)], [4])[0]
            expected.append({name: values[0].cpu().clone() for name, values in decoded.items()})
        expected_rows.append(expected)

    def compare(row, index, codes, pixels):
        expected = expected_rows[row][index]
        for name in WORLD_CARRY:
            torch.testing.assert_close(codes[name][0].cpu(), expected[name], rtol=0, atol=0,
                                       msg=f"frame={index} row={row} output={name}")
        for name in ("reward", "ending"):
            torch.testing.assert_close(pixels[name][0].cpu(), expected[name], rtol=0, atol=0)
        error = (pixels["frames"][0].cpu().float() - expected["frames"].float()).abs().max()
        assert error <= 1, (row, index, float(error))

    expected_replays = Counter()
    for index in range(20):
        for runner in runners.values():
            runner.set_slot(index % 2)
        order = [2, 0, 1] if index % 2 else [0, 1, 2]
        output = execution.execute_batch(frame, [{**actual[row], "actions": [actions[row]]} for row in order],
                                         [info(index)] * 3, [row + 1 for row in order], piecewise_runners=runners)
        for row, produced in zip(order, output, strict=True):
            actual[row] = produced
        decoded = execution.execute_batch(decoder, actual, [info(index)] * 3)
        for row in range(3):
            compare(row, index, actual[row], decoded[row])
        expected_replays.update((_region_name(call), 4, index % 2) for call in frame_calls(index))
    assert replays == expected_replays and sum(replays.values()) == 342
    for rid in (1, 2, 3):
        assert execution.resources["world_pos"].position(rid, "epoch_0") == 339
        assert execution.resources["world_pos"].position(rid, "epoch_1") == 33

    # Recycled handles must not inherit the previous rollout's KV or RNG state.
    reset(2)
    fresh = execution.execute_batch(encoder, [images[1]], [info()], [2])[0]
    for runner in runners.values():
        runner.set_slot(1)
    fresh = execution.execute_batch(frame, [{**fresh, "actions": [actions[1]]}], [info()], [2],
                                     piecewise_runners=runners)[0]
    decoded = execution.execute_batch(decoder, [fresh], [info()], [2])[0]
    compare(1, 0, fresh, decoded)
    expected_replays.update((_region_name(call), 1, 1) for call in frame_calls(0))
    assert replays == expected_replays and sum(replays.values()) == 360
    assert execution.resources["world_pos"].position(2, "epoch_0") == 33
    assert execution.resources["world_pos"].position(2, "epoch_1") == 0
    print("Frame acceptance: 216 region graphs, 342 padded replays + 18 reused-handle replays; no eager fallback")
