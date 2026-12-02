"""Real engine capture/replay acceptance, runnable through the Colab notebook."""

from copy import deepcopy

import pytest
import torch
from test_iris_execution import CHECKPOINT, info
from test_iris_execution import execution as _execution

from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner
from mstar.engine.fp32_precision import fp32_precision_scope, node_fp32_precision
from mstar.engine.resources import StepRunner
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls

execution = _execution
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture"),
              pytest.mark.gpu_exclusive, pytest.mark.timeout(900)]


def capture_all(execution, nodes):
    groups = JointGroups(CommGroup.trivial(), CommGroup.trivial(), CommGroup.trivial())
    graphs = {}
    for name, module in nodes.items():
        selected = {key: resource for key, resource in execution.resources.items()
                    if name in execution.specs[key].nodes}
        runner = AcceleratorGraphRunner(
            name, module, selected, StepRunner(selected), execution.device, None, groups, 2, head_shards=1,
        )
        # Plans outlive capture and are updated outside the forward's grad scope.
        # Keep normal tensors, as in Engine.warmup; inference tensors reject those updates.
        with torch.no_grad(), fp32_precision_scope(node_fp32_precision(name, module)):
            runner.warmup_and_capture(None)
        expected = sum(len(config.capture_batch_sizes) for config in runner.capture_configs)
        assert len(runner._buckets) == expected and not runner.dropped_buckets, (
            name, expected, len(runner._buckets), runner.dropped_buckets,
        )
        print(f"{name}: {expected} capture buckets, {runner._num_slots} slots each; no dropped buckets")
        graphs[name] = runner
    # Production warms up before ingest. The fixture also supports eager tests,
    # so its requests existed before capture allocated sampler masters. Re-ingest
    # now, through the normal lifecycle, so real rows don't read default scalars.
    execution.reset_requests()
    return graphs


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached")
@pytest.mark.parametrize("execution", [{"device": "cuda", "greedy": True}, {"device": "cuda"}], indirect=True)
def test_official_weights_replay_all_phases_padding_turnover_and_refresh(execution):
    model = IRISModel(checkpoint_path=str(CHECKPOINT))
    nodes = {name: execution.bind(model.get_submodule(name, device=execution.device), name)
             for name in ("image_encoder", "world_model", "image_decoder")}
    graphs = capture_all(execution, nodes)
    generator = torch.Generator().manual_seed(11)
    images = [{"initial_image": [torch.rand(3, 64, 64, generator=generator)]} for _ in range(3)]
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    batched = execution.execute_batch(nodes["image_encoder"], images, [info()] * 3,
                                      graphs=graphs["image_encoder"])
    reference = execution.execute_batch(nodes["image_encoder"], [images[0]], [info()], [4])[0]
    for name in reference:
        context = f"initial encoder output {name}"
        torch.testing.assert_close(batched[0][name][0], reference[name][0], rtol=0, atol=0,
                                   msg=lambda message, context=context: f"{context}:\n{message}")
    seen_keys, used_slots = set(), set()
    calls = 0
    for frame in range(20):
        for index, call in enumerate(frame_calls(frame)):
            order = [2, 0, 1] if index % 2 else [0, 1, 2]
            outputs = execution.execute_batch(nodes["world_model"], [
                {**batched[row], "actions": [actions[row]]} for row in order
            ], [info(frame, index)] * 3, [row + 1 for row in order], graphs["world_model"], slot=calls % 2)
            for row, output in zip(order, outputs, strict=True):
                batched[row] = output
            reference = execution.execute_batch(nodes["world_model"], [
                {**reference, "actions": [actions[0]]}
            ], [info(frame, index)], [4])[0]
            for name in reference:
                context = f"frame={frame} call={index} kind={call.kind} slot={calls % 2} rid=1 output={name}"
                torch.testing.assert_close(
                    batched[0][name][0], reference[name][0], rtol=0, atol=0,
                    msg=lambda message, context=context: f"{context}:\n{message}",
                )
            seen_keys.add(call.batch_key)
            used_slots.add(calls % 2)
            calls += 1
        decoded = execution.execute_batch(nodes["image_decoder"], batched, [info(frame)] * 3,
                                          graphs=graphs["image_decoder"], slot=frame % 2)
        single = execution.execute_batch(nodes["image_decoder"], [reference], [info(frame)], [4])[0]
        assert (decoded[0]["frames"][0].float() - single["frames"][0].float()).abs().max() <= 1
    assert calls == 342 and len(seen_keys) == 36 and used_slots == {0, 1}
    for rid in (2, 4):
        execution.runner.remove_request(rid)
        execution.runner.ingest_request(rid, deepcopy(execution.request_configs))
    # Recycle request handles after KV/sampler teardown and start a fresh request in the same graphs.
    fresh = execution.execute_batch(nodes["image_encoder"], [images[1]], [info()], [2], graphs["image_encoder"])[0]
    independent = execution.execute_batch(nodes["image_encoder"], [images[1]], [info()], [4])[0]
    for index in range(len(frame_calls(0))):
        fresh = execution.execute_batch(nodes["world_model"], [{**fresh, "actions": [actions[1]]}],
                                        [info(0, index)], [2], graphs["world_model"], slot=index % 2)[0]
        independent = execution.execute_batch(nodes["world_model"], [{**independent, "actions": [actions[1]]}],
                                              [info(0, index)], [4])[0]
        for name in fresh:
            torch.testing.assert_close(fresh[name][0], independent[name][0], rtol=0, atol=0)
