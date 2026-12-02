"""Control the split experiment against the fused IRIS path and real resources."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
import yaml
from rust_runtime import Inboxes
from test_iris_execution import CHECKPOINT, carry, info
from test_iris_execution import execution as _execution
from test_iris_graph_runtime import _Rollout

from mstar.engine.state import Sampler
from mstar.model.iris.components import WorldBackbone, WorldHeads, WorldNetwork
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.split_graph import BACKBONE_CARRY, WORLD_HEADS, WORLD_HIDDEN
from mstar.model.iris.split_model import IRISSplitModel
from mstar.model.iris.split_submodules import WorldBackboneSubmodule, WorldHeadsSubmodule
from mstar.model.iris.submodules import WorldSubmodule

execution = _execution
ROOT = Path(__file__).resolve().parents[2]
SPLIT = {"device": "cpu", "model_cls": IRISSplitModel, "config": "iris_split.yaml"}


def test_configs_and_declarations_change_only_segmentation():
    baseline = yaml.safe_load((ROOT / "configs/iris.yaml").read_text())
    split = yaml.safe_load((ROOT / "configs/iris_split.yaml").read_text())
    assert baseline.pop("model") == "iris"
    assert split.pop("model") == "iris_split"
    assert split["node_groups"][0]["node_names"].pop(2) == WORLD_HEADS
    assert baseline == split
    fused, split_model = IRISModel(), IRISSplitModel()
    for original, alternative in zip(fused.declare_state(), split_model.declare_state(), strict=True):
        if isinstance(original, Sampler):
            assert alternative.nodes == frozenset({WORLD_HEADS})
            assert alternative.name == original.name
            assert alternative.vocab_size == original.vocab_size
        else:
            assert alternative == original
    assert fused.get_request_resource_configs([], [], {"iris_horizon": 20}) == (
        split_model.get_request_resource_configs([], [], {"iris_horizon": 20})
    )
    assert IRISSplitModel(skip_weight_loading=True).get_submodule(WORLD_HEADS) is None


def test_weights_are_partitioned_without_duplication():
    network = WorldNetwork()
    backbone, heads = WorldBackbone(network), WorldHeads(network)
    assert not (set(backbone.state_dict()) & set(heads.state_dict()))
    assert set(network.state_dict()) == set(backbone.state_dict()) | set(heads.state_dict())
    for part in (backbone, heads):
        for name, value in part.state_dict().items():
            assert value.data_ptr() == network.state_dict()[name].data_ptr()


@pytest.mark.parametrize("execution", [SPLIT], indirect=True)
@pytest.mark.parametrize("cached_weights", [False, True])
def test_twenty_frame_batched_rollout_matches_fused(execution, cached_weights):
    if cached_weights and not CHECKPOINT.is_file():
        pytest.skip("Pinned Breakout checkpoint is not cached")
    if cached_weights:
        split_model = IRISSplitModel(checkpoint_path=str(CHECKPOINT))
        backbone = split_model.get_submodule("world_model")
        heads = split_model.get_submodule(WORLD_HEADS)
        assert heads is split_model.get_submodule(WORLD_HEADS)
        fused = IRISModel(checkpoint_path=str(CHECKPOINT)).get_submodule("world_model")
    else:
        network = WorldNetwork()
        fused = WorldSubmodule(deepcopy(network))
        backbone, heads = WorldBackboneSubmodule(WorldBackbone(network)), WorldHeadsSubmodule(WorldHeads(network))
    backbone = execution.bind(backbone, "world_model")
    heads = execution.bind(heads, WORLD_HEADS)
    # The reference fused node uses the union of the same real state handles on independent request rows.
    fused.bind_node_state({**backbone.state_handles, **heads.state_handles})
    fused.eval()
    actual = [{**carry(), "observation_tokens": [(torch.arange(16) + row * 31) % 512]} for row in range(2)]
    expected = deepcopy(actual)
    actions = [(torch.arange(20) + row) % 4 for row in range(2)]
    for frame in range(20):
        for index, call in enumerate(frame_calls(frame)):
            order = [1, 0] if index % 2 else [0, 1]
            metadata = [info(frame, index)] * 2
            hidden = execution.execute_batch(backbone, [
                {**actual[row], "actions": [actions[row]]} for row in order
            ], metadata, [row + 1 for row in order])
            produced = execution.execute_batch(heads, hidden, metadata, [row + 1 for row in order])
            reference = execution.execute_batch(fused, [
                {**expected[row], "actions": [actions[row]]} for row in order
            ], metadata, [row + 3 for row in order])
            assert all(tuple(row[WORLD_HIDDEN][0].shape) == (call.span, 256) for row in hidden)
            for row, output, target in zip(order, produced, reference, strict=True):
                for name in WORLD_CARRY:
                    torch.testing.assert_close(output[name][0], target[name][0], rtol=0, atol=0)
                actual[row], expected[row] = output, target
    for rid in range(1, 5):
        assert execution.resources["world_pos"].position(rid, "epoch_0") == 339
        assert execution.resources["world_pos"].position(rid, "epoch_1") == 33


def test_split_capture_keys_declarations_and_stopping():
    network = WorldNetwork()
    backbone, heads = WorldBackboneSubmodule(WorldBackbone(network)), WorldHeadsSubmodule(WorldHeads(network))
    for node in (backbone, heads):
        configs = node.get_accelerator_graph_configs("cpu")
        assert len(configs) == 36
        for config in configs:
            rows = config.get_node_inputs(3, 3 * config.single_request_inputs.input_seq_len)
            step = node.declare_step("imagine", [1, 2, 3], rows)
            assert step.cg_key_info == config.additional_key_info
            assert node.can_batch(SimpleNamespace(graph_walk="imagine"), rows)
            assert config.capture_batch_sizes == [1, 2, 4]
            if node is backbone:
                assert set(step.state) == {"world_kv"}
            else:
                assert "world_kv" not in step.state
    assert backbone.check_stop(1, info(1, 16), {}) == set()
    assert heads.check_stop(1, info(1, 16), {}) == {"token_loop"}
    assert heads.check_stop(1, info(1, 15), {}) == set()


class _SplitRollout(_Rollout):
    model_cls = IRISSplitModel
    config_name = "iris_split.yaml"


@pytest.mark.parametrize("horizon", [1, 20])
def test_rust_runtime_routes_backbone_then_heads_and_finishes(horizon):
    with TemporaryDirectory(prefix="iris-split-", dir="/tmp") as directory:
        rollout = _SplitRollout(horizon, Inboxes("worker0", directory))
        try:
            rollout.pop("image_encoder")
            carry_ids = {name: rollout.put(torch.zeros(16 if name == "observation_tokens" else 1,
                                                      dtype=torch.int64)) for name in WORLD_CARRY}
            assert rollout.complete("image_encoder", carry_ids) == []
            for frame in range(horizon):
                calls = frame_calls(frame)
                for index, call in enumerate(calls):
                    assert rollout.pop("world_model") == {"actions": rollout.initial["actions"], **carry_ids}
                    outputs = {**{BACKBONE_CARRY[name]: uuid for name, uuid in carry_ids.items()},
                               WORLD_HIDDEN: rollout.put(torch.zeros(call.span, 256))}
                    assert rollout.complete("world_model", outputs) == []
                    assert rollout.pop(WORLD_HEADS) == outputs
                    carry_ids = {name: rollout.put(torch.full(
                        (16 if name == "observation_tokens" else 1,), frame * 100 + index, dtype=torch.int64,
                    )) for name in WORLD_CARRY}
                    assert rollout.complete(WORLD_HEADS, carry_ids,
                                            stop=index == len(calls) - 1 and len(calls) < 18) == []
                assert rollout.pop("image_decoder") == carry_ids
                client = {name: rollout.put(torch.tensor([frame])) for name in ("frames", "reward", "ending")}
                assert rollout.complete("image_decoder", {**carry_ids, **client}) == (
                    [rollout.rid] if frame == horizon - 1 else []
                )
            assert not rollout.runtime.get_ready_nodes(set())
        finally:
            rollout.close()
