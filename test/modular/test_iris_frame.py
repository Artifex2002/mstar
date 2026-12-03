"""Frame-sized scheduling preserves the baseline's token math and state updates."""

from collections import Counter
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

from mstar.engine.accelerator_graph_backend import get_accelerator_graph_backend
from mstar.engine.accelerator_graph_runner import PiecewiseAcceleratorGraphRunner
from mstar.engine.fp32_precision import fp32_precision_scope, node_fp32_precision
from mstar.model.iris.components import WorldNetwork
from mstar.model.iris.frame_model import FrameWorldSubmodule, IRISFrameModel
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.submodules import WorldSubmodule

execution = _execution
ROOT = Path(__file__).resolve().parents[2]


def regions(execution, node, capture=False):
    configs = node.get_piecewise_accelerator_graph_configs(execution.device, torch.float32)
    result = {}
    pool = get_accelerator_graph_backend(execution.device).graph_pool_handle() if capture else None
    for name, config in configs.items():
        runner = PiecewiseAcceleratorGraphRunner(
            name, config, execution.resources, execution.runner, execution.device, None, 2,
            node_name="world_model", state_handles=node.state_handles, memory_pool=pool,
        )
        result[name] = runner
    if capture:
        for runner in result.values():
            runner.prepare_for_capture()
        for resource in execution.resources.values():
            resource.seal_capture_buffers()
        for name, runner in result.items():
            with fp32_precision_scope(node_fp32_precision("world_model", node)):
                runner.warmup_and_capture(None)
            config = configs[name]
            assert len(runner._graphs) == len(config.capture_batch_sizes) * runner._num_slots
            assert not runner.dropped_shapes
        execution.reset_requests()
    return result


def audit_region_replays(runners, monkeypatch):
    """Count actual graph launches and refuse a qualification's eager fallback."""
    counts = Counter()

    class AuditedGraph:
        def __init__(self, graph, key):
            self.graph, self.key = graph, key

        def replay(self):
            self.graph.replay()
            counts[self.key] += 1

    def reject_eager(*args, **kwargs):
        raise AssertionError("IRIS frame qualification forbids piecewise eager fallback")

    for name, runner in runners.items():
        monkeypatch.setattr(runner, "_run_eager", reject_eager)
        for key, data in runner._graphs.items():
            monkeypatch.setattr(data, "graph", AuditedGraph(data.graph, (name, key.bs, key.slot)))
    return counts


def test_replay_audit_forwards_launches_and_rejects_fallback(monkeypatch):
    from mstar.engine.accelerator_graph_runner import PiecewiseGraphKey

    launched = []
    graph = SimpleNamespace(replay=lambda: launched.append("real replay"))
    key = PiecewiseGraphKey(bs=4, seq_len=4, slot=1)
    data = SimpleNamespace(graph=graph)
    runner = SimpleNamespace(_graphs={key: data}, _run_eager=lambda: None)
    counts = audit_region_replays({"action": runner}, monkeypatch)
    data.graph.replay()
    data.graph.replay()
    assert launched == ["real replay", "real replay"]
    assert counts == {("action", 4, 1): 2}
    with pytest.raises(AssertionError, match="forbids.*eager fallback"):
        runner._run_eager()


def test_settings_graph_state_and_regions_match_the_token_model():
    baseline = yaml.safe_load((ROOT / "configs/iris.yaml").read_text())
    frame = yaml.safe_load((ROOT / "configs/iris_frame.yaml").read_text())
    assert baseline.pop("model") == "iris" and frame.pop("model") == "iris_frame"
    assert baseline == frame
    model = IRISFrameModel(skip_weight_loading=True)
    assert model.declare_state() == IRISModel().declare_state()
    assert set(model.get_graph_walk_graphs()["imagine"].get_loops()) == {"rollout_loop"}
    assert model.get_worker_graphs(str(ROOT / "configs/iris_frame.yaml"))
    with torch.device("meta"):
        node = FrameWorldSubmodule(WorldNetwork())
    configs = node.get_piecewise_accelerator_graph_configs("cpu", torch.float32)
    assert len(configs) == 36
    assert node.get_accelerator_graph_configs("cpu") == []
    for config in configs.values():
        assert config.capture_batch_sizes == [1, 2, 4] and config.required and config.eager_fallback
    assert node.get_input_sequence_len("imagine", info(0), {}).seq_len == 33
    assert node.get_input_sequence_len("imagine", info(1), {}).seq_len == 17
    assert node.get_input_sequence_len("imagine", info(19), {}).seq_len == 33
    batch = SimpleNamespace(graph_walk="imagine")
    inputs = {**carry(), "actions": [torch.arange(20) % 4]}
    prime = node.prepare_inputs("imagine", info(0), inputs)
    normal = node.prepare_inputs("imagine", info(1), inputs)
    assert not node.can_batch(batch, [prime, normal])
    with pytest.raises(ValueError, match="compatible"):
        node.declare_step("imagine", [1, 2], [prime, normal])
    assert node.can_batch(batch, [normal, node.prepare_inputs("imagine", info(2), inputs)])
    assert not node.declare_step("imagine", [1], [prime]).state
    snapshot = SimpleNamespace(dynamic_loop_iter_counts={"rollout_loop": 0})
    assert node.cg_key_info("imagine", {1: info(1)}, per_request_input_metadata={1: snapshot}) == (
        node.cg_key_info("imagine", {1: info(0)})
    )
    assert node.cg_key_info("imagine", {1: info(0), 2: info(1)}) is None
    node.capture_enabled = False
    eager = node.get_piecewise_accelerator_graph_configs("cpu", torch.float32)
    assert all(not config.capture_batch_sizes and not config.required for config in eager.values())


def test_request_capacity_is_checked_before_the_frame_forward(execution):
    config = execution.request_configs["world_kv"]
    spec = deepcopy(execution.specs["world_kv"])
    config.validate(spec)
    # The unchanged layout budgets all internal calls before any world-node forward runs.
    assert config.pages({"world_model"}, {}, spec.config) == 25
    spec.config.max_num_pages = 2
    with pytest.raises(ValueError, match="pages"):
        config.validate(spec)


@pytest.mark.parametrize("cached_weights", [False, True])
@torch.no_grad()
def test_frame_rollout_matches_token_scheduling_with_real_state(execution, cached_weights):
    if cached_weights and not CHECKPOINT.is_file():
        pytest.skip("Pinned Breakout checkpoint not cached")
    if cached_weights:
        frame = IRISFrameModel(checkpoint_path=str(CHECKPOINT)).get_submodule("world_model")
        token = IRISModel(checkpoint_path=str(CHECKPOINT)).get_submodule("world_model")
    else:
        network = WorldNetwork()
        frame, token = FrameWorldSubmodule(network), WorldSubmodule(deepcopy(network))
    frame, token = execution.bind(frame, "world_model"), execution.bind(token, "world_model")
    runners = regions(execution, frame)
    current, target = [carry(), carry()], [carry(), carry()]
    actions = [(torch.arange(20) + row) % 4 for row in range(2)]
    for index in range(20):
        order = [1, 0] if index % 2 else [0, 1]
        actual = execution.execute_batch(frame, [{**current[row], "actions": [actions[row]]} for row in order],
                                         [info(index)] * 2, [row + 1 for row in order], piecewise_runners=runners)
        for call_index in range(len(frame_calls(index))):
            expected = execution.execute_batch(token, [
                {**target[row], "actions": [actions[row]]} for row in order
            ], [info(index, call_index)] * 2, [row + 3 for row in order])
            for row, output in zip(order, expected, strict=True):
                target[row] = output
        for row, output in zip(order, actual, strict=True):
            current[row] = output
            for name in WORLD_CARRY:
                torch.testing.assert_close(output[name][0], target[row][name][0], rtol=0, atol=0)
    for rid in range(1, 5):
        assert execution.resources["world_pos"].position(rid, "epoch_0") == 339
        assert execution.resources["world_pos"].position(rid, "epoch_1") == 33


class _FrameRollout(_Rollout):
    model_cls = IRISFrameModel
    config_name = "iris_frame.yaml"


@pytest.mark.parametrize("horizon", [1, 19, 20])
def test_rust_routes_one_world_step_per_frame(horizon):
    with TemporaryDirectory(prefix="iris-frame-", dir="/tmp") as directory:
        rollout = _FrameRollout(horizon, Inboxes("worker0", directory))
        try:
            rollout.pop("image_encoder")
            codes = {name: rollout.put(torch.zeros(16 if name == "observation_tokens" else 1,
                                                  dtype=torch.int64)) for name in WORLD_CARRY}
            assert rollout.complete("image_encoder", codes) == []
            for frame in range(horizon):
                assert rollout.pop("world_model") == {"actions": rollout.initial["actions"], **codes}
                counts, = rollout.runtime.get_dynamic_loop_iters([rollout.rid], "default").values
                assert counts == {"rollout_loop": frame}
                codes = {name: rollout.put(torch.full((16 if name == "observation_tokens" else 1,),
                                                      frame, dtype=torch.int64)) for name in WORLD_CARRY}
                assert rollout.complete("world_model", codes) == []
                assert rollout.pop("image_decoder") == codes
                client = {name: rollout.put(torch.tensor([frame])) for name in ("frames", "reward", "ending")}
                assert rollout.complete("image_decoder", {**codes, **client}) == (
                    [rollout.rid] if frame == horizon - 1 else []
                )
            assert rollout.runtime.get_ready_nodes(set()) == []
        finally:
            rollout.close()
