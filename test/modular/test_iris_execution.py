"""IRIS state-contract execution on CPU; official weights are an optional cached fixture."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.fp32_precision import fp32_precision_scope, node_fp32_precision
from mstar.engine.resources import (
    BucketKey,
    SlotLease,
    StepContext,
    StepRunner,
    apply_yaml_overrides,
    resolve_spec_dependencies,
)
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.kv.config import KVReqConfig
from mstar.engine.state.adapters import build_specs, kv_layouts, node_handles, sampling_configs, state_steps
from mstar.model.iris.components import Tokenizer, WorldNetwork
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.resources import request_kv_layout
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.submodules import ImageSubmodule, WorldSubmodule
from mstar.model.submodule_base import ModelInputsFromEngine

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / ".ci-results/iris/Breakout.pt"
TRACE = ROOT / ".ci-results/iris/reference-trace.npz"


def info(frame=0, index=0, horizon=20):
    return CurrentForwardPassInfo(
        request_id="iris-test", graph_walk="imagine", fwd_index=0,
        random_seed=0, max_tokens=horizon, rid_handle=1,
        step_metadata={"iris_horizon": horizon},
        dynamic_loop_iter_counts={"rollout_loop": frame, "token_loop": index},
    )


@pytest.fixture
def execution(monkeypatch, request):
    from mstar.engine.resources.kv import manager as kv_module

    class NoTransfer:
        def __init__(self, *args, **kwargs):
            pass

        def remove_request(self, rid):
            pass

        def cleanup(self):
            pass

    options = getattr(request, "param", "cpu")
    options = {"device": options} if isinstance(options, str) else options
    device = torch.device(options["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA execution requires a CUDA device and torch build")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(kv_module, "KVTransferManager", NoTransfer)
    if device.type == "cpu":
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    model = options.get("model_cls", IRISModel)(skip_weight_loading=True)
    declarations = model.declare_state()
    specs = build_specs(declarations, kernel_settings=model.kernel_settings())
    apply_yaml_overrides(specs, yaml.safe_load((ROOT / "configs" / options.get("config", "iris.yaml")).read_text()))
    specs = resolve_spec_dependencies(specs)
    resources = {
        key: build_resource(spec, EngineResourceInfo(
            device=device, kv_dtype=torch.float32,
            joint_comm_group=JointGroups(CommGroup.trivial(), CommGroup.trivial(), CommGroup.trivial()),
            dependencies={dep: specs[dep] for dep in spec.depends_on()},
        )) for key, spec in specs.items()
    }
    for key, resource in resources.items():
        resource.bind_dependencies({dep: resources[dep] for dep in specs[key].depends_on()})
    runner = StepRunner(resources)
    layouts = kv_layouts(declarations, request_kv_layout(20), {})["world_kv"]
    kv_config = KVReqConfig(needed_labels=list(layouts), prefix_cache=False)
    kv_config.apply_conductor_config(kv_layout={key: layout.row() for key, layout in layouts.items()}, loop_caps={})
    configs = sampling_configs(model.get_request_resource_configs([], [], {"iris_horizon": 20}), declarations)
    for key, config in configs.items():
        if options.get("greedy"):
            config.temperature = 0
        config.apply_conductor_config(seed=0, resource_key=key)
        # Only sampling kernels are substituted: resources and state handles remain real.
        if device.type == "cpu":
            monkeypatch.setattr(resources[key], "sample", lambda rids, logits: logits.argmax(-1))
    request_configs = {"world_kv": kv_config, **configs}

    def reset_requests():
        for rid in range(1, 5):
            runner.remove_request(rid)
            runner.ingest_request(rid, deepcopy(request_configs))

    for rid in range(1, 5):
        runner.ingest_request(rid, deepcopy(request_configs))

    def bind(module, node):
        module.bind_node_state(node_handles(model, node, resources))
        return module.to(device).eval()

    def execute(module, signals, metadata):
        # Simulate transport before preparation; the model hooks themselves never move tensors.
        signals = {name: [value.to(device) for value in values] for name, values in signals.items()}
        row = module.prepare_inputs("imagine", metadata, signals)
        step = state_steps(module.declare_step("imagine", [1], [row]), module.state_handles, graph_walk="imagine")
        step.set_ctx(StepContext((1,), "imagine", 0, False))
        assert runner.admit(step).outcome.ok
        runner.plan(step)
        step.begin_calls()
        try:
            args = module.preprocess("imagine", None, [row])
            with torch.no_grad(), fp32_precision_scope(node_fp32_precision("test", module)):
                result = module("imagine", None, **args)
            step.check_calls()
            runner.commit(step)
            step.commit_calls()
            return result
        finally:
            step.end_calls()

    def execute_batch(module, signals, metadata, handles=None, graphs=None, slot=0, input_metadata=None,
                      piecewise_runners=None, replay=True, observe_plan=None):
        from mstar.engine.engine import Engine

        handles = handles or list(range(1, len(signals) + 1))
        walk = metadata[0].graph_walk
        rows = [module.prepare_inputs(walk, meta, {
            key: [value.to(device) for value in values] for key, values in inputs.items()
        }, **({"input_metadata": input_metadata[i]} if input_metadata is not None else {}))
            for i, (inputs, meta) in enumerate(zip(signals, metadata, strict=True))]
        key = module.cg_key_info(walk, dict(zip(handles, metadata, strict=True)))
        lease = None
        real_bs = len(rows)
        if graphs is not None:
            lease = graphs.lease_slot(walk, real_bs, slot, sum(row.input_seq_len for row in rows), key)
            assert lease is not None, "required IRIS capture was not available; eager fallback forbidden"
            rows = graphs.pad_inputs(lease, rows)
            handles = graphs.step_ids(lease, handles)
        step = state_steps(module.declare_step(walk, handles, rows), module.state_handles, graph_walk=walk)
        step.set_ctx(StepContext(tuple(handles[:real_bs]), walk, slot, False, slot_lease=lease))
        step.ctx.set_padded_rids(handles)
        assert runner.admit(step).outcome.ok
        runner.plan(step)
        if observe_plan is not None:
            observe_plan(step)
        engine_inputs = ModelInputsFromEngine(handles, {}, captured=lease is not None, step=step,
                                              piecewise_runners=piecewise_runners or {})
        step.begin_calls()
        try:
            args = module.preprocess(walk, engine_inputs, rows)
            with torch.no_grad(), fp32_precision_scope(node_fp32_precision("test", module)):
                output = (graphs.run_forward(lease, args) if graphs is not None and replay else
                          module.forward_batched(walk, engine_inputs, **args))
            if graphs is None or not replay:
                step.check_calls()
            runner.commit(step)
            step.commit_calls()
            collected = {}
            Engine._merge_per_rid(None, collected, output, handles[:real_bs], handles, module, {})
            result = [collected[rid] for rid in handles[:real_bs]]
            if device.type == "cuda":
                torch.cuda.synchronize(device)  # Diagnostic assertions and slot reuse, not a throughput harness.
            if graphs is not None:
                graphs.release(lease, real_bs)
            return result
        finally:
            step.end_calls()

    yield SimpleNamespace(model=model, resources=resources, bind=bind, execute=execute,
                          execute_batch=execute_batch, device=device, runner=runner, specs=specs,
                          request_configs=request_configs, reset_requests=reset_requests)
    for rid in range(1, 5):
        runner.remove_request(rid)
    for resource in resources.values():
        resource.cleanup()


def carry():
    return {
        "observation_tokens": [torch.zeros(16, dtype=torch.int64)],
        "reward_class": [torch.ones(1, dtype=torch.int64)],
        "ending_class": [torch.zeros(1, dtype=torch.int64)],
    }


def test_variant_replay_audit_preserves_real_calls(monkeypatch):
    from iris_qualification import audit_replays

    launched = []
    lease = SlotLease(1, BucketKey("imagine", 4, 4, ("action",)))
    sentinel = object()
    runner = SimpleNamespace(_replay=lambda received: launched.append(received) or sentinel)
    counts = audit_replays({"world_heads": runner}, monkeypatch)
    assert runner._replay(lease) is sentinel
    assert launched == [lease]
    assert counts == {("world_heads", 4, 1, ("action",)): 1}


def test_variant_references_reset_state_and_keep_independent_snapshots(execution):
    from iris_qualification import reference_rollouts

    tokenizer = Tokenizer()
    encoder = execution.bind(ImageSubmodule(tokenizer), "image_encoder")
    decoder = execution.bind(ImageSubmodule(tokenizer, decode=True), "image_decoder")
    world = execution.bind(WorldSubmodule(WorldNetwork()), "world_model")
    images = [{"initial_image": [torch.rand(3, 64, 64)]} for _ in range(2)]
    actions = [torch.arange(20) % 4, (torch.arange(20) + 1) % 4]
    references = reference_rollouts(execution, encoder, world, decoder, images, actions, horizon=1)
    assert len(references) == 2 and all(len(row["calls"]) == 18 for row in references)
    saved = references[0]["calls"][0]["observation_tokens"].clone()
    references[0]["calls"][-1]["observation_tokens"].fill_(-1)
    torch.testing.assert_close(references[0]["calls"][0]["observation_tokens"], saved)
    for rid in range(1, 5):
        assert execution.resources["world_pos"].position(rid, "epoch_0") == 0


def test_capture_helper_keeps_attention_buffers_mutable_during_replay(execution, monkeypatch):
    import test_iris_cuda_graphs as capture_tests

    attention = execution.resources["world_attn"]

    def context(capture=False):
        bucket = BucketKey("imagine", 2, 2, ("action",))
        ctx = StepContext((1, 2), "imagine", 0, capture, slot_lease=SlotLease(0, bucket))
        ctx.plan_results["world_kv"] = {"epoch_0": SimpleNamespace(views=[
            SimpleNamespace(request_id=rid, page_idxs=[rid], length=3, to_compute=1, start=0)
            for rid in (1, 2)
        ])}
        return ctx

    class AllocationProbe:
        """Exercise the helper's capture context with real CPU attention buffers."""

        def __init__(self, *args, **kwargs):
            self.capture_configs = [SimpleNamespace(capture_batch_sizes=[2])]
            self._buckets, self._num_slots, self.dropped_buckets = {"probe": None}, 2, []

        def warmup_and_capture(self, planned):
            attention.plan(AttentionStep(), context(capture=True))

    monkeypatch.setattr(capture_tests, "AcceleratorGraphRunner", AllocationProbe)
    capture_tests.capture_all(execution, {"world_model": torch.nn.Identity()})
    captured_plan = attention._current["epoch_0"]
    address = captured_plan.indices.data_ptr()
    # Planning happens outside the forward's grad context in the real engine.
    # An inference-mode allocation in capture makes this actual copy_ fail.
    attention.plan(AttentionStep(), context())
    assert attention._current["epoch_0"].indices.data_ptr() == address
    assert not captured_plan.indices.is_inference()


@pytest.mark.parametrize("execution", [{"device": "cpu", "greedy": True}, {"device": "cpu"}], indirect=True)
@pytest.mark.parametrize("sampler_key", ["observation_sampler", "reward_sampler", "ending_sampler"])
def test_capture_helper_registers_real_sampler_rows_after_warmup(execution, monkeypatch, sampler_key):
    import test_iris_cuda_graphs as capture_tests

    sampler = execution.resources[sampler_key]
    before_ingest = []

    class BufferAllocationProbe:
        def __init__(self, *args, **kwargs):
            self.capture_configs = [SimpleNamespace(capture_batch_sizes=[4])]
            self._buckets, self._num_slots, self.dropped_buckets = {"probe": None}, 2, []

        def warmup_and_capture(self, planned):
            sampler.build_accelerator_graph_buffers([SimpleNamespace(slot=s) for s in (0, 1)], 4, 340)
            buffers = sampler._cg_buffers
            buffers.gather_static((3, 1, 2), 4, 0)
            default = buffers.sampler_for(4, 0)
            before_ingest.append((default.temperature_buf.clone(), default.seed_buf.clone()))

    monkeypatch.setattr(capture_tests, "AcceleratorGraphRunner", BufferAllocationProbe)
    capture_tests.capture_all(execution, {"world_model": torch.nn.Identity()})
    assert before_ingest[0][0].tolist() == [1] * 4
    assert before_ingest[0][1].tolist() == [0] * 4
    buffers = sampler._cg_buffers
    assert all(buffers.has_slot(rid) for rid in range(1, 5)), "real requests would sample the default row"
    config = execution.request_configs[sampler_key]
    for slot in (0, 1):
        buffers.gather_static((3, 1, 2), 4, slot)
        planned = buffers.sampler_for(4, slot)
        assert planned.temperature_buf[:3].tolist() == [config.temperature] * 3
        assert planned.seed_buf[:3].tolist() == [config._seed] * 3
        # The padded row alone uses default parameters.
        assert planned.temperature_buf[3].item() == 1


def test_real_state_handles_write_every_layer_and_refresh_context(execution):
    node = execution.bind(WorldSubmodule(WorldNetwork(), 20), "world_model")
    current = carry()
    actions = torch.arange(20) % 4
    for frame in range(20):
        for index in range(len(frame_calls(frame))):
            previous = current["observation_tokens"][0]
            expected = previous.clone()
            current = execution.execute(node, {**current, "actions": [actions]}, info(frame, index))
            torch.testing.assert_close(previous, expected, rtol=0, atol=0)
            assert node.check_stop(1, info(frame, index), current) == (
                {"token_loop"} if index == len(frame_calls(frame)) - 1 else set()
            )
    assert execution.resources["world_pos"].position(1, "epoch_0") == 339
    assert execution.resources["world_pos"].position(1, "epoch_1") == 33


def test_image_nodes_execute_through_real_spatial_handles(execution):
    tokenizer = Tokenizer()
    encoder = execution.bind(ImageSubmodule(tokenizer), "image_encoder")
    decoder = execution.bind(ImageSubmodule(tokenizer, decode=True), "image_decoder")
    codes = execution.execute(encoder, {"initial_image": [torch.rand(3, 64, 64)]}, info())
    assert codes["observation_tokens"][0].shape == (16,)
    output = execution.execute(decoder, codes, info())
    assert output["frames"][0].shape == (1, 64, 64, 3)
    assert output["frames"][0].dtype == torch.uint8
    assert output["observation_tokens"][0].data_ptr() == codes["observation_tokens"][0].data_ptr()


@pytest.mark.parametrize("batched", [False, True])
def test_neural_nodes_complete_a_real_rust_graph_rollout(execution, batched):
    from rust_runtime import Inboxes
    from test_iris_graph_runtime import _Rollout

    tokenizer = Tokenizer()
    nodes = {
        "image_encoder": execution.bind(ImageSubmodule(tokenizer), "image_encoder"),
        "world_model": execution.bind(WorldSubmodule(WorldNetwork()), "world_model"),
        "image_decoder": execution.bind(ImageSubmodule(tokenizer, decode=True), "image_decoder"),
    }
    with TemporaryDirectory(prefix="iris-neural-", dir="/tmp") as directory:
        rollout = _Rollout(3, Inboxes("worker0", directory))
        try:
            order = [("image_encoder", 0, 0)]
            for frame in range(3):
                order.extend(("world_model", frame, index) for index in range(len(frame_calls(frame))))
                order.append(("image_decoder", frame, 0))
            for name, frame, index in order:
                routed = rollout.pop(name)
                loops, = rollout.runtime.get_dynamic_loop_iters([rollout.rid], "default").values
                if name == "world_model":
                    assert loops == {"rollout_loop": frame, "token_loop": index}
                metadata = info(frame, index, horizon=3)
                inputs = {
                    key: [rollout.store.get_tensor(uuid)] for key, uuid in routed.items()
                }
                outputs = (execution.execute_batch(nodes[name], [inputs], [metadata])[0] if batched else
                           execution.execute(nodes[name], inputs, metadata))
                stops = nodes[name].check_stop(1, metadata, outputs)
                completed = rollout.complete(name, {
                    key: rollout.put(values[0]) for key, values in outputs.items()
                }, stop="token_loop" in stops)
                assert completed == ([rollout.rid] if name == "image_decoder" and frame == 2 else [])
            assert rollout.runtime.get_ready_nodes(set()) == []
        finally:
            rollout.close()


@pytest.mark.skipif(not CHECKPOINT.is_file() or not TRACE.is_file(), reason="official IRIS checkpoint/trace not cached")
@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("execution", ["cpu", "cuda"], indirect=True)
def test_official_weights_match_reference_tokenization_and_all_world_calls(execution, row):
    model = IRISModel(checkpoint_path=str(CHECKPOINT))
    encoder = execution.bind(model.get_submodule("image_encoder"), "image_encoder")
    world = execution.bind(model.get_submodule("world_model", tp_group=CommGroup.trivial()), "world_model")
    decoder = execution.bind(model.get_submodule("image_decoder"), "image_decoder")
    with np.load(TRACE) as trace:
        codes = execution.execute(
            encoder, {"initial_image": [torch.from_numpy(trace["initial/observations"][row])]}, info(),
        )
        torch.testing.assert_close(codes["observation_tokens"][0].cpu(), torch.from_numpy(trace["initial/tokens"][row]))
        call_number = 0
        # Teacher-force the reference's actual input tokens; compare logits before any sampling.
        for frame in range(20):
            for index, call in enumerate(frame_calls(frame)):
                prefix = f"call/{call_number:04d}"
                tokens = torch.from_numpy(trace[f"{prefix}/tokens"][row])
                inputs = {**carry(), "actions": [torch.from_numpy(trace["input/actions"][row])]}
                if call.kind == "prime":
                    inputs["observation_tokens"] = [tokens]
                elif call.kind == "observation":
                    inputs["observation_tokens"][0][call.input_index] = tokens[0]
                # A separate callback records compute while normal forward still fulfills every declared draw.
                original = world.compute
                captured = []

                def record(tokens, scheduled, original=original, captured=captured):
                    output = original(tokens, scheduled)
                    captured.append(output)
                    return output

                world.compute = record
                try:
                    execution.execute(world, inputs, info(frame, index))
                finally:
                    world.compute = original
                for field in captured[0]._fields:
                    actual = getattr(captured[0], field)[0].cpu()
                    expected = torch.from_numpy(trace[f"{prefix}/{field}"][row])
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                call_number += 1
            if frame in (0, 18, 19):
                decoded = execution.execute(decoder, {
                    "observation_tokens": [torch.from_numpy(trace[f"step/{frame:04d}/tokens"][row])],
                    "reward_class": [torch.tensor([int(trace[f"step/{frame:04d}/reward"][row]) + 1])],
                    "ending_class": [torch.tensor([int(trace[f"step/{frame:04d}/done"][row])])],
                }, info(frame))
                expected = torch.from_numpy(trace[f"step/{frame:04d}/frame"][row]).permute(1, 2, 0).unsqueeze(0)
                # Quantizing nearly equal floating pixels can differ by one uint8 unit.
                error = (decoded["frames"][0].cpu().float() - (expected * 255).to(torch.uint8).float()).abs()
                assert error.max() <= 1
