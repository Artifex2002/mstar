"""One scheduled world-model step per frame; engine regions own the token steps."""

import torch

from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig, geometric_batch_sizes
from mstar.engine.state import SubmoduleStep
from mstar.graph.base import GraphEdge, Sequential
from mstar.model.iris.graph import WORLD_CARRY, imagination_graph
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.submodules import _FP32, WorldSubmodule, _stack, _walk
from mstar.model.submodule_base import BatchedModelOutput, InputSeqLenInfo, NodeInputs, NodeSubmodule


def frame_graph(max_frames):
    graph = imagination_graph(max_frames)
    rollout = graph.sections[1]
    tokens, decoder = rollout.section.sections
    world = tokens.section
    world.outputs = [GraphEdge(next_node="image_decoder", name=name) for name in WORLD_CARRY]
    rollout.section = Sequential(sections=[world, decoder])
    return graph


class IRISFrameModel(IRISModel):
    def get_graph_walk_graphs(self):
        return {"imagine": frame_graph(self.config.max_rollout_horizon)}

    def _checkpoint_node_name(self, node_name):
        return "frame_world" if node_name == "world_model" else node_name


def _schedule_key(calls):
    return tuple(call.batch_key for call in calls)


def _region_name(call):
    return f"{call.label}_{call.kind}_{call.input_index}_{call.sample_index}"


class FrameWorldSubmodule(_FP32, NodeSubmodule):
    def __init__(self, network, max_rollout_horizon=20, max_batch_size=4, enable_cuda_graphs=True):
        super().__init__()
        self.token = WorldSubmodule(network, max_rollout_horizon, max_batch_size, enable_cuda_graphs)
        self._batch_settings(max_batch_size, enable_cuda_graphs)

    def bind_state(self, handles):
        self.token.bind_node_state(handles)

    def _schedule(self, fwd_info, loop_counts=None):
        frame, _ = self.token._call_for_step(fwd_info, loop_counts)
        return frame, self.token.schedules[frame]

    def get_input_sequence_len(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        return InputSeqLenInfo(sum(call.span for call in self._schedule(fwd_info)[1]))

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs):
        first = self.token.prepare_inputs(graph_walk, fwd_info, inputs)
        frame, calls = self._schedule(fwd_info)
        return NodeInputs(
            tensor_inputs={**first.tensor_inputs, "action": inputs["actions"][0][frame:frame + 1]},
            input_seq_len=sum(call.span for call in calls), resource_step_info=calls,
        )

    def cg_key_info(self, graph_walk, per_request_info, per_request_input_metadata=None, **kwargs):
        _walk(graph_walk)
        snapshots = per_request_input_metadata or {}
        keys = {
            _schedule_key(self._schedule(
                info, snapshots[rid].dynamic_loop_iter_counts if rid in snapshots else None,
            )[1])
            for rid, info in per_request_info.items()
        }
        return next(iter(keys)) if len(keys) == 1 else None

    def split_batches_by_capture_key(self, graph_walk):
        return graph_walk == "imagine"

    def can_batch(self, batch, model_inputs):
        return (super().can_batch(batch, model_inputs)
                and len({_schedule_key(row.resource_step_info) for row in model_inputs}) == 1)

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        _walk(graph_walk)
        if not inputs or len(request_ids) != len(inputs):
            raise ValueError("IRIS frame requires one prepared input per request")
        if len({_schedule_key(row.resource_step_info) for row in inputs}) != 1:
            raise ValueError("IRIS frame rows must have compatible token schedules")
        # Request admission precedes the forward. Each region declares its own KV/sampling step;
        # declaring those again here would advance them twice and nest mutable handle plans.
        return SubmoduleStep()

    def preprocess(self, graph_walk, engine_inputs, inputs):
        return {"calls": inputs[0].resource_step_info, **{
            name: _stack([row.tensor_inputs[name] for row in inputs]) for name in inputs[0].tensor_inputs
        }}

    def get_piecewise_accelerator_graph_configs(self, device, autocast_dtype, tp_world_size=1):
        if tp_world_size != 1 or autocast_dtype != torch.float32:
            raise ValueError("IRIS frame regions require unsharded FP32 execution")
        calls = {call.batch_key: call for schedule in self.token.schedules for call in schedule}

        def config_for(scheduled):
            def static_inputs(shape):
                return {"tokens": torch.zeros(shape.bs, scheduled.span, dtype=torch.int64, device=device), **{
                    name: torch.zeros(shape.bs, 16 if name == "observation_tokens" else 1,
                                      dtype=torch.int64, device=device) for name in WORLD_CARRY
                }}

            def declare(request_ids, seq_lens):
                rows = [NodeInputs(input_seq_len=span, resource_step_info=scheduled) for span in seq_lens]
                return self.token.declare_step("imagine", request_ids, rows)

            return PiecewiseBatchedConfig(
                seq_len=scheduled.span,
                capture_fn=lambda region: self.token._forward_tensors(**region.static_inputs, call=scheduled),
                make_static_inputs=static_inputs, declare_step=declare,
                capture_batch_sizes=geometric_batch_sizes(self.batch_limit) if self.capture_enabled else [],
                eager_fallback=True, required=self.capture_enabled, compile=False,
            )

        return {_region_name(call): config_for(call) for call in calls.values()}

    def _frame(self, engine_inputs, calls, action, **carry):
        for call in calls:
            if call.kind == "prime":
                tokens = carry["observation_tokens"]
            elif call.kind == "action":
                tokens = action
            else:
                tokens = carry["observation_tokens"][:, call.input_index:call.input_index + 1]
            result = engine_inputs.piecewise_runners[_region_name(call)].run(
                static_inputs={"tokens": tokens, **carry}, request_ids=engine_inputs.request_ids,
            )
            # Owned outputs survive other region replays and the next scheduled frame.
            carry = {name: result[name] for name in WORLD_CARRY}
        return carry

    def forward(self, graph_walk, engine_inputs, **inputs):
        return {name: [tensor[0]] for name, tensor in self._frame(engine_inputs, **inputs).items()}

    def forward_batched(self, graph_walk, engine_inputs, **inputs):
        return BatchedModelOutput(row_outputs=self._frame(engine_inputs, **inputs))
