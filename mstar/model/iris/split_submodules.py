"""Backbone and heads with the baseline's math, batching keys and RNG resources."""

import torch

from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.split_graph import BACKBONE_CARRY, WORLD_HIDDEN
from mstar.model.iris.submodules import (
    WorldSubmodule,
    _rows,
    _stack,
    _tensor,
    _walk,
    _WorldCalls,
    _WorldSampling,
)
from mstar.model.submodule_base import BatchedModelOutput, InputSeqLenInfo, NodeInputs, NodeSubmodule


def _call(request_ids, inputs):
    _rows(request_ids, inputs)
    call = inputs[0].resource_step_info
    if any(row.resource_step_info.batch_key != call.batch_key for row in inputs):
        raise ValueError("IRIS world rows must have the same call batch key.")
    return call


class WorldBackboneSubmodule(WorldSubmodule):
    def bind_state(self, handles):
        self.kv = handles["world_kv"]

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        call = _call(request_ids, inputs)
        return SubmoduleStep(
            segments=[Segment(rid, call.label, row.input_seq_len)
                      for rid, row in zip(request_ids, inputs, strict=True)],
            state={"world_kv": ArrayStep()}, cg_key_info=call.batch_key,
        )

    def _forward_tensors(self, tokens, call, **carry):
        # Loop outputs are cached by signal name; only the heads emit the final carry names.
        return {WORLD_HIDDEN: self.compute(tokens, call),
                **{BACKBONE_CARRY[name]: value for name, value in carry.items()}}

    def filter_batched_output(self, request_info, outputs):
        carry = {key: value for key, value in outputs.items() if key != WORLD_HIDDEN}
        return {
            **super().filter_batched_output(request_info, carry),
            WORLD_HIDDEN: [tensor.squeeze(0) if tensor.ndim == 3 else tensor
                           for tensor in outputs[WORLD_HIDDEN]],
        }

    def check_stop(self, request_id, request_info, outputs):
        # The heads must consume the final hidden states before the loop can finish.
        return set()


class WorldHeadsSubmodule(_WorldSampling, _WorldCalls, NodeSubmodule):
    def __init__(self, network, max_rollout_horizon=20, max_batch_size=4, enable_cuda_graphs=True):
        super().__init__()
        self._world_settings(max_rollout_horizon, max_batch_size, enable_cuda_graphs)
        self.network = network

    def bind_state(self, handles):
        for name in ("observation_sampler", "reward_sampler", "ending_sampler"):
            setattr(self, name, handles[name])

    def get_input_sequence_len(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        return InputSeqLenInfo(self._call_for_step(fwd_info)[1].span)

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        call = self._call_for_step(fwd_info)[1]
        tensors = {name: _tensor(inputs, BACKBONE_CARRY[name], (16,) if name == "observation_tokens" else (1,))
                   for name in WORLD_CARRY}
        tensors[WORLD_HIDDEN] = _tensor(inputs, WORLD_HIDDEN, (call.span, 256), torch.float32)
        if len({tensor.device for tensor in tensors.values()}) != 1:
            raise ValueError("IRIS heads inputs must share one device.")
        return NodeInputs(tensor_inputs=tensors, input_seq_len=call.span,
                          kwargs={"call": call}, resource_step_info=call)

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        call = _call(request_ids, inputs)
        state = {}
        if call.sample_index is not None:
            state["observation_sampler"] = SampleStep(apply_penalty=False, apply_filters=False)
        if call.kind == "action":
            state.update({key: SampleStep(apply_penalty=False, apply_filters=False)
                          for key in ("reward_sampler", "ending_sampler")})
        return SubmoduleStep(
            segments=[Segment(rid, call.label, row.input_seq_len)
                      for rid, row in zip(request_ids, inputs, strict=True)],
            state=state, cg_key_info=call.batch_key,
        )

    def preprocess(self, graph_walk, engine_inputs, inputs):
        return {**{name: _stack([row.tensor_inputs[name] for row in inputs])
                   for name in inputs[0].tensor_inputs}, "call": inputs[0].resource_step_info}

    def get_accelerator_graph_configs(self, device, tp_world_size=1):
        if not self.capture_enabled:
            return []
        if tp_world_size != 1:
            raise ValueError("IRIS capture requires an unsharded node.")
        calls = {call.batch_key: call for schedule in self.schedules for call in schedule}
        return self._captures([(key, NodeInputs(
            tensor_inputs={WORLD_HIDDEN: torch.zeros(call.span, 256, dtype=torch.float32, device=device),
                           **{name: torch.zeros(16 if name == "observation_tokens" else 1,
                                               dtype=torch.int64, device=device) for name in WORLD_CARRY}},
            input_seq_len=call.span, kwargs={"call": call}, resource_step_info=call,
        )) for key, call in calls.items()])

    def _forward_tensors(self, world_hidden, observation_tokens, reward_class, ending_class, call):
        return self._sample_result(
            self.network(world_hidden, call), observation_tokens, reward_class, ending_class, call,
        )

    def forward(self, graph_walk, engine_inputs, **inputs):
        return {name: [value[0]] for name, value in self._forward_tensors(**inputs).items()}

    def forward_batched(self, graph_walk, engine_inputs, **inputs):
        return BatchedModelOutput(row_outputs=self._forward_tensors(**inputs))
