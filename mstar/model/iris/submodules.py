"""FP32 IRIS nodes with compatible-row batching and engine-owned capture."""

import torch

from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, geometric_batch_sizes
from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, add_read, positions, sample
from mstar.model.iris.components import Tokenizer
from mstar.model.iris.config import IMAGE_SHAPE, OBSERVATION_TOKENS, IRISConfig
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.schedule import frame_calls
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    InputSeqLenInfo,
    NodeInputs,
    NodeSubmodule,
)


def _tensor(inputs, name, shape, dtype=torch.int64):
    values = inputs.get(name, [])
    if len(values) != 1 or not isinstance(values[0], torch.Tensor):
        raise ValueError(f"IRIS {name} requires exactly one tensor.")
    value = values[0]
    if value.dtype != dtype or tuple(value.shape) != shape:
        raise ValueError(f"IRIS {name} requires {dtype} shaped {shape}.")
    return value


def _rows(request_ids, inputs):
    if not inputs or len(request_ids) != len(inputs):
        raise ValueError("IRIS requires one prepared input per request.")


def _walk(graph_walk):
    if graph_walk != "imagine":
        raise ValueError(f"Unknown IRIS graph walk: {graph_walk!r}")


def _stack(tensors):
    return tensors[0].unsqueeze(0) if len(tensors) == 1 else torch.stack(tensors)


class _FP32:
    disable_autocast = True
    disable_torch_compile = True
    float32_matmul_precision = "highest"
    cudnn_allow_tf32 = False

    def _batch_settings(self, max_batch_size, enable_cuda_graphs):
        config = IRISConfig(max_batch_size=max_batch_size, enable_cuda_graphs=enable_cuda_graphs)
        self.batch_limit = config.max_batch_size
        self.capture_enabled = config.enable_cuda_graphs

    def max_batch_size(self, graph_walk):
        return self.batch_limit

    def filter_batched_output(self, request_info, outputs):
        # Engine row views retain a leading singleton; IRIS edges have no batch axis.
        return {name: [tensor.squeeze(0) if tensor.ndim == (5 if name == "frames" else 2) else tensor
                       for tensor in values] for name, values in outputs.items()}

    def can_batch(self, batch, model_inputs):
        return batch.graph_walk == "imagine" and 0 < len(model_inputs) <= self.batch_limit

    def _captures(self, rows):
        if not self.capture_enabled:
            return []
        return [BatchedAcceleratorGraphConfig(
            capture_graph_walk="imagine", single_request_inputs=row,
            additional_key_info=key, capture_batch_sizes=geometric_batch_sizes(self.batch_limit),
            compile=False, input_seq_dims=dict.fromkeys(row.tensor_inputs, 0) | {"tokens": 0},
        ) for key, row in rows]


class ImageSubmodule(_FP32, NodeSubmodule):
    def __init__(self, tokenizer, decode=False, max_batch_size=4, enable_cuda_graphs=True):
        super().__init__()
        self._batch_settings(max_batch_size, enable_cuda_graphs)
        self.decode = decode
        self.embedding = tokenizer.embedding
        if decode:
            self.decoder, self.post_quant_conv = tokenizer.decoder, tokenizer.post_quant_conv
        else:
            self.encoder, self.pre_quant_conv = tokenizer.encoder, tokenizer.pre_quant_conv

    def bind_state(self, handles):
        kind = "decoder" if self.decode else "encoder"
        self.features = {f"spatial_{size}": handles[f"{kind}_features_{size}"] for size in (4, 8, 16)}

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        if self.decode:
            tensors = {name: _tensor(inputs, name, (16,) if name == "observation_tokens" else (1,))
                       for name in WORLD_CARRY}
            length = OBSERVATION_TOKENS
        else:
            tensors = {"initial_image": _tensor(inputs, "initial_image", IMAGE_SHAPE, torch.float32)}
            length = 0  # The RGB image is not a token sequence; spatial reads declare their own spans.
        if len({tensor.device for tensor in tensors.values()}) != 1:
            raise ValueError("IRIS image inputs must share one device.")
        return NodeInputs(tensor_inputs=tensors, input_seq_len=length)

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        _rows(request_ids, inputs)
        kind = "decoder" if self.decode else "encoder"
        return SubmoduleStep(state={
            f"{kind}_features_{size}": ArrayStep(
                segments=tuple(Segment(rid, f"spatial_{size}", size * size) for rid in request_ids),
                keep=False,
                fixed_layout=True,
            ) for size in (4, 8, 16)
        })

    def preprocess(self, graph_walk, engine_inputs, inputs):
        return {name: _stack([row.tensor_inputs[name] for row in inputs])
                for name in inputs[0].tensor_inputs}

    def get_accelerator_graph_configs(self, device, tp_world_size=1):
        if not self.capture_enabled:
            return []
        if tp_world_size != 1:
            raise ValueError("IRIS capture requires an unsharded node.")
        tensors = ({name: torch.zeros(16 if name == "observation_tokens" else 1,
                                     dtype=torch.int64, device=device) for name in WORLD_CARRY}
                   if self.decode else {"initial_image": torch.zeros(IMAGE_SHAPE, dtype=torch.float32, device=device)})
        return self._captures([(None, NodeInputs(tensor_inputs=tensors,
                                                 input_seq_len=OBSERVATION_TOKENS if self.decode else 0))])

    def _attend(self, q, k, v, label):
        handle = self.features[label]
        handle.add(0, k=k, v=v, keep=False)
        return handle.read(0, q)

    def _forward_tensors(self, **inputs):
        if not self.decode:
            tokens = Tokenizer.encode(self, inputs["initial_image"], self._attend).tokens
            return {
                "observation_tokens": tokens,
                "reward_class": tokens.new_ones((tokens.shape[0], 1)),
                "ending_class": tokens.new_zeros((tokens.shape[0], 1)),
            }
        frames = Tokenizer.decode_tokens(self, inputs["observation_tokens"], self._attend)
        return {
            **{name: inputs[name] for name in WORLD_CARRY},
            "frames": (frames * 255).to(torch.uint8).permute(0, 2, 3, 1).unsqueeze(1).contiguous(),
            "reward": inputs["reward_class"].to(torch.float32) - 1,
            "ending": inputs["ending_class"].to(torch.bool),
        }

    def forward(self, graph_walk, engine_inputs, **inputs):
        return {name: [value[0]] for name, value in self._forward_tensors(**inputs).items()}

    def forward_batched(self, graph_walk, engine_inputs, **inputs):
        return BatchedModelOutput(row_outputs=self._forward_tensors(**inputs))


class _WorldCalls(_FP32):
    def _world_settings(self, max_rollout_horizon, max_batch_size, enable_cuda_graphs):
        self._batch_settings(max_batch_size, enable_cuda_graphs)
        config = IRISConfig(max_rollout_horizon=max_rollout_horizon)
        self.schedules = tuple(frame_calls(frame) for frame in range(config.max_rollout_horizon))

    def _call_for_step(self, fwd_info, loop_counts=None):
        horizon = fwd_info.step_metadata.get("iris_horizon")
        if type(horizon) is not int or not 1 <= horizon <= len(self.schedules):
            raise ValueError("IRIS requires a validated iris_horizon.")
        counts = fwd_info.dynamic_loop_iter_counts if loop_counts is None else loop_counts
        frame, index = counts.get("rollout_loop", 0), counts.get("token_loop", 0)
        if type(frame) is not int or not 0 <= frame < horizon:
            raise ValueError("IRIS rollout_loop index is outside the request.")
        calls = self.schedules[frame]
        if type(index) is not int or not 0 <= index < len(calls):
            raise ValueError("IRIS token_loop index is outside the frame schedule.")
        return frame, calls[index]

    def can_batch(self, batch, model_inputs):
        return (super().can_batch(batch, model_inputs)
                and len({row.resource_step_info.batch_key for row in model_inputs}) == 1)

    def cg_key_info(self, graph_walk, per_request_info, per_request_input_metadata=None, **kwargs):
        _walk(graph_walk)
        snapshots = per_request_input_metadata or {}
        keys = set()
        for rid, info in per_request_info.items():
            counts = snapshots[rid].dynamic_loop_iter_counts if rid in snapshots else None
            keys.add(self._call_for_step(info, counts)[1].batch_key)
        return next(iter(keys)) if len(keys) == 1 else None

    def split_batches_by_capture_key(self, graph_walk):
        return graph_walk == "imagine"

    def check_stop(self, request_id, request_info, outputs):
        frame, call = self._call_for_step(request_info)
        return {"token_loop"} if call is self.schedules[frame][-1] else set()


class _WorldSampling:
    def _sample_result(self, result, observation_tokens, reward_class, ending_class, call):
        if call.kind == "action":
            reward_class = sample(self.reward_sampler, result.logits_rewards[:, 0]).reshape(-1, 1)
            ending_class = sample(self.ending_sampler, result.logits_ends[:, 0]).reshape(-1, 1)
        if call.sample_index is not None:
            # Decoder feedback may still refer to the previous frame's codes.
            observation_tokens = observation_tokens.clone()
            observation_tokens[:, call.sample_index] = sample(
                self.observation_sampler, result.logits_observations[:, 0],
            )
        return {
            "observation_tokens": observation_tokens,
            "reward_class": reward_class,
            "ending_class": ending_class,
        }


class WorldSubmodule(_WorldSampling, _WorldCalls, ARNodeSubmodule):
    def __init__(self, network, max_rollout_horizon=20, max_batch_size=4, enable_cuda_graphs=True):
        super().__init__()
        self._world_settings(max_rollout_horizon, max_batch_size, enable_cuda_graphs)
        self.network = network

    def bind_state(self, handles):
        self.kv = handles["world_kv"]
        self.observation_sampler = handles["observation_sampler"]
        self.reward_sampler = handles["reward_sampler"]
        self.ending_sampler = handles["ending_sampler"]

    def get_input_sequence_len(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        return InputSeqLenInfo(self._call_for_step(fwd_info)[1].span)

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs):
        _walk(graph_walk)
        frame, call = self._call_for_step(fwd_info)
        carry = {name: _tensor(inputs, name, (16,) if name == "observation_tokens" else (1,))
                 for name in WORLD_CARRY}
        actions = _tensor(inputs, "actions", (fwd_info.step_metadata["iris_horizon"],))
        if any(tensor.device != actions.device for tensor in carry.values()):
            raise ValueError("IRIS actions and carry tensors must share one device.")
        if call.kind == "prime":
            tokens = carry["observation_tokens"]
        elif call.kind == "action":
            tokens = actions[frame:frame + 1]
        else:
            tokens = carry["observation_tokens"][call.input_index:call.input_index + 1]
        return ARNodeInputs(
            input_ids=tokens, input_seq_len=call.span, tensor_inputs=carry,
            kwargs={"call": call}, resource_step_info=call,
        )

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        _rows(request_ids, inputs)
        call = inputs[0].resource_step_info
        if any(row.resource_step_info.batch_key != call.batch_key for row in inputs):
            raise ValueError("IRIS world rows must have the same call batch key.")
        state = {"world_kv": ArrayStep()}
        if call.sample_index is not None:
            state["observation_sampler"] = SampleStep(apply_penalty=False, apply_filters=False)
        if call.kind == "action":
            state.update({key: SampleStep(apply_penalty=False, apply_filters=False)
                          for key in ("reward_sampler", "ending_sampler")})
        return SubmoduleStep(
            segments=[Segment(rid, call.label, inp.input_seq_len)
                      for rid, inp in zip(request_ids, inputs, strict=True)],
            state=state,
            cg_key_info=call.batch_key,
        )

    def get_accelerator_graph_configs(self, device, tp_world_size=1):
        if not self.capture_enabled:
            return []
        if tp_world_size != 1:
            raise ValueError("IRIS capture requires an unsharded node.")
        calls = {call.batch_key: call for schedule in self.schedules for call in schedule}
        return self._captures([(key, ARNodeInputs(
            input_ids=torch.zeros(call.span, dtype=torch.int64, device=device), input_seq_len=call.span,
            tensor_inputs={name: torch.zeros(16 if name == "observation_tokens" else 1,
                                             dtype=torch.int64, device=device) for name in WORLD_CARRY},
            kwargs={"call": call}, resource_step_info=call,
        )) for key, call in calls.items()])

    def preprocess(self, graph_walk, engine_inputs, inputs):
        row = inputs[0]
        return {
            "tokens": _stack([inp.input_ids for inp in inputs]),
            **{name: _stack([inp.tensor_inputs[name] for inp in inputs]) for name in row.tensor_inputs},
            "call": row.resource_step_info,
        }

    def _attend(self, layer, q, k, v):
        return add_read(self.kv, layer, q, k=k, v=v)

    def compute(self, tokens, call):
        return self.network(tokens, positions(self.kv), call, self._attend)

    def _forward_tensors(self, tokens, observation_tokens, reward_class, ending_class, call):
        result = self.compute(tokens, call)
        return self._sample_result(result, observation_tokens, reward_class, ending_class, call)

    def forward(self, graph_walk, engine_inputs, **inputs):
        return {name: [value[0]] for name, value in self._forward_tensors(**inputs).items()}

    def forward_batched(self, graph_walk, engine_inputs, **inputs):
        return BatchedModelOutput(row_outputs=self._forward_tensors(**inputs))
