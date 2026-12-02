"""FP32 IRIS nodes using engine-owned state and an eager, single-row baseline."""

import torch

from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, add_read, positions, sample
from mstar.model.iris.components import Tokenizer
from mstar.model.iris.config import IMAGE_SHAPE, OBSERVATION_TOKENS, IRISConfig
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.schedule import frame_calls
from mstar.model.submodule_base import ARNodeInputs, ARNodeSubmodule, InputSeqLenInfo, NodeInputs, NodeSubmodule


def _tensor(inputs, name, shape, dtype=torch.int64):
    values = inputs.get(name, [])
    if len(values) != 1 or not isinstance(values[0], torch.Tensor):
        raise ValueError(f"IRIS {name} requires exactly one tensor.")
    value = values[0]
    if value.dtype != dtype or tuple(value.shape) != shape:
        raise ValueError(f"IRIS {name} requires {dtype} shaped {shape}.")
    return value


def _one_row(request_ids, inputs):
    if len(request_ids) != 1 or len(inputs) != 1:
        raise ValueError("IRIS's eager baseline supports one request per step.")


def _walk(graph_walk):
    if graph_walk != "imagine":
        raise ValueError(f"Unknown IRIS graph walk: {graph_walk!r}")


class _FP32:
    disable_autocast = True
    disable_torch_compile = True
    float32_matmul_precision = "highest"
    cudnn_allow_tf32 = False


class ImageSubmodule(_FP32, NodeSubmodule):
    def __init__(self, tokenizer, decode=False):
        super().__init__()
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
        _one_row(request_ids, inputs)
        kind = "decoder" if self.decode else "encoder"
        return SubmoduleStep(state={
            f"{kind}_features_{size}": ArrayStep(
                segments=tuple(Segment(rid, f"spatial_{size}", size * size) for rid in request_ids),
                keep=False,
            ) for size in (4, 8, 16)
        })

    def preprocess(self, graph_walk, engine_inputs, inputs):
        if len(inputs) != 1:
            raise ValueError("IRIS's image baseline supports one request per step.")
        return {name: tensor.unsqueeze(0) for name, tensor in inputs[0].tensor_inputs.items()}

    def _attend(self, q, k, v, label):
        handle = self.features[label]
        handle.add(0, k=k, v=v, keep=False)
        return handle.read(0, q)

    def forward(self, graph_walk, engine_inputs, **inputs):
        if not self.decode:
            tokens = Tokenizer.encode(self, inputs["initial_image"], self._attend).tokens
            return {
                "observation_tokens": [tokens[0]],
                "reward_class": [tokens.new_ones(1)],
                "ending_class": [tokens.new_zeros(1)],
            }
        frames = Tokenizer.decode_tokens(self, inputs["observation_tokens"], self._attend)
        return {
            **{name: [inputs[name][0]] for name in WORLD_CARRY},
            "frames": [(frames * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()],
            "reward": [inputs["reward_class"][0].to(torch.float32) - 1],
            "ending": [inputs["ending_class"][0].to(torch.bool)],
        }


class WorldSubmodule(_FP32, ARNodeSubmodule):
    def __init__(self, network, max_rollout_horizon=20):
        super().__init__()
        self.network = network
        config = IRISConfig(max_rollout_horizon=max_rollout_horizon)
        self.schedules = tuple(frame_calls(frame) for frame in range(config.max_rollout_horizon))

    def bind_state(self, handles):
        self.kv = handles["world_kv"]
        self.observation_sampler = handles["observation_sampler"]
        self.reward_sampler = handles["reward_sampler"]
        self.ending_sampler = handles["ending_sampler"]

    def _call_for_step(self, fwd_info):
        horizon = fwd_info.step_metadata.get("iris_horizon")
        if type(horizon) is not int or not 1 <= horizon <= len(self.schedules):
            raise ValueError("IRIS requires a validated iris_horizon.")
        counts = fwd_info.dynamic_loop_iter_counts
        frame, index = counts.get("rollout_loop", 0), counts.get("token_loop", 0)
        if type(frame) is not int or not 0 <= frame < horizon:
            raise ValueError("IRIS rollout_loop index is outside the request.")
        calls = self.schedules[frame]
        if type(index) is not int or not 0 <= index < len(calls):
            raise ValueError("IRIS token_loop index is outside the frame schedule.")
        return frame, calls[index]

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
        _one_row(request_ids, inputs)
        call = inputs[0].resource_step_info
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
        )

    def preprocess(self, graph_walk, engine_inputs, inputs):
        if len(inputs) != 1:
            raise ValueError("IRIS's world-model baseline supports one request per step.")
        row = inputs[0]
        return {
            "tokens": row.input_ids.unsqueeze(0),
            **{name: tensor.unsqueeze(0) for name, tensor in row.tensor_inputs.items()},
            "call": row.resource_step_info,
        }

    def _attend(self, layer, q, k, v):
        return add_read(self.kv, layer, q, k=k, v=v)

    def compute(self, tokens, call):
        return self.network(tokens, positions(self.kv), call, self._attend)

    def forward(self, graph_walk, engine_inputs, tokens, observation_tokens, reward_class, ending_class, call):
        result = self.compute(tokens, call)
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
            "observation_tokens": [observation_tokens[0]],
            "reward_class": [reward_class[0]],
            "ending_class": [ending_class[0]],
        }

    def check_stop(self, request_id, request_info, outputs):
        frame, call = self._call_for_step(request_info)
        return {"token_loop"} if call is self.schedules[frame][-1] else set()
