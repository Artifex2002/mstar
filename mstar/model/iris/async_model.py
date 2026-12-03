"""IRIS with a completed-frame stream into an independent decoder partition."""

from mstar.conductor.request_info import DEFAULT_PARTITION, PartitionDefinition
from mstar.graph.base import GraphEdge, GraphNode, Loop, Sequential
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import WalkStep
from mstar.model.iris.graph import WORLD_CARRY, imagination_graph
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.submodules import ImageSubmodule, WorldSubmodule
from mstar.model.submodule_base import EMPTY_INPUT_METADATA, StopCheck
from mstar.streaming.chunk_policy import FixedChunkPolicy
from mstar.streaming.topology import Connection, PartitionTopology, StreamingGraphEdge

DECODER_PARTITION = "frame_decoder"
DECODE_WALK = "decode_frames"
FRAME_STREAMS = ("frame_codes", "frame_reward_class", "frame_ending_class")


def async_graphs(max_frames):
    encode, rollout = imagination_graph(max_frames).sections
    tokens, _decode = rollout.section.sections
    world = tokens.section
    world.outputs.extend(
        StreamingGraphEdge(next_node="image_decoder", name=name, target_partition=DECODER_PARTITION)
        for name in FRAME_STREAMS
    )
    # Only the world emits the frame stream. Its final carry seeds the next frame.
    producer = Sequential(sections=[encode, Loop(
        name=rollout.name, max_iters=rollout.max_iters, outputs=[],
        section=Loop(name=tokens.name, max_iters=tokens.max_iters, section=world,
                     outputs=[GraphEdge(next_node="world_model", name=name) for name in WORLD_CARRY]),
    )])
    decoder = GraphNode(
        name="image_decoder", input_names=set(FRAME_STREAMS), consumes_stream=True,
        # The terminal stream chunk ends this partition; RGB elements are not output tokens.
        outputs=[GraphEdge(next_node=EMIT_TO_CLIENT, name="frames", output_modality="video_frame"),
                 GraphEdge(next_node=EMIT_TO_CLIENT, name="reward", output_modality="scalar"),
                 GraphEdge(next_node=EMIT_TO_CLIENT, name="ending", output_modality="tensor")],
    )
    return {"imagine": producer, DECODE_WALK: decoder}


class IRISAsyncModel(IRISModel):
    def get_graph_walk_graphs(self):
        return async_graphs(self.config.max_rollout_horizon)

    def get_partitions(self):
        return [PartitionDefinition(DEFAULT_PARTITION, {"imagine"}),
                PartitionDefinition(DECODER_PARTITION, {DECODE_WALK})]

    def get_partition_topology(self):
        return PartitionTopology(
            partitions=[DEFAULT_PARTITION, DECODER_PARTITION],
            connections=[Connection(DEFAULT_PARTITION, DECODER_PARTITION, name, lambda: FixedChunkPolicy(1))
                         for name in FRAME_STREAMS],
        )

    def walk_plan(self, partition_name, input_modalities, output_modalities, input_signals, model_kwargs):
        if partition_name == DECODER_PARTITION:
            # Reuse the baseline's validation, including its actual input descriptors.
            super().walk_plan(DEFAULT_PARTITION, input_modalities, output_modalities, input_signals, model_kwargs)
            return [WalkStep(DECODE_WALK, step_metadata={"iris_horizon": self._horizon(model_kwargs)})]
        return super().walk_plan(partition_name, input_modalities, output_modalities, input_signals, model_kwargs)

    def _checkpoint_node_name(self, node_name):
        return {"world_model": "async_world", "image_decoder": "async_decoder"}.get(node_name, node_name)


class AsyncWorldSubmodule(WorldSubmodule):
    def _forward_tensors(self, **inputs):
        carry = super()._forward_tensors(**inputs)
        # Fixed output signatures also work under capture. check_stop withholds unfinished frames.
        return {**carry, **dict(zip(FRAME_STREAMS, (carry[name] for name in WORLD_CARRY), strict=True))}

    def check_stop(self, request_id, request_info, outputs):
        stops = super().check_stop(request_id, request_info, outputs)
        return StopCheck(stops, withheld=() if stops else FRAME_STREAMS)


class AsyncImageSubmodule(ImageSubmodule):
    def prepare_inputs(self, graph_walk, fwd_info, inputs, input_metadata=EMPTY_INPUT_METADATA, **kwargs):
        if graph_walk != DECODE_WALK:
            raise ValueError(f"Unknown IRIS decoder walk: {graph_walk!r}")
        chunks = [input_metadata.stream_chunks.get(name) for name in FRAME_STREAMS]
        horizon = fwd_info.step_metadata.get("iris_horizon")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("IRIS decoder requires a validated iris_horizon")
        if all(chunk is not None and chunk.is_final and chunk.num_items == 0
               and chunk.start_offset == horizon for chunk in chunks):
            # A drained stream sends an empty final chunk so the worker can close its partition.
            return None
        if any(chunk is None or chunk.num_items != 1 for chunk in chunks):
            raise ValueError("IRIS decoder requires one aligned frame per stream")
        offsets = {chunk.start_offset for chunk in chunks}
        if len(offsets) != 1 or not 0 <= next(iter(offsets)) < horizon:
            raise ValueError("IRIS frame streams are misaligned or outside the request")
        return super().prepare_inputs("imagine", fwd_info, {
            name: inputs[stream] for stream, name in zip(FRAME_STREAMS, WORLD_CARRY, strict=True)
        })

    def _forward_tensors(self, **inputs):
        return {name: tensor for name, tensor in super()._forward_tensors(**inputs).items()
                if name not in WORLD_CARRY}

    def can_batch(self, batch, model_inputs):
        return batch.graph_walk == DECODE_WALK and 0 < len(model_inputs) <= self.batch_limit

    def get_accelerator_graph_configs(self, device, tp_world_size=1):
        configs = super().get_accelerator_graph_configs(device, tp_world_size)
        for config in configs:
            config.capture_graph_walk = DECODE_WALK
            # Replay eligibility must name the same consumer walk as capture.
            config.replay_graph_walks = [DECODE_WALK]
        return configs
