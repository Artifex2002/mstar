"""Async IRIS partition contracts, frame snapshots and terminal stream draining."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_iris_execution import CHECKPOINT, carry, info
from test_iris_execution import execution as _execution

from mstar.model.iris.async_model import (
    DECODE_WALK,
    DECODER_PARTITION,
    FRAME_STREAMS,
    AsyncImageSubmodule,
    IRISAsyncModel,
)
from mstar.model.iris.components import Tokenizer
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.streaming.chunk_policy import FixedChunkPolicy
from mstar.streaming.stream_buffer import StreamBuffer, StreamChunkInfo

execution = _execution
ROOT = Path(__file__).resolve().parents[2]


def test_matched_settings_and_partition_placement():
    a = yaml.safe_load((ROOT / "configs/iris.yaml").read_text())
    b = yaml.safe_load((ROOT / "configs/iris_async.yaml").read_text())
    assert a.pop("model") == "iris" and b.pop("model") == "iris_async"
    assert a == b
    model = IRISAsyncModel(skip_weight_loading=True)
    assert model.declare_state() == IRISModel().declare_state()
    graphs = model.get_graph_walk_graphs()
    assert set(graphs["imagine"].get_nodes()) == {"image_encoder", "world_model"}
    assert set(graphs[DECODE_WALK].get_nodes()) == {"image_decoder"}
    assert not graphs[DECODE_WALK].get_loops()
    groups = model.get_worker_graphs(str(ROOT / "configs/iris_async.yaml"))
    assert {walk for group in groups for walk in group.graph_walks} == {"imagine", DECODE_WALK}
    topology = model.get_partition_topology()
    assert len(topology.connections) == 3
    for connection in topology.connections:
        assert not connection.chunk_policy_factory().continue_after_producer_done()
    plans = {part.name: part.graph_walks for part in model.get_partitions()}
    assert plans == {"default": {"imagine"}, DECODER_PARTITION: {DECODE_WALK}}


def test_decoder_validates_alignment_terminal_flush_and_capture_walk_without_weights():
    with torch.device("meta"):
        decoder = AsyncImageSubmodule(Tokenizer(), decode=True)
    fwd = replace(info(), graph_walk=DECODE_WALK)
    inputs = dict(zip(FRAME_STREAMS, carry().values(), strict=True))

    def chunks(offset=0, count=1, final=False):
        return SimpleNamespace(stream_chunks={name: StreamChunkInfo(offset, 0, count, final) for name in FRAME_STREAMS})

    for offset, final in ((0, False), (19, True)):
        row = decoder.prepare_inputs(DECODE_WALK, fwd, inputs, input_metadata=chunks(offset, final=final))
        assert row.input_seq_len == 16
        assert set(row.tensor_inputs) == set(WORLD_CARRY)
        assert decoder.can_batch(SimpleNamespace(graph_walk=DECODE_WALK), [row])
    assert decoder.prepare_inputs(DECODE_WALK, fwd, {}, input_metadata=chunks(20, 0, True)) is None
    for metadata in (chunks(20), chunks(count=0), SimpleNamespace(stream_chunks={}),
                     SimpleNamespace(stream_chunks={name: StreamChunkInfo(i, 0, 1, False)
                                                     for i, name in enumerate(FRAME_STREAMS)})):
        with pytest.raises(ValueError):
            decoder.prepare_inputs(DECODE_WALK, fwd, inputs, input_metadata=metadata)
    with pytest.raises(ValueError, match="Unknown"):
        decoder.prepare_inputs("imagine", fwd, inputs, input_metadata=chunks())
    with pytest.raises(ValueError, match="horizon"):
        decoder.prepare_inputs(DECODE_WALK, replace(fwd, step_metadata={"iris_horizon": True}), {},
                               input_metadata=chunks(1, 0, True))
    configs = decoder.get_accelerator_graph_configs("cpu")
    assert len(configs) == 1
    assert configs[0].capture_graph_walk == DECODE_WALK
    assert configs[0].replay_graph_walks == [DECODE_WALK]
    assert configs[0].capture_batch_sizes == [1, 2, 4]


def test_decoder_capture_eligibility_matches_its_consumer_walk():
    with torch.device("meta"):
        decoder = AsyncImageSubmodule(Tokenizer(), decode=True)
    assert decoder.can_use_accelerator_graphs(SimpleNamespace(graph_walk=DECODE_WALK), [])
    assert not decoder.can_use_accelerator_graphs(SimpleNamespace(graph_walk="imagine"), [])


@pytest.mark.parametrize("execution", ["cpu"], indirect=True)
@pytest.mark.parametrize("drain_early", [True, False])
def test_cached_rollout_streams_only_complete_frames_and_drains(execution, drain_early):
    if not CHECKPOINT.is_file():
        pytest.skip("Pinned Breakout checkpoint not cached")
    model = IRISAsyncModel(checkpoint_path=str(CHECKPOINT))
    reference = IRISModel(checkpoint_path=str(CHECKPOINT))
    producer = execution.bind(model.get_submodule("world_model"), "world_model")
    fused = execution.bind(reference.get_submodule("world_model"), "world_model")
    decoder = execution.bind(model.get_submodule("image_decoder"), "image_decoder")
    serial_decoder = execution.bind(reference.get_submodule("image_decoder"), "image_decoder")
    buffers = {name: StreamBuffer(request_id=1, edge_name=name, from_partition="default",
                                  policy=FixedChunkPolicy(1)) for name in FRAME_STREAMS}
    current, target = carry(), carry()
    actions = [torch.arange(20) % 4]
    frames = []
    decoded = []

    def consume():
        while all(buffer.has_chunk_ready() for buffer in buffers.values()):
            chunks = {name: buffer.pop_chunk() for name, buffer in buffers.items()}
            metadata = SimpleNamespace(stream_chunks={name: chunk.info for name, chunk in chunks.items()})
            inputs = {name: [chunk.data["data"]] for name, chunk in chunks.items()}
            fwd = replace(info(), graph_walk=DECODE_WALK)
            prepared = decoder.prepare_inputs(DECODE_WALK, fwd, inputs, input_metadata=metadata)
            if prepared is None:
                decoded.append("terminal")
                continue
            output = execution.execute_batch(decoder, [inputs], [fwd], [1], input_metadata=[metadata])[0]
            index = len([value for value in decoded if value != "terminal"])
            for name in ("frames", "reward", "ending"):
                torch.testing.assert_close(output[name][0], frames[index][name][0], rtol=0, atol=0)
            decoded.append(index)

    for frame in range(20):
        for index in range(len(frame_calls(frame))):
            out = execution.execute_batch(producer, [{**current, "actions": actions}], [info(frame, index)], [1])[0]
            target = execution.execute_batch(fused, [{**target, "actions": actions}], [info(frame, index)], [3])[0]
            current = {name: out[name] for name in WORLD_CARRY}
            for name in WORLD_CARRY:
                torch.testing.assert_close(current[name][0], target[name][0], rtol=0, atol=0)
            stop = producer.check_stop(1, info(frame, index), out)
            final = index == len(frame_calls(frame)) - 1
            assert set(stop.withheld) == (set() if final else set(FRAME_STREAMS))
            if final:
                for name, buffer in buffers.items():
                    uid = frame * 3 + FRAME_STREAMS.index(name)
                    buffer.pre_read_register(uid)
                    buffer.put(uid, out[name][0])
        frames.append(execution.execute_batch(serial_decoder, [target], [info(frame)], [3])[0])
        if drain_early:
            consume()
    for buffer in buffers.values():
        buffer.signal_done(20)
    consume()
    assert [value for value in decoded if value != "terminal"] == list(range(20))
    assert decoded.count("terminal") == int(drain_early)
    assert all(not buffer.has_chunk_ready() for buffer in buffers.values())
