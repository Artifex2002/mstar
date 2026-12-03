"""Real Rust routing must advance generation independently of image decoding."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
from rust_runtime import Inboxes, build_runtime
from test_graph_runtime import _fwd_info, _ingest, _store_outputs
from test_iris_execution import info

from mstar.api_server.data_worker import PreprocessWorker
from mstar.communication.tensor_uuid import TensorUuidMinter
from mstar.conductor.conductor import Conductor, RequestData
from mstar.conductor.request_info import PartitionState, WalkStep
from mstar.graph.base import GraphEdge, TensorPointerInfo
from mstar.graph.runtime.base import ColumnarEdgeSpecs, RouteInput, SendInput
from mstar.model.base import WorkerGraph
from mstar.model.iris.async_model import DECODE_WALK, DECODER_PARTITION, FRAME_STREAMS, IRISAsyncModel
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.schedule import frame_calls
from mstar.utils.containers import ParallelList
from mstar.worker.step_executor import StepExecutor


@pytest.fixture
def socket_path():
    # macOS's Unix-domain socket path limit is shorter than pytest's default paths.
    with TemporaryDirectory(prefix="iris-done-", dir="/tmp") as directory:
        yield Path(directory)


@pytest.mark.parametrize("horizon", [1, 19, 20])
@pytest.mark.parametrize("report_backlog", [False, True])
def test_decoder_completion_waits_for_stream_end_and_all_rgb_outputs(socket_path, horizon, report_backlog):
    """Real routing/counting reports must not mistake RGB elements for frame tokens.

    A conductor pass may see one decoder report or a backlog of H-1 reports.
    Neither ends the consumer before its terminal chunk. Completion may then
    reach the API before the last frame's three result messages.
    """
    model = IRISAsyncModel(skip_weight_loading=True)
    walk = model.get_graph_walk_graphs()[DECODE_WALK]
    graph = WorkerGraph(section=walk, graph_walks={DECODE_WALK}, ranks=[0], worker_graph_id=0)
    inboxes = Inboxes("worker0", socket_path)
    runtime = build_runtime(
        inboxes=inboxes, my_worker_id="worker0", my_worker_graphs=[graph],
        all_wg_ids_to_graph_walks={0: {DECODE_WALK}}, all_wg_ids_to_dyn_loops={0: set()},
        all_wg_ids_to_nodes={0: {"image_decoder"}},
        node_to_partition={"image_decoder": DECODER_PARTITION},
        sharding_config=model.get_sharding_config(str(Path(__file__).resolve().parents[2] / "configs/iris_async.yaml")),
    )
    rid = runtime.add_request(
        request_id="rid", partition=DECODER_PARTITION, graph_walk=DECODE_WALK,
        partition_worker_graph_ids=[0], worker_graph_to_workers=ParallelList([0], [["worker0"]]), loop_caps={},
    )
    c = object.__new__(Conductor)
    c.enable_prof = False
    c.producer_triggered_partitions = set()
    c._client_streams = {}
    c._walk_inputs = {DECODE_WALK: ()}
    c._walk_persists = {DECODE_WALK: frozenset()}
    c._repeating_walks = frozenset({DECODE_WALK})
    c._un_persist_tensors = lambda *args: None
    c._set_partition_worker_graph_ids = lambda *args: None
    state = PartitionState(DECODER_PARTITION, DECODE_WALK, current_worker_graph_ids={0},
                           plan=[WalkStep(DECODE_WALK)])
    request = RequestData(
        persist_signals={}, persist_signal_ref_cnt={}, worker_graph_to_workers={0: ["worker0"]},
        all_worker_graph_ids={0}, max_output_tokens=model.get_max_output_tokens(iris_horizon=horizon),
        random_seed=0, resource_configs={}, partition_states={
            "default": PartitionState("default", "imagine", is_done=True), DECODER_PARTITION: state,
        },
    )
    c.requests = {"rid": request}
    api = object.__new__(PreprocessWorker)
    api.received_chunk_counts = {"rid": {}}
    counter = SimpleNamespace(tensor_manager=runtime.tensor_store)
    minter = TensorUuidMinter("worker0")
    pending = []
    for frame in range(horizon):
        _ingest(runtime, rid, [GraphEdge(next_node="image_decoder", name=name) for name in FRAME_STREAMS])
        assert runtime.pop_rids("image_decoder", DECODE_WALK, [rid], check_ready=True)
        signals = runtime.get_output_signals("image_decoder", DECODE_WALK)
        values = {"frames": [torch.zeros(1, 64, 64, 3, dtype=torch.uint8)],
                  "reward": [torch.zeros(1)], "ending": [torch.zeros(1, dtype=torch.bool)]}
        stored = _store_outputs(runtime.tensor_store, minter, rid, values)
        uuids = [stored[name][0] for name in signals]
        out = runtime.complete_and_route_batch(RouteInput(
            partition=DECODER_PARTITION, graph_walk=DECODE_WALK, node_name="image_decoder",
            output_signals=signals, wg_ids=ParallelList([rid], [0]), tensors=uuids, num_tensors=[1] * len(signals),
        ))
        counts = StepExecutor._count_new_tokens(counter, out.new_token_output_idxs,
                                                [rid] * len(signals), uuids, signals, list(range(len(signals))))
        if frame == horizon - 1:
            runtime.mark_partition_done(rid, DECODER_PARTITION)
        runtime.send_outputs(SendInput(out.completion_id,
            ParallelList([rid], [_fwd_info(DECODE_WALK, DECODER_PARTITION)]),
            ParallelList([rid], [counts.get(rid, {})])))
        messages = inboxes.take()
        pending.extend(message.body for peer, message in messages if peer == "conductor")
        results = [message.body for peer, message in messages if peer == "api_server"]
        assert len(results) == 3
        if frame < horizon - 1:
            for result in results:
                received = api.received_chunk_counts["rid"]
                received[result.graph_edge.name] = received.get(result.graph_edge.name, 0) + 1
        if not report_backlog or frame >= horizon - 2:
            queued = [part for report in pending for part in c._process_worker_graphs_done(report)]
            pending.clear()
            for part in queued:
                done = c._process_done_forward("rid", part)
                assert done == (frame == horizon - 1), (frame, horizon, state.num_output_tokens)
        if frame == horizon - 1:
            assert request.output_chunk_counts == dict.fromkeys(values, horizon)
            assert not api.received_final_chunks("rid", request.output_chunk_counts)
            for result in results:
                received = api.received_chunk_counts["rid"]
                received[result.graph_edge.name] = received.get(result.graph_edge.name, 0) + 1
            assert api.received_final_chunks("rid", request.output_chunk_counts)
    assert state.is_done
    runtime.remove_request(rid)
    runtime.tensor_store.release_request(rid, force=True)


@pytest.mark.parametrize("horizon", [1, 19, 20])
def test_generation_routes_one_snapshot_per_frame_without_waiting_for_decoder(horizon):
    model = IRISAsyncModel(skip_weight_loading=True)
    path = Path(__file__).resolve().parents[2] / "configs/iris_async.yaml"
    graphs = model.get_worker_graphs(str(path))
    for index, graph in enumerate(graphs):
        graph.worker_graph_id = index
    producer_id = next(graph.worker_graph_id for graph in graphs if "imagine" in graph.graph_walks)
    with TemporaryDirectory(prefix="iris-async-", dir="/tmp") as directory:
        runtime = build_runtime(
            inboxes=Inboxes("worker0", directory), my_worker_id="worker0", my_worker_graphs=graphs,
            all_wg_ids_to_graph_walks={graph.worker_graph_id: graph.graph_walks for graph in graphs},
            all_wg_ids_to_dyn_loops={graph.worker_graph_id: set(graph.section.get_loops()) for graph in graphs},
            all_wg_ids_to_nodes={graph.worker_graph_id: set(graph.section.get_nodes()) for graph in graphs},
            node_to_partition={"image_encoder": "default", "world_model": "default", "image_decoder": "frame_decoder"},
            sharding_config=model.get_sharding_config(str(path)),
        )
        store, minter = runtime.tensor_store, TensorUuidMinter("worker0")
        rid = runtime.add_request(
            request_id="async-routing", partition="default", graph_walk="imagine",
            partition_worker_graph_ids=[producer_id],
            worker_graph_to_workers=ParallelList([graph.worker_graph_id for graph in graphs],
                                                [["worker0"] for _ in graphs]),
            loop_caps={"rollout_loop": horizon},
        )

        def put(tensor):
            uuid = minter.mint()
            store.put_tensor(rid, uuid, tensor, TensorPointerInfo(
                dims=list(tensor.shape), dtype=tensor.dtype, stride=list(tensor.stride()),
                nbytes=tensor.nbytes, address=tensor.data_ptr(), uuid=uuid,
                source_session_id="iris-async-test", source_entity="worker0",
            ))
            store.increment_ref(uuid)
            return uuid

        current_frame = 0
        streamed = []

        def run(node, expected_inputs, outputs, final=False, last=False):
            ready = runtime.get_ready_nodes(set())
            assert [(item.node_name, item.rids) for item in ready] == [(node, [rid])]
            popped = runtime.pop_rids(node, "imagine", [rid], check_ready=True)
            edges = popped.input_edges.to_edges(store, is_streaming=False, next_node=node)
            assert {edge.name: edge.tensor_info[0].uuid for edge in edges} == expected_inputs
            if final:
                runtime.stop_loops_batched("default", "imagine", node, ParallelList([rid], [["token_loop"]]))
            runtime.cleanup_consumed_inputs(node, [rid], [producer_id])
            signals = runtime.get_output_signals(node, "imagine")
            out = runtime.complete_and_route_batch(RouteInput(
                partition="default", graph_walk="imagine", node_name=node, output_signals=signals,
                wg_ids=ParallelList([rid], [producer_id]),
                tensors=[outputs[name] for name in signals if name in outputs],
                num_tensors=[int(name in outputs) for name in signals],
            ))
            assert not out.new_token_output_idxs
            assert set(out.local_streaming_by_signal) == (set(FRAME_STREAMS) if final else set())
            if final:
                for name, rows in out.local_streaming_by_signal.items():
                    assert rows.keys == [rid] and rows.values == [outputs[name]]
                streamed.append(current_frame)
            done = runtime.send_outputs(SendInput(
                completion_id=out.completion_id, per_request_info=ParallelList([rid], [info()]),
                new_token_counts=ParallelList([rid], [{}]),
            ))
            assert done == ([rid] if last else [])

        initial = {"initial_image": put(torch.zeros(3, 64, 64)), "actions": put(torch.arange(horizon) % 4)}
        block = ColumnarEdgeSpecs.empty()
        for name, node in (("initial_image", "image_encoder"), ("actions", "world_model")):
            block.add(rid, name, [initial[name]], False, next_node=node)
        try:
            assert runtime.ingest_inputs_batch(block) == []
            for uuid in initial.values():
                store.dereference(uuid)
            carry = {name: put(torch.zeros(16 if name == "observation_tokens" else 1, dtype=torch.int64))
                     for name in WORLD_CARRY}
            run("image_encoder", {"initial_image": initial["initial_image"]}, carry)
            for current_frame in range(horizon):
                for index in range(len(frame_calls(current_frame))):
                    expected = {"actions": initial["actions"], **carry}
                    carry = {
                        name: put(torch.full((16 if name == "observation_tokens" else 1,),
                                             current_frame * 100 + index, dtype=torch.int64)) for name in WORLD_CARRY
                    }
                    final = index == len(frame_calls(current_frame)) - 1
                    outputs = {**carry, **(dict(zip(FRAME_STREAMS, carry.values(), strict=True)) if final else {})}
                    run("world_model", expected, outputs, final=final, last=final and current_frame == horizon - 1)
            assert streamed == list(range(horizon))
            assert runtime.get_ready_nodes(set()) == []
            assert DECODE_WALK in {walk for graph in graphs for walk in graph.graph_walks}
        finally:
            runtime.remove_request(rid)
            store.release_request(rid, force=True)
