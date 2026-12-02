"""Real Rust routing must advance generation independently of image decoding."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from rust_runtime import Inboxes, build_runtime
from test_iris_execution import info

from mstar.communication.tensor_uuid import TensorUuidMinter
from mstar.graph.base import TensorPointerInfo
from mstar.graph.runtime.base import ColumnarEdgeSpecs, RouteInput, SendInput
from mstar.model.iris.async_model import DECODE_WALK, FRAME_STREAMS, IRISAsyncModel
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.schedule import frame_calls
from mstar.utils.containers import ParallelList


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
