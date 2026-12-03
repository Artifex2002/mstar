"""Drive IRIS's declared graph through Rust using synthetic CPU node outputs."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from rust_runtime import Inboxes, build_runtime

from mstar.api_server.request_types import ResultTensors
from mstar.communication.tensor_uuid import TensorUuidMinter
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.graph.base import TensorPointerInfo
from mstar.graph.runtime.base import ColumnarEdgeSpecs, RouteInput, SendInput
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.utils.containers import ParallelList
from mstar.utils.ipc_format import ConductorMessageType


class _GraphOnlyIRIS(IRISModel):
    def get_submodule(self, *args, **kwargs):
        raise AssertionError("Graph routing must not load neural submodules.")


class _Rollout:
    model_cls = _GraphOnlyIRIS
    config_name = "iris.yaml"

    def __init__(self, horizon, inboxes):
        self.model = self.model_cls(max_rollout_horizon=max(20, horizon))
        path = Path(__file__).resolve().parents[2] / "configs" / self.config_name
        worker_graph, = self.model.get_worker_graphs(str(path))
        # The conductor assigns dense deployment IDs after placement.
        worker_graph.worker_graph_id = 0
        self.wg = worker_graph.worker_graph_id
        nodes = set(worker_graph.section.get_nodes())
        self.runtime = build_runtime(
            inboxes=inboxes,
            my_worker_id="worker0",
            my_worker_graphs=[worker_graph],
            all_wg_ids_to_graph_walks={self.wg: {"imagine"}},
            all_wg_ids_to_dyn_loops={self.wg: set(worker_graph.section.get_loops())},
            all_wg_ids_to_nodes={self.wg: nodes},
            node_to_partition=dict.fromkeys(nodes, "default"),
            sharding_config=self.model.get_sharding_config(str(path)),
        )
        self.store = self.runtime.tensor_store
        self.minter = TensorUuidMinter("worker0")
        self.held = set()
        prepared = self.model.process_prompt(
            prompt=None, input_modalities=["image"],
            output_modalities=["video_frame", "scalar", "tensor"],
            tensors={"image_inputs": [torch.zeros(3, 64, 64)]},
            actions=[index % 4 for index in range(horizon)],
        )
        self.info = CurrentForwardPassInfo(
            request_id="iris-routing", graph_walk="imagine", fwd_index=0,
            random_seed=0, max_tokens=horizon,
            step_metadata={"iris_horizon": horizon},
        )
        self.rid = self.runtime.add_request(
            request_id=self.info.request_id, partition="default", graph_walk="imagine",
            partition_worker_graph_ids=[self.wg],
            worker_graph_to_workers=ParallelList([self.wg], [["worker0"]]),
            loop_caps=self.model.get_loop_caps(**prepared.metadata),
        )
        self.initial = {
            name: self.put(prepared.new_input_tensors[name][0])
            for name in ("initial_image", "actions")
        }
        plan, = self.model.walk_plan(
            "default", ["image"], ["video_frame", "scalar", "tensor"],
            {name: [self.store.get_info(uuid)] for name, uuid in self.initial.items()},
            prepared.metadata,
        )
        assert plan.walk == "imagine"
        block = ColumnarEdgeSpecs.empty()
        for name, destination in (("initial_image", "image_encoder"), ("actions", "world_model")):
            block.add(self.rid, name, [self.initial[name]], False, next_node=destination)
        assert self.runtime.ingest_inputs_batch(block) == []
        self.drop_holds(self.initial.values())

    def put(self, tensor):
        uuid = self.minter.mint()
        self.store.put_tensor(self.rid, uuid, tensor, TensorPointerInfo(
            dims=list(tensor.shape), dtype=tensor.dtype, stride=list(tensor.stride()),
            nbytes=tensor.nbytes, address=tensor.data_ptr(), uuid=uuid,
            source_session_id="iris-test", source_entity="worker0",
        ))
        self.store.increment_ref(uuid)
        self.held.add(uuid)
        return uuid

    def drop_holds(self, uuids):
        for uuid in set(uuids):
            self.store.dereference(uuid)
            self.held.remove(uuid)

    def pop(self, node):
        ready = self.runtime.get_ready_nodes(set())
        assert [(item.node_name, item.rids) for item in ready] == [(node, [self.rid])]
        popped = self.runtime.pop_rids(node, "imagine", [self.rid], check_ready=True)
        assert popped is not None
        edges = popped.input_edges.to_edges(self.store, is_streaming=False, next_node=node)
        assert all(len(edge.tensor_info) == 1 for edge in edges)
        assert all(edge.tensor_info[0] is not None for edge in edges), (
            self.info.fwd_index,
            [(edge.name, edge.tensor_info) for edge in edges],
        )
        return {edge.name: edge.tensor_info[0].uuid for edge in edges}

    def complete(self, node, outputs, stop=False):
        # The worker holds reused output tensors while releasing their consumed inputs.
        for uuid in set(outputs.values()) - self.held:
            self.store.increment_ref(uuid)
            self.held.add(uuid)
        if stop:
            self.runtime.stop_loops_batched(
                "default", "imagine", node,
                ParallelList([self.rid], [["token_loop"]]),
            )
        self.runtime.cleanup_consumed_inputs(node, [self.rid], [self.wg])
        signals = self.runtime.get_output_signals(node, "imagine")
        assert set(signals) == set(outputs)
        uuids = [outputs[name] for name in signals]
        out = self.runtime.complete_and_route_batch(RouteInput(
            partition="default", graph_walk="imagine", node_name=node,
            output_signals=signals, wg_ids=ParallelList([self.rid], [self.wg]),
            tensors=uuids, num_tensors=[1] * len(signals),
        ))
        counted = [signals[index] for index in out.new_token_output_idxs]
        # RGB payloads are not output-token IDs; loop caps terminate the rollout.
        assert counted == []
        completed = self.runtime.send_outputs(SendInput(
            completion_id=out.completion_id,
            per_request_info=ParallelList([self.rid], [self.info]),
            new_token_counts=ParallelList([], []),
        ))
        self.info.fwd_index += 1
        # Routing exchanges each producer safety hold for its consumer references.
        self.held.difference_update(outputs.values())
        return completed

    def close(self):
        self.runtime.remove_request(self.rid)
        self.store.release_request(self.rid, force=True)


@pytest.mark.parametrize("horizon", [1, 3, 19, 20, 40])
def test_rollout_routing_caps_feedback_and_client_outputs(horizon):
    # Native ZMQ sockets need short paths even when pytest's tmp_path is long.
    with TemporaryDirectory(prefix="iris-graph-", dir="/tmp") as directory:
        inboxes = Inboxes("worker0", directory)
        rollout = _Rollout(horizon, inboxes)
        try:
            assert rollout.pop("image_encoder") == {"initial_image": rollout.initial["initial_image"]}
            carry = {name: rollout.put(torch.zeros(16 if name == "observation_tokens" else 1, dtype=torch.int64))
                     for name in WORLD_CARRY}
            assert rollout.complete("image_encoder", carry) == []
            expected_client_uuids = []
            for frame in range(horizon):
                calls = frame_calls(frame)
                for index in range(len(calls)):
                    inputs = rollout.pop("world_model")
                    assert inputs == {"actions": rollout.initial["actions"], **carry}
                    loops, = rollout.runtime.get_dynamic_loop_iters([rollout.rid], "default").values
                    assert loops == {"rollout_loop": frame, "token_loop": index}
                    carry = {
                        name: rollout.put(torch.full(
                            (16 if name == "observation_tokens" else 1,),
                            frame * 100 + index, dtype=torch.int64,
                        )) for name in WORLD_CARRY
                    }
                    assert rollout.complete(
                        "world_model", carry,
                        stop=index == len(calls) - 1 and len(calls) < 18,
                    ) == []
                assert rollout.pop("image_decoder") == carry
                client = {name: rollout.put(torch.tensor([frame])) for name in ("frames", "reward", "ending")}
                expected_client_uuids.extend(client.values())
                assert rollout.complete("image_decoder", {**carry, **client}) == (
                    [rollout.rid] if frame == horizon - 1 else []
                )
            assert rollout.runtime.get_ready_nodes(set()) == []

            messages = inboxes.sent
            emitted = [message.body for peer, message in messages if peer == "api_server"]
            assert all(isinstance(body, ResultTensors) for body in emitted)
            assert Counter((body.graph_edge.name, body.modality) for body in emitted) == {
                ("frames", "video_frame"): horizon,
                ("reward", "scalar"): horizon,
                ("ending", "tensor"): horizon,
            }
            assert sorted(body.graph_edge.tensor_info[0].uuid for body in emitted) == sorted(expected_client_uuids)
            for body in emitted:
                info, = body.graph_edge.tensor_info
                frame = rollout.store.get_tensor(info.uuid).item()
                assert body.loop_indices.loop_indices["rollout_loop"] == frame
            done = [message.body for peer, message in messages
                    if peer == "conductor" and message.message_type == ConductorMessageType.WORKER_GRAPHS_DONE]
            assert len(done) == 1
            assert done[0].graph_walk == "imagine"
            assert done[0].new_token_counts == {}
            assert Counter(done[0].output_signal_names) == dict.fromkeys(("frames", "reward", "ending"), horizon)
        finally:
            rollout.close()
