"""Split only the backbone/head boundary of the fused imagination graph."""

from mstar.graph.base import GraphEdge, GraphNode, Loop, Sequential
from mstar.model.iris.graph import WORLD_CARRY, imagination_graph

WORLD_HIDDEN = "world_hidden"
WORLD_HEADS = "world_heads"
BACKBONE_CARRY = {name: f"backbone_{name}" for name in WORLD_CARRY}


def split_imagination_graph(max_frames):
    # Reuse the baseline encoder, decoder, placement flags and loop limits.
    encode, rollout = imagination_graph(max_frames).sections
    tokens, decode = rollout.section.sections
    backbone = tokens.section
    backbone.outputs = [
        GraphEdge(next_node=WORLD_HEADS, name=name)
        for name in (WORLD_HIDDEN, *BACKBONE_CARRY.values())
    ]
    heads = GraphNode(
        name=WORLD_HEADS,
        input_names={WORLD_HIDDEN, *BACKBONE_CARRY.values()},
        outputs=[GraphEdge(next_node="world_model", name=name) for name in WORLD_CARRY],
        enable_async_scheduling=False,
    )
    # Reconstruct loops so their I/O signatures include the new node.
    return Sequential(sections=[encode, Loop(
        name=rollout.name, max_iters=rollout.max_iters, outputs=rollout.outputs,
        section=Sequential(sections=[Loop(
            name=tokens.name, max_iters=tokens.max_iters, outputs=tokens.outputs,
            section=Sequential(sections=[backbone, heads]),
        ), decode]),
    )])
