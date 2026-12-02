"""The same IRIS request contract with separately scheduled prediction heads."""

from dataclasses import replace

from mstar.engine.state import Sampler
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.split_graph import WORLD_HEADS, split_imagination_graph


class IRISSplitModel(IRISModel):
    def get_graph_walk_graphs(self):
        return {"imagine": split_imagination_graph(self.config.max_rollout_horizon)}

    def declare_state(self):
        return [
            replace(state, nodes={WORLD_HEADS}) if isinstance(state, Sampler) else state
            for state in super().declare_state()
        ]

    def _checkpoint_node_name(self, node_name):
        return "world_backbone" if node_name == "world_model" else node_name
