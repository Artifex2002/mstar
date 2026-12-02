"""Pinned Breakout checkpoint resolution and strict inference-weight loading."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch

from mstar.model.iris.components import Tokenizer, WorldBackbone, WorldHeads, WorldNetwork
from mstar.model.iris.config import (
    CHECKPOINT_FILE,
    CHECKPOINT_REVISION,
    CHECKPOINT_SHA256,
    HF_REPO,
)


def resolve_checkpoint(local_path=None, repository=HF_REPO, cache_dir=None) -> Path:
    if local_path is None:
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            repository, CHECKPOINT_FILE, revision=CHECKPOINT_REVISION, cache_dir=cache_dir,
        )
    path = Path(local_path)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"IRIS checkpoint SHA256 mismatch: {path}")
    return path


def inference_state(state: Mapping) -> tuple[dict, dict]:
    tokenizer, world = {}, {}
    for key, value in state.items():
        if key.startswith(("actor_critic.", "tokenizer.lpips.")):
            continue
        if key.startswith("tokenizer."):
            target, relative = tokenizer, key.removeprefix("tokenizer.")
        elif key.startswith("world_model."):
            relative = key.removeprefix("world_model.")
            # Causal masks and head-selection tables are replaced by declared steps.
            if relative.endswith((".mask", ".indices")):
                continue
            relative = relative.removeprefix("transformer.")
            relative = relative.replace("embedder.embedding_tables.0.", "action_embedding.")
            relative = relative.replace("embedder.embedding_tables.1.", "observation_embedding.")
            relative = relative.replace(".head_module.", ".")
            target = world
        else:
            raise ValueError(f"Unknown IRIS checkpoint key: {key}")
        if not isinstance(value, torch.Tensor) or relative in target:
            raise ValueError(f"Invalid or duplicate IRIS checkpoint entry: {key}")
        target[relative] = value
    return tokenizer, world


def load_submodule(path: Path, node_name: str, max_rollout_horizon: int, device,
                   max_batch_size=4, enable_cuda_graphs=True):
    from mstar.model.iris.submodules import ImageSubmodule, WorldSubmodule

    world = node_name in ("world_model", "world_backbone", "world_heads", "async_world", "frame_world")
    if not world and node_name not in ("image_encoder", "image_decoder", "async_decoder"):
        raise ValueError(f"Unknown IRIS checkpoint node: {node_name!r}")

    state = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer_state, world_state = inference_state(state)
    # Loading with assign avoids allocating random copies of all checkpoint parameters.
    with torch.device("meta"):
        network = WorldNetwork() if world else Tokenizer()
    network.load_state_dict(world_state if world else tokenizer_state, strict=True, assign=True)
    if node_name == "frame_world":
        from mstar.model.iris.frame_model import FrameWorldSubmodule

        module = FrameWorldSubmodule(network, max_rollout_horizon, max_batch_size, enable_cuda_graphs)
    elif node_name in ("async_world", "async_decoder"):
        from mstar.model.iris.async_model import AsyncImageSubmodule, AsyncWorldSubmodule

        module = (AsyncWorldSubmodule(network, max_rollout_horizon, max_batch_size, enable_cuda_graphs)
                  if world else AsyncImageSubmodule(network, decode=True, max_batch_size=max_batch_size,
                                                    enable_cuda_graphs=enable_cuda_graphs))
    elif node_name == "world_model":
        module = WorldSubmodule(network, max_rollout_horizon, max_batch_size, enable_cuda_graphs)
    elif world:
        from mstar.model.iris.split_submodules import WorldBackboneSubmodule, WorldHeadsSubmodule

        if node_name == "world_backbone":
            module = WorldBackboneSubmodule(
                WorldBackbone(network), max_rollout_horizon, max_batch_size, enable_cuda_graphs,
            )
        else:
            module = WorldHeadsSubmodule(
                WorldHeads(network), max_rollout_horizon, max_batch_size, enable_cuda_graphs,
            )
    else:
        module = ImageSubmodule(network, decode=node_name == "image_decoder",
                                max_batch_size=max_batch_size, enable_cuda_graphs=enable_cuda_graphs)
    # The wrapper owns only the requested node's parameters; unused checkpoint tensors expire here.
    return module.to(device=device, dtype=torch.float32).eval()
