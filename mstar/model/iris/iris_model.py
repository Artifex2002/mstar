import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import DEFAULT_PARTITION
from mstar.engine.state import Array, Sampler, SampleSettings
from mstar.graph.base import GraphSection, TensorPointerInfo
from mstar.model.base import KVLabel, Model, ProcessPromptOutput, WalkStep
from mstar.model.iris.config import HF_REPO, IMAGE_SHAPE, IRISConfig
from mstar.model.iris.graph import imagination_graph
from mstar.model.iris.resources import (
    context_epochs,
    iris_state,
    request_kv_layout,
)
from mstar.model.multimodal import PromptPart
from mstar.utils.generation_kwargs import check_seed


class IRISModel(Model):
    """Supplied-action Breakout rollout with engine-owned execution state."""

    PREPROCESS_ONLY_KWARGS = ("actions",)
    INTERNAL_KWARGS = ("iris_horizon",)
    LENGTH_KWARGS = ("iris_horizon",)

    def __init__(
        self,
        model_path_hf: str = HF_REPO,
        game: str = "Breakout",
        max_rollout_horizon: int = 20,
        max_batch_size: int = 4,
        enable_cuda_graphs: bool = True,
        checkpoint_path: str | None = None,
        cache_dir: str | None = None,
        skip_weight_loading: bool = False,
    ) -> None:
        self.config = IRISConfig(
            game=game,
            max_rollout_horizon=max_rollout_horizon,
            max_batch_size=max_batch_size,
            enable_cuda_graphs=enable_cuda_graphs,
        )
        self.model_path_hf = model_path_hf
        if type(skip_weight_loading) is not bool:
            raise ValueError("skip_weight_loading must be a boolean.")
        # The local .pt override is separate from Model.checkpoint_path(), the
        # engine's directory-manifest hook for cross-request prefix caching.
        self._checkpoint_file = checkpoint_path
        self.cache_dir = cache_dir
        self.skip_weight_loading = skip_weight_loading
        self._submodules = {}

    def get_autocast_dtype(self):
        return torch.float32

    def _checkpoint_node_name(self, node_name):
        return node_name

    def get_submodule(
        self, node_name: str, device="cpu", tp_group=None,
        autocast_dtype: torch.dtype | None = None, moe_parallel=None, cfg_group=None,
    ):
        if node_name not in self.nodes:
            raise ValueError(f"Unknown IRIS node: {node_name!r}")
        if self.skip_weight_loading:
            return None
        if ((tp_group is not None and tp_group.world_size != 1)
                or moe_parallel is not None or (cfg_group is not None and cfg_group.world_size != 1)):
            raise ValueError("IRIS does not support model parallelism.")
        if autocast_dtype not in (None, torch.float32):
            raise ValueError("IRIS's reference path requires FP32.")
        from mstar.model.iris.checkpoint import load_submodule, resolve_checkpoint

        key = (node_name, torch.device(device))
        if key not in self._submodules:
            path = resolve_checkpoint(self._checkpoint_file, self.model_path_hf, self.cache_dir)
            self._submodules[key] = load_submodule(
                path, self._checkpoint_node_name(node_name), self.config.max_rollout_horizon, device,
                self.config.max_batch_size, self.config.enable_cuda_graphs,
            )
        return self._submodules[key]

    def get_output_frame_rate(self, modality="video_frame", request_kwargs=None) -> float:
        if modality != "video_frame":
            raise ValueError(f"Unsupported IRIS frame-rate modality: {modality!r}")
        return 15.0

    def postprocess(self, output: torch.Tensor, modality: str, request_kwargs=None) -> bytes:
        output = output.detach().cpu()
        if modality == "video_frame":
            if output.dtype != torch.uint8 or tuple(output.shape) != (1, 64, 64, 3):
                raise ValueError("IRIS video_frame must be uint8 shaped [1, 64, 64, 3].")
        elif modality == "scalar":
            if output.dtype != torch.float32 or tuple(output.shape) != (1,):
                raise ValueError("IRIS reward must be float32 shaped [1].")
            if not ((output == -1) | (output == 0) | (output == 1)).all():
                raise ValueError("IRIS reward must be -1, 0 or 1.")
            return output.numpy().astype("<f4", copy=False).tobytes()
        elif modality == "tensor":
            if output.dtype != torch.bool or tuple(output.shape) != (1,):
                raise ValueError("IRIS ending flag must be bool shaped [1].")
        else:
            raise ValueError(f"Unsupported IRIS output modality: {modality!r}")
        return output.contiguous().numpy().tobytes()

    def request_kwargs(self) -> frozenset[str]:
        return frozenset({"actions"})

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        prompt_parts: list[PromptPart] | None = None,
        **kwargs,
    ) -> ProcessPromptOutput:
        if input_modalities != ["image"]:
            raise ValueError("IRIS requires exactly one image input.")

        if output_modalities != ["video_frame", "scalar", "tensor"]:
            raise ValueError(
                "IRIS requires output_modalities="
                "['video_frame', 'scalar', 'tensor']."
            )

        if prompt not in (None, ""):
            raise ValueError("IRIS does not accept text conditioning.")

        if prompt_parts is not None and (
            len(prompt_parts) != 1
            or prompt_parts[0].modality != "image"
            or prompt_parts[0].index != 0
        ):
            raise ValueError("IRIS requires one image prompt part.")

        if kwargs.get("max_output_tokens") is not None:
            raise ValueError(
                "IRIS derives its horizon from actions; omit max_output_tokens."
            )

        check_seed(kwargs.get("seed"))

        tensors = tensors or {}
        images = tensors.get("image_inputs", [])

        if len(images) != 1 or any(
            items for key, items in tensors.items() if key != "image_inputs"
        ):
            raise ValueError("IRIS requires one image and no other media inputs.")

        image = images[0]
        if (
            not isinstance(image, torch.Tensor)
            or image.device.type != "cpu"
            or image.layout != torch.strided
            or image.dtype != torch.float32
            or tuple(image.shape) != IMAGE_SHAPE
        ):
            raise ValueError(
                "IRIS requires a CPU float32 image shaped [3, 64, 64]."
            )

        if (
            not torch.isfinite(image).all()
            or (image < 0).any()
            or (image > 1).any()
        ):
            raise ValueError("IRIS image values must be finite and in [0, 1].")

        actions = kwargs.get("actions")
        if not isinstance(actions, list):
            raise ValueError("IRIS actions must be a list of integer IDs.")

        horizon = len(actions)
        if not 1 <= horizon <= self.config.max_rollout_horizon:
            raise ValueError(
                "IRIS requires between 1 and "
                f"{self.config.max_rollout_horizon} actions."
            )

        if any(
            type(action) is not int
            or not 0 <= action < self.config.num_actions
            for action in actions
        ):
            raise ValueError(
                "IRIS action IDs must be integers in "
                f"[0, {self.config.num_actions})."
            )

        action_tensor = torch.tensor(actions, dtype=torch.int64)

        return ProcessPromptOutput(
            new_input_tensors={
                "image_inputs": [],
                "initial_image": [image.contiguous()],
                "actions": [action_tensor],
            },
            metadata={
                "iris_horizon": horizon,
                "state_layout": request_kv_layout(horizon),
            },
        )

    def _horizon(self, model_kwargs: dict | None) -> int:
        horizon = (model_kwargs or {}).get("iris_horizon")
        if (
            type(horizon) is not int
            or not 1 <= horizon <= self.config.max_rollout_horizon
        ):
            raise ValueError(
                "IRIS requires a validated iris_horizon from process_prompt."
            )
        return horizon

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        return {
            "imagine": imagination_graph(self.config.max_rollout_horizon),
        }

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        if partition_name != DEFAULT_PARTITION:
            raise ValueError(f"Unknown IRIS partition: {partition_name!r}")
        if input_modalities != ["image"]:
            raise ValueError("IRIS requires exactly one image input.")
        if output_modalities != ["video_frame", "scalar", "tensor"]:
            raise ValueError("IRIS requires output_modalities=['video_frame', 'scalar', 'tensor'].")
        horizon = self._horizon(model_kwargs)
        for name, shape, dtype in (
            ("initial_image", IMAGE_SHAPE, torch.float32),
            ("actions", (horizon,), torch.int64),
        ):
            infos = input_signals.get(name, [])
            if len(infos) != 1 or tuple(infos[0].dims) != shape or infos[0].dtype != dtype:
                raise ValueError(f"IRIS {name} requires one {dtype} descriptor shaped {shape}.")
        return [WalkStep("imagine", step_metadata={"iris_horizon": horizon})]

    def get_max_output_tokens(self, **model_kwargs) -> int:
        return self._horizon(model_kwargs)

    def get_loop_caps(self, **model_kwargs) -> dict[str, int]:
        return {"rollout_loop": self._horizon(model_kwargs)}

    def declare_state(self) -> list[Array | Sampler]:
        return iris_state(self.config.max_rollout_horizon)

    def kernel_settings(self) -> dict[str, dict]:
        return {
            "encoder_attn": {"max_segments_per_request": 1},
            "decoder_attn": {"max_segments_per_request": 1},
        }

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        return {
            "world_kv": {
                epoch.label: KVLabel()
                for epoch in context_epochs(self.config.max_rollout_horizon)
            }
        }

    def get_request_resource_configs(
        self,
        input_modalities: list[str],
        output_modalities: list[str],
        model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        self._horizon(model_kwargs)
        return {
            key: SampleSettings(
                temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
                repetition_penalty=1.0, ignore_eos=True, penalize_prompt=False,
            )
            for key in ("observation_sampler", "reward_sampler", "ending_sampler")
        }
