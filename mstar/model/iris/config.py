from dataclasses import dataclass

HF_REPO = "eloialonso/iris"
CHECKPOINT_FILE = "pretrained_models/Breakout.pt"
CHECKPOINT_REVISION = "c0539e99adf924d44be0f19b12de00639daa5550"
CHECKPOINT_SHA256 = "169e3669b7d1901990b4ebce35ff8f3355610fae393e6a587fd62c40faf790f4"
IMAGE_SHAPE = (3, 64, 64)

OBSERVATION_TOKENS = 16
OBSERVATION_VOCAB_SIZE = 512

TRANSFORMER_LAYERS = 10
TRANSFORMER_HEADS = 4
TRANSFORMER_HEAD_DIM = 64

TOKENS_PER_BLOCK = OBSERVATION_TOKENS + 1
CONTEXT_BLOCKS = 20
CONTEXT_TOKENS = TOKENS_PER_BLOCK * CONTEXT_BLOCKS

FRAMES_PER_CONTEXT = (
    CONTEXT_TOKENS - OBSERVATION_TOKENS
) // TOKENS_PER_BLOCK

TOKENIZER_ATTENTION_CHANNELS = 64


@dataclass(frozen=True)
class IRISConfig:
    """Checkpoint selection and the deployment's supplied-action limit."""

    game: str = "Breakout"
    max_rollout_horizon: int = 20
    max_batch_size: int = 4
    enable_cuda_graphs: bool = True

    def __post_init__(self) -> None:
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer.")
        if type(self.enable_cuda_graphs) is not bool:
            raise ValueError("enable_cuda_graphs must be a boolean.")
        if self.game != "Breakout":
            raise ValueError(
                "Only Breakout is supported until other checkpoints are validated."
            )

        if (
            type(self.max_rollout_horizon) is not int
            or self.max_rollout_horizon < 1
        ):
            raise ValueError(
                "max_rollout_horizon must be an integer greater than zero."
            )

    @property
    def checkpoint_file(self) -> str:
        return f"pretrained_models/{self.game}.pt"

    @property
    def num_actions(self) -> int:
        return 4
