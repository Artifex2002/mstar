"""Generate the GPU parity fixture using pinned, unmodified original IRIS forwards.

Training-only imports are isolated so no Atari ROMs, datasets or LPIPS weights
are needed. This runs in its own process; it never imports M* model computation.
"""

import argparse
import ast
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

REFERENCE_COMMIT = "24326aaaa283c527f42b89b44cfdecf2665a7a16"
CHECKPOINT_SHA256 = "169e3669b7d1901990b4ebce35ff8f3355610fae393e6a587fd62c40faf790f4"


def original_modules(root):
    """Import the original inference modules without importing its training package."""
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if actual != REFERENCE_COMMIT:
        raise ValueError(f"Expected original IRIS revision {REFERENCE_COMMIT}, got {actual}")
    subprocess.run(["git", "diff", "--exit-code", "--", "src/models", "src/utils.py", "config"], cwd=root, check=True)
    for name, directory in (("iris_reference", root / "src/models"),
                            ("iris_reference.tokenizer", root / "src/models/tokenizer")):
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    dataset = ModuleType("dataset")
    dataset.Batch = dict  # Type annotation used only by the unused training methods.
    sys.modules["dataset"] = dataset
    utils = ModuleType("utils")
    utils.__dict__.update(torch=torch, nn=torch.nn)
    parsed = ast.parse((root / "src/utils.py").read_text())
    # Execute the original definitions, not replacements for initialization or inference.
    selected = [node for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in {"init_weights", "LossWithIntermediateLosses"}]
    assert len(selected) == 2
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(root / "src/utils.py"), "exec"), utils.__dict__)
    sys.modules["utils"] = utils

    class TrainingOnlyLPIPS:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("LPIPS is training-only; the reference must use with_lpips=False")

    lpips = ModuleType("iris_reference.tokenizer.lpips")
    lpips.LPIPS = TrainingOnlyLPIPS
    sys.modules[lpips.__name__] = lpips
    tokenizer = importlib.import_module("iris_reference.tokenizer.tokenizer")
    sys.modules["iris_reference.tokenizer"].Tokenizer = tokenizer.Tokenizer
    nets = importlib.import_module("iris_reference.tokenizer.nets")
    world = importlib.import_module("iris_reference.world_model")
    return tokenizer, nets, world


@torch.inference_mode()
def generate(reference_repo, checkpoint, output):
    import yaml

    digest = hashlib.file_digest(checkpoint.open("rb"), "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Breakout checkpoint SHA256 mismatch")
    tokenizer_module, nets, world_module = original_modules(reference_repo)
    tokenizer_config = yaml.safe_load((reference_repo / "config/tokenizer/default.yaml").read_text())
    spatial = nets.EncoderDecoderConfig(**{
        key: value for key, value in tokenizer_config["encoder"]["config"].items() if key != "_target_"
    })
    tokenizer = tokenizer_module.Tokenizer(
        vocab_size=tokenizer_config["vocab_size"], embed_dim=tokenizer_config["embed_dim"],
        encoder=nets.Encoder(spatial), decoder=nets.Decoder(spatial), with_lpips=False,
    ).eval()
    raw = yaml.safe_load((reference_repo / "config/world_model/default.yaml").read_text())
    config = world_module.TransformerConfig(**{key: value for key, value in raw.items() if key != "_target_"})
    world = world_module.WorldModel(512, 4, config).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokenizer.load_state_dict({key.removeprefix("tokenizer."): value for key, value in state.items()
                               if key.startswith("tokenizer.") and not key.startswith("tokenizer.lpips.")}, strict=True)
    world.load_state_dict({key.removeprefix("world_model."): value for key, value in state.items()
                           if key.startswith("world_model.")}, strict=True)
    generator = torch.Generator().manual_seed(123)
    images = torch.rand(2, 3, 64, 64, generator=generator)
    actions = torch.stack([(torch.arange(20) + row) % 4 for row in range(2)])
    codes = tokenizer.encode(images, should_preprocess=True).tokens
    trace = {"initial/observations": images.numpy(), "initial/tokens": codes.numpy(), "input/actions": actions.numpy()}
    cache, call_number = None, 0

    def invoke(tokens):
        nonlocal call_number
        result = world(tokens, past_keys_values=cache)
        prefix = f"call/{call_number:04d}"
        trace[f"{prefix}/tokens"] = tokens.numpy().copy()
        for name in ("output_sequence", "logits_observations", "logits_rewards", "logits_ends"):
            trace[f"{prefix}/{name}"] = getattr(result, name).numpy().copy()
        call_number += 1
        return result

    for frame in range(20):
        # Independent original-IRIS schedule: 16 codes + 17 positions per generated frame.
        if frame % 19 == 0:
            cache = world.transformer.generate_empty_keys_values(2, 340)
            invoke(codes)
        result = invoke(actions[:, frame:frame + 1])
        reward = result.logits_rewards[:, 0].argmax(-1) - 1
        ending = result.logits_ends[:, 0].argmax(-1)
        generated = [result.logits_observations[:, 0].argmax(-1)]
        for index in range(16):
            result = invoke(generated[-1][:, None])
            if index < 15:
                generated.append(result.logits_observations[:, 0].argmax(-1))
        codes = torch.stack(generated, dim=1)
        latent = tokenizer.embedding(codes).transpose(1, 2).reshape(2, 512, 4, 4)
        pixels = tokenizer.decode(latent, should_postprocess=True).clamp(0, 1)
        for name, value in (("tokens", codes), ("reward", reward), ("done", ending), ("frame", pixels)):
            trace[f"step/{frame:04d}/{name}"] = value.numpy().copy()
    assert call_number == 342
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **trace)
    metadata = {"reference_commit": REFERENCE_COMMIT, "checkpoint_sha256": digest,
                "trace_sha256": hashlib.file_digest(output.open("rb"), "sha256").hexdigest(),
                "rows": 2, "frames": 20, "world_calls_per_row": call_number, "device": "cpu",
                "sampling": "greedy fixture; GPU comparisons teacher-force its tokens",
                "torch": torch.__version__}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    generate(args.reference_repo, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
