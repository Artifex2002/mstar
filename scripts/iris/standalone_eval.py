"""Matched original-IRIS / real M* Engine rollouts, excluding initial reconstruction.

Timing includes per-request reset/admission, H generated frames, per-frame CPU
output delivery, and teardown. Loading/capture and warmup are excluded. This is
not a worker/conductor/HTTP benchmark. No test fixtures or fake resources run here.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ("frames", "reward", "ending")


def expected_work(horizon):
    return {
        "image_encoder": 1,
        "world_model": 17 * horizon + math.ceil(horizon / 19),
        "image_decoder": horizon,
        "initial_reconstruction": 0,
    }


def pack(records):
    return {
        name: torch.cat([row[name].reshape((-1, 64, 64, 3) if name == "frames" else (-1,)) for row in records])
        .numpy()
        .copy()
        for name in OUTPUTS
    }


def validate_arrays(values, horizon):
    for name, shape, dtype in (
        ("frames", (horizon, 64, 64, 3), np.uint8),
        ("reward", (horizon,), np.float32),
        ("ending", (horizon,), np.bool_),
    ):
        if values[name].shape != shape or values[name].dtype != dtype:
            raise ValueError(f"Invalid {name}: {values[name].shape}, {values[name].dtype}")
    if not np.isin(values["reward"], [-1, 0, 1]).all():
        raise ValueError("Invalid rewards")


class EngineRollout:
    """Production EngineManager/Engine lifecycle; a synchronous B=1 caller."""

    def __init__(self, checkpoint, capture=False, device="cuda:0", greedy=False):
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.distributed.communication import WorkerParallelGroups
        from mstar.engine.resources.kv.transfer import TransferEngineInfo
        from mstar.model.iris.iris_model import IRISModel
        from mstar.worker.engine_manager import EngineManager

        self.device, self.capture, self.greedy = torch.device(device), capture, greedy
        self.model = IRISModel(checkpoint_path=str(checkpoint), enable_cuda_graphs=capture)
        config = yaml.safe_load((ROOT / "configs/iris.yaml").read_text())
        config["model_kwargs"]["enable_cuda_graphs"] = capture
        manager = EngineManager.build(
            node_names=set(self.model.nodes),
            device=self.device,
            model_config=config,
            parallel_groups=WorkerParallelGroups(1, 0),
            transfer_engine_info=TransferEngineInfo("iris-standalone", "local", LocalTransferEngine("localhost")),
            model=self.model,
            graph_runtime=None,
        )
        self.engine = manager.engine
        try:
            manager.warmup_all()
            if capture:
                for name in self.model.nodes:
                    mgmt = self.engine._submodules[name]
                    runner = mgmt.accelerator_graph_runner
                    expected = sum(
                        len(c.capture_batch_sizes) for c in mgmt.submodule.get_accelerator_graph_configs(self.device)
                    )
                    if runner is None or runner.dropped_buckets or len(runner._buckets) != expected:
                        raise RuntimeError(f"{name}: incomplete capture; eager fallback is forbidden")
        except BaseException:
            self.engine.shutdown()
            raise

    def info(self, horizon, seed, frame=0, tick=0):
        from mstar.conductor.request_info import CurrentForwardPassInfo

        return CurrentForwardPassInfo(
            request_id="standalone",
            graph_walk="imagine",
            fwd_index=0,
            random_seed=seed,
            max_tokens=horizon,
            rid_handle=1,
            step_metadata={"iris_horizon": horizon},
            dynamic_loop_iter_counts={"rollout_loop": frame, "token_loop": tick},
        )

    def request_configs(self, horizon, seed):
        from mstar.engine.resources.kv.config import KVReqConfig
        from mstar.engine.state.adapters import kv_layouts, sampling_configs
        from mstar.model.iris.resources import request_kv_layout

        declarations = self.model.declare_state()
        layouts = kv_layouts(declarations, request_kv_layout(horizon), {})["world_kv"]
        cache = KVReqConfig(needed_labels=list(layouts), prefix_cache=False)
        cache.apply_conductor_config(
            kv_layout={key: layout.row() for key, layout in layouts.items()},
            loop_caps=self.model.get_loop_caps(iris_horizon=horizon),
        )
        configs = sampling_configs(
            self.model.get_request_resource_configs([], [], {"iris_horizon": horizon}), declarations
        )
        for key, config in configs.items():
            if self.greedy:
                config.temperature = 0
            config.apply_conductor_config(seed=seed, resource_key=key)
        return {"world_kv": cache, **configs}

    def step(self, node, inputs, info):
        from mstar.engine.engine import ExecutingBatch
        from mstar.engine.resources import StepContext
        from mstar.model.submodule_base import InputMetadata

        batch = ExecutingBatch(
            node_name=node,
            per_request_info={1: info},
            per_request_input_tensors={1: inputs},
            per_request_input_metadata={1: InputMetadata(dynamic_loop_iter_counts=info.dynamic_loop_iter_counts)},
            step_context=StepContext((1,), "imagine", 0, False),
        )
        self.engine.prepare_inputs(batch)
        if batch.failed_requests or tuple(batch.request_ids) != (1,):
            raise RuntimeError(f"{node}: input preparation failed: {batch.failed_requests}")
        lease = self.engine.reserve_replay_slot(batch)
        if self.capture and lease is None:
            raise RuntimeError(f"{node}: eager fallback forbidden")
        outputs = self.engine.exec_and_postprocess(batch)
        if batch.admit_error or batch.failed_requests:
            raise RuntimeError(f"{node}: failed: {batch.admit_error}, {batch.failed_requests}")
        self.engine.after_output_copy(batch)
        self.calls[node] += 1
        return outputs.per_rid_outputs[1]

    @torch.no_grad()
    def rollout(self, image, actions, seed):
        from mstar.model.iris.schedule import frame_calls

        horizon = actions.numel()
        self.calls = Counter()
        self.engine.add_request(1, self.request_configs(horizon, seed), self.info(horizon, seed))
        try:
            carry = self.step("image_encoder", {"initial_image": [image]}, self.info(horizon, seed))
            records = []
            for frame in range(horizon):
                for tick, _ in enumerate(frame_calls(frame)):
                    carry = self.step(
                        "world_model", {**carry, "actions": [actions]}, self.info(horizon, seed, frame, tick)
                    )
                carry = self.step("image_decoder", carry, self.info(horizon, seed, frame))
                records.append({name: carry[name][0].cpu() for name in OUTPUTS})
            return records
        finally:
            self.engine.remove_request(1)

    def close(self):
        self.engine.shutdown()


class OfficialRollout:
    """Pinned original inference modules with a supplied-action loop adapter.

    The adapter omits reset's discarded reconstruction. Original forward methods,
    attention, cache, embeddings and heads run unchanged; sampling uses PyTorch
    Categorical at temperature one (or argmax for the separate greedy check).
    """

    def __init__(self, reference, checkpoint, device="cuda:0", greedy=False):
        from mstar.model.iris.checkpoint import resolve_checkpoint
        from scripts.iris.reference_trace import original_modules

        tokenizer_module, nets, world_module = original_modules(reference)
        tc = yaml.safe_load((reference / "config/tokenizer/default.yaml").read_text())
        spatial = nets.EncoderDecoderConfig(**{k: v for k, v in tc["encoder"]["config"].items() if k != "_target_"})
        tokenizer = tokenizer_module.Tokenizer(
            tc["vocab_size"], tc["embed_dim"], nets.Encoder(spatial), nets.Decoder(spatial), with_lpips=False
        )
        wc = yaml.safe_load((reference / "config/world_model/default.yaml").read_text())
        world = world_module.WorldModel(
            512, 4, world_module.TransformerConfig(**{k: v for k, v in wc.items() if k != "_target_"})
        )
        state = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=True)
        tokenizer.load_state_dict(
            {
                k.removeprefix("tokenizer."): v
                for k, v in state.items()
                if k.startswith("tokenizer.") and not k.startswith("tokenizer.lpips.")
            },
            strict=True,
        )
        world.load_state_dict(
            {k.removeprefix("world_model."): v for k, v in state.items() if k.startswith("world_model.")}, strict=True
        )
        self.tokenizer, self.world = tokenizer.to(device).eval(), world.to(device).eval()
        self.greedy, self.calls = greedy, Counter()

    def draw(self, logits):
        return logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()

    @torch.no_grad()
    def rollout(self, image, actions, seed):
        torch.manual_seed(seed)
        self.calls = Counter(image_encoder=1)
        codes = self.tokenizer.encode(image[None], should_preprocess=True).tokens
        records, cache = [], None
        for frame in range(actions.numel()):
            if frame % 19 == 0:
                cache = self.world.transformer.generate_empty_keys_values(1, 340)
                self.world(codes, past_keys_values=cache)
                self.calls["world_model"] += 1
            output = self.world(actions[frame : frame + 1][None], past_keys_values=cache)
            self.calls["world_model"] += 1
            reward = self.draw(output.logits_rewards[:, 0]).to(torch.float32) - 1
            ending = self.draw(output.logits_ends[:, 0]).to(torch.bool)
            generated = [self.draw(output.logits_observations[:, 0])]
            for i in range(16):
                output = self.world(generated[-1][:, None], past_keys_values=cache)
                self.calls["world_model"] += 1
                if i < 15:
                    generated.append(self.draw(output.logits_observations[:, 0]))
            codes = torch.stack(generated, dim=1)
            latent = self.tokenizer.embedding(codes).transpose(1, 2).reshape(1, 512, 4, 4)
            pixels = self.tokenizer.decode(latent, should_postprocess=True).clamp(0, 1)
            self.calls["image_decoder"] += 1
            records.append(
                {
                    "frames": (pixels * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu(),
                    "reward": reward.cpu(),
                    "ending": ending.cpu(),
                }
            )
        return records

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("official", "eager", "captured"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 19, 20])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.warmup, args.samples, *args.horizons) < 1 or max(args.horizons) > 20:
        parser.error("Use a fresh output and positive counts with horizons <=20")
    if not torch.cuda.is_available():
        parser.error("This performance harness requires CUDA")
    from PIL import Image

    from mstar.engine.fp32_precision import Fp32Precision, fp32_precision_scope

    image = torch.from_numpy(np.asarray(Image.open(args.image).convert("RGB")).copy()).permute(2, 0, 1)
    if image.shape != (3, 64, 64):
        parser.error("Expected a 64x64 RGB input")
    image = image.contiguous().to(torch.float32).div(255).to("cuda:0")
    actions = torch.arange(20, device="cuda:0") % 4
    report = {
        "arm": args.arm,
        "initial_reconstruction": False,
        "batch": 1,
        "precision": "float32",
        "sampling": (
            "greedy" if args.greedy else "temperature=1 categorical; algorithms differ across implementations"
        ),
        "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "cases": [],
        "passed": False,
        "timing_boundary": "reset/admit + inference + per-frame CPU outputs + teardown; load/capture excluded",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with fp32_precision_scope(Fp32Precision("highest", False)):
            driver = (
                OfficialRollout(args.reference, args.checkpoint, greedy=args.greedy)
                if args.arm == "official"
                else EngineRollout(args.checkpoint, capture=args.arm == "captured", greedy=args.greedy)
            )
            try:
                for horizon in args.horizons:
                    for _ in range(args.warmup):
                        driver.rollout(image, actions[:horizon], args.seed)
                    samples = []
                    for i in range(args.samples):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        resident = torch.cuda.memory_allocated()
                        start = time.perf_counter()
                        records = driver.rollout(image, actions[:horizon], args.seed + i)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        peak = torch.cuda.max_memory_allocated()
                        reserved = torch.cuda.max_memory_reserved()
                        values = pack(records)
                        validate_arrays(values, horizon)
                        work = dict(driver.calls) | {"initial_reconstruction": 0}
                        if work != expected_work(horizon):
                            raise AssertionError(f"Unexpected executed work: {work}")
                        arrays = args.output.with_name(args.output.stem + f"-h{horizon}-sample{i}.npz")
                        np.savez_compressed(arrays, **values)
                        samples.append(
                            {
                                "seed": args.seed + i,
                                "seconds": elapsed,
                                "work": work,
                                "resident_allocated_bytes": resident,
                                "peak_allocated_bytes": peak,
                                "peak_reserved_bytes": reserved,
                                "arrays": arrays.name,
                            }
                        )
                    seconds = [s["seconds"] for s in samples]
                    report["cases"].append(
                        {
                            "horizon": horizon,
                            "samples": samples,
                            "frames_per_s": horizon * len(seconds) / sum(seconds),
                            "median_rollout_s": statistics.median(seconds),
                        }
                    )
                report["passed"] = True
            finally:
                driver.close()
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
