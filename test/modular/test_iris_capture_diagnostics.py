"""Controlled CUDA parity probes; diagnostic tensors never enter production nodes."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_iris_cuda_graphs import capture_all
from test_iris_execution import CHECKPOINT, info
from test_iris_execution import execution as _execution

from mstar.engine.state import positions
from mstar.model.iris.components import Tokenizer, WorldNetwork
from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.iris_model import IRISModel
from mstar.model.iris.schedule import frame_calls
from mstar.model.iris.submodules import ImageSubmodule, WorldSubmodule

execution = _execution


class TracedWorld(WorldSubmodule):
    def _forward_tensors(self, tokens, observation_tokens, reward_class, ending_class, call):
        position_ids = positions(self.kv)
        result = self.network(tokens, position_ids, call, self._attend)
        return {
            **self._sample_result(result, observation_tokens, reward_class, ending_class, call),
            "trace_tokens": tokens,
            "trace_positions": position_ids.reshape_as(tokens),
            "trace_hidden": result.output_sequence,
            "trace_observation_logits": result.logits_observations,
            "trace_reward_logits": result.logits_rewards,
            "trace_ending_logits": result.logits_ends,
        }


def snapshot(output):
    return {name: values[0].detach().cpu().clone() for name, values in output.items()}


def plan_snapshot(execution, step):
    """Host inspection belongs only in this correctness probe, never a benchmark."""
    ctx = step.ctx
    result = {
        "real_rids": list(ctx.request_ids), "padded_rids": list(ctx.padded_request_ids),
        "slot": ctx.slot, "bucket": str(ctx.slot_lease.bucket) if ctx.slot_lease else None,
        "kv": {}, "samplers": {},
    }
    for label, output in ctx.plan_results.get("world_kv", {}).items():
        result["kv"][label] = [
            {"rid": view.request_id, "pages": list(view.page_idxs), "length": view.length,
             "new_tokens": view.to_compute, "start": view.start}
            for view in output.views
        ]
    for key in ("observation_sampler", "reward_sampler", "ending_sampler"):
        if key not in step.steps:
            continue
        resource = execution.resources[key]
        buffers, sampler = resource._cg_buffers, resource._cg_sampler
        rows = []
        for rid in ctx.request_ids:
            config = resource._sampler._sampling_config[rid]
            registered = buffers is not None and buffers.has_slot(rid)
            offset = (int(buffers.offset.master[buffers._rid_to_slot[rid]].item()) if registered
                      else resource._sampler._step_offset[rid])
            rows.append({"rid": rid, "registered": registered, "temperature": config.temperature,
                         "seed": config._seed, "offset": offset})
        result["samplers"][key] = {"requests": rows}
        if sampler is not None:
            result["samplers"][key]["planned"] = {
                name: getattr(sampler, name).detach().cpu().tolist()
                for name in ("temperature_buf", "seed_buf", "offset_buf")
            }
    return result


def difference(actual, expected, field):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"exact": False, "accepted": False, "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape), "actual_dtype": str(actual.dtype),
                "expected_dtype": str(expected.dtype), "max_abs": None}
    floating = actual.is_floating_point()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    delta = (actual.double() - expected.double()).abs()
    maximum = float(delta.max()) if finite and delta.numel() else (0.0 if finite else None)
    accepted = (torch.allclose(actual, expected, rtol=2e-5, atol=2e-5) if floating else
                bool((delta <= (1 if field == "frames" else 0)).all()))
    result = {"exact": torch.equal(actual, expected), "accepted": finite and accepted,
              "max_abs": maximum, "different_elements": int((actual != expected).sum()),
              "elements": actual.numel()}
    if actual.numel() and "logits" in field and finite:
        result["actual_top2"] = actual.reshape(-1, actual.shape[-1]).topk(2).indices.tolist()
        result["expected_top2"] = expected.reshape(-1, expected.shape[-1]).topk(2).indices.tolist()
    return result


def compare_step(report, path, key, actual, expected, metadata, directory):
    stats = {name: difference(value, expected[name], name) for name, value in actual.items()}
    entry = report["paths"][path]
    entry["comparisons"] += 1
    for name, stat in stats.items():
        maximum = stat["max_abs"]
        if maximum is not None:
            entry["max_abs"][name] = max(entry["max_abs"].get(name, 0), maximum)
    context = {"stage": key[0], "frame": key[1], "call_index": key[2], "row": key[3], **metadata}
    if entry["first_difference"] is None and any(not stat["exact"] for stat in stats.values()):
        entry["first_difference"] = {**context, "fields": stats}
    failed = [name for name, stat in stats.items() if not stat["accepted"]]
    if failed:
        entry["failures"] += 1
        if entry["first_failure"] is None:
            entry["first_failure"] = {**context, "failed_fields": failed, "fields": stats}
            # Full tensors for the first failing step, including all heads, not weights.
            np.savez_compressed(directory / f"{path}-first-failure.npz", **{
                f"{side}/{name}": value.numpy()
                for side, tensors in (("actual", actual), ("expected", expected))
                for name, value in tensors.items()
            })


def run_matrix(execution, nodes, graphs, report_path, horizon=20):
    """Teacher-force every path with single-eager carry, so errors don't cascade."""
    paths = ["eager_single", "eager_batch"]
    if graphs:
        paths += ["eager_padded", "captured"]
    report = {"complete": False, "accepted": False, "horizon": horizon,
              "float_tolerance": {"rtol": 2e-5, "atol": 2e-5},
              "frame_uint8_tolerance": 1, "teacher_forced": True, "paths": {},
              "sampling": {key: {"temperature": config.temperature, "seed": config._seed}
                           for key, config in execution.request_configs.items() if "sampler" in key}}
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    canonical, canonical_inputs = {}, {}
    generator = torch.Generator().manual_seed(11)
    images = [{"initial_image": [torch.rand(3, 64, 64, generator=generator)]} for _ in range(3)]
    actions = [(torch.arange(20) + row) % 4 for row in range(3)]
    try:
        for path in paths:
            execution.reset_requests()
            report["paths"][path] = {"comparisons": 0, "failures": 0, "max_abs": {},
                                     "first_difference": None, "first_failure": None}
            current = [None] * 3
            calls = 0

            def step(stage, inputs, frame, index, call=None, iteration=0, *, path=path, current=current):
                order = [2, 0, 1] if stage == "world_model" and index % 2 else [0, 1, 2]
                groups = [[row] for row in order] if path == "eager_single" else [order]
                slot = (iteration if stage == "world_model" else max(frame, 0)) % 2
                for group in groups:
                    plans = []
                    output = execution.execute_batch(
                        nodes[stage], [inputs[row] for row in group],
                        [info(max(frame, 0), max(index, 0))] * len(group), [row + 1 for row in group],
                        graphs=graphs[stage] if path in ("eager_padded", "captured") else None,
                        slot=slot, replay=path == "captured",
                        observe_plan=lambda step, plans=plans: plans.append(plan_snapshot(execution, step)),
                    )
                    for row, value in zip(group, output, strict=True):
                        key = (stage, frame, index, row)
                        actual = snapshot(value)
                        if path == "eager_single":
                            canonical[key] = actual
                        else:
                            compare_step(report, path, key, actual, canonical[key], {
                                "call_kind": call.kind if call else None,
                                "call_position": call.position if call else None,
                                "plan": plans[0],
                            }, report_path.parent)
                        current[row] = {name: [canonical[key][name]] for name in WORLD_CARRY}

            step("image_encoder", images, -1, -1)
            for frame in range(horizon):
                for index, call in enumerate(frame_calls(frame)):
                    for row in range(3):
                        key = (frame, index, row)
                        if path == "eager_single":
                            canonical_inputs[key] = {name: values[0].clone() for name, values in current[row].items()}
                    inputs = [{name: [value] for name, value in canonical_inputs[frame, index, row].items()}
                              | {"actions": [actions[row]]} for row in range(3)]
                    step("world_model", inputs, frame, index, call, iteration=calls)
                    calls += 1
                step("image_decoder", current, frame, -1)
            report["paths"][path]["world_calls"] = calls
        report["complete"] = True
        report["accepted"] = not any(entry["failures"] for entry in report["paths"].values())
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="pinned Breakout checkpoint not cached")
@pytest.mark.gpu_exclusive
@pytest.mark.timeout(900)
@pytest.mark.parametrize("execution", [{"device": "cuda", "greedy": True}, {"device": "cuda"}], indirect=True)
def test_controlled_capture_matrix(execution, tmp_path):
    model = IRISModel(checkpoint_path=str(CHECKPOINT))
    world = model.get_submodule("world_model", device=execution.device)
    nodes = {name: execution.bind(model.get_submodule(name, device=execution.device), name)
             for name in ("image_encoder", "image_decoder")}
    nodes["world_model"] = execution.bind(TracedWorld(world.network), "world_model")
    graphs = capture_all(execution, nodes)
    report = run_matrix(execution, nodes, graphs, tmp_path / "diagnostics.json")
    print(json.dumps(report, indent=2))
    assert report["accepted"], f"See {tmp_path / 'diagnostics.json'} and first-failure NPZ files"


def test_diagnostic_report_records_first_failure_and_raw_tensors(tmp_path):
    report = {"paths": {"captured": {"comparisons": 0, "failures": 0, "max_abs": {},
                                      "first_difference": None, "first_failure": None}}}
    actual = {"observation_tokens": torch.tensor([185, 7]),
              "trace_observation_logits": torch.tensor([[0.5, 0.7]])}
    expected = {"observation_tokens": torch.tensor([380, 7]),
                "trace_observation_logits": torch.tensor([[0.8, 0.4]])}
    key = ("world_model", 0, 1, 2)
    compare_step(report, "captured", key, actual, expected, {"slot": 1, "call_kind": "action"}, tmp_path)
    failure = report["paths"]["captured"]["first_failure"]
    assert failure["row"] == 2 and failure["call_index"] == failure["slot"] == 1
    assert set(failure["failed_fields"]) == set(actual)
    assert failure["fields"]["trace_observation_logits"]["actual_top2"] == [[1, 0]]
    with np.load(tmp_path / "captured-first-failure.npz") as trace:
        np.testing.assert_array_equal(trace["actual/observation_tokens"], [185, 7])
        np.testing.assert_array_equal(trace["expected/observation_tokens"], [380, 7])


def test_diagnostic_tolerances_keep_token_ids_exact():
    assert not difference(torch.tensor([185]), torch.tensor([380]), "observation_tokens")["accepted"]
    pixel = torch.tensor([254], dtype=torch.uint8)
    assert difference(pixel, pixel + 1, "frames")["accepted"]
    assert difference(torch.tensor([1.000001]), torch.tensor([1.]), "trace_hidden")["accepted"]
    assert not difference(torch.tensor([float("nan")]), torch.tensor([1.]), "trace_hidden")["accepted"]


def test_eager_matrix_keeps_inputs_and_positions_aligned(execution, tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(7)
        tokenizer = Tokenizer()
        nodes = {
            "image_encoder": execution.bind(ImageSubmodule(tokenizer), "image_encoder"),
            "world_model": execution.bind(TracedWorld(WorldNetwork()), "world_model"),
            "image_decoder": execution.bind(ImageSubmodule(tokenizer, decode=True), "image_decoder"),
        }
    path = tmp_path / "diagnostics.json"
    report = run_matrix(execution, nodes, {}, path, horizon=2)
    assert report["complete"] and report["accepted"], path.read_text()
    assert set(report["paths"]) == {"eager_single", "eager_batch"}
    assert report["paths"]["eager_batch"]["comparisons"] == 3 * (1 + 35 + 2)
    assert all(entry["world_calls"] == 35 for entry in report["paths"].values())
    assert report["paths"]["eager_batch"]["max_abs"]["trace_tokens"] == 0
    assert report["paths"]["eager_batch"]["max_abs"]["trace_positions"] == 0
