"""Shared diagnostics for graph variants; these synchronize and are not benchmarks."""

from collections import Counter
from copy import deepcopy

import torch
from test_iris_execution import info

from mstar.model.iris.graph import WORLD_CARRY
from mstar.model.iris.schedule import frame_calls


def reset_request(execution, rid):
    execution.runner.remove_request(rid)
    execution.runner.ingest_request(rid, deepcopy(execution.request_configs))


def snapshot(outputs):
    return {name: values[0].detach().cpu().clone() for name, values in outputs.items()}


def reference_rollouts(execution, encoder, token, decoder, images, actions, horizon=20):
    """Reference rows run sequentially, preserving the matched KV pool capacity."""
    rows = []
    for image, action in zip(images, actions, strict=True):
        reset_request(execution, 4)
        carry = execution.execute_batch(encoder, [image], [info()], [4])[0]
        row = {"initial": snapshot(carry), "calls": [], "frames": []}
        for frame in range(horizon):
            for index in range(len(frame_calls(frame))):
                carry = execution.execute_batch(token, [{**carry, "actions": [action]}],
                                                  [info(frame, index)], [4])[0]
                row["calls"].append(snapshot(carry))
            decoded = execution.execute_batch(decoder, [carry], [info(frame)], [4])[0]
            row["frames"].append(snapshot(decoded))
        rows.append(row)
    reset_request(execution, 4)
    return rows


def compare_carry(actual, expected, context):
    for name in WORLD_CARRY:
        label = f"{context} output={name}"
        torch.testing.assert_close(actual[name][0].cpu(), expected[name], rtol=0, atol=0,
                                   msg=lambda message, label=label: f"{label}\n{message}")


def compare_decoded(actual, expected, context):
    for name in ("reward", "ending"):
        torch.testing.assert_close(actual[name][0].cpu(), expected[name], rtol=0, atol=0)
    error = (actual["frames"][0].cpu().float() - expected["frames"].float()).abs().max()
    assert error <= 1, (context, float(error))


def audit_replays(graphs, monkeypatch):
    """Wrap the real replay entry point, leaving its CUDA launch intact."""
    counts = Counter()
    for name, runner in graphs.items():
        original = runner._replay

        def replay(lease, original=original, name=name):
            output = original(lease)
            counts[name, lease.bucket.bs, lease.slot, lease.bucket.cg_key_info] += 1
            return output

        monkeypatch.setattr(runner, "_replay", replay)
    return counts
