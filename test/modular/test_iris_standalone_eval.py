"""Standalone evaluation uses the production Engine and verifies delivered work."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.iris.standalone_eval import EngineRollout, expected_work, pack, validate_arrays

CHECKPOINT = Path(__file__).resolve().parents[2] / ".ci-results/iris/Breakout.pt"


def test_work_contract_excludes_initial_reconstruction():
    assert expected_work(1) == {"image_encoder": 1, "world_model": 18, "image_decoder": 1, "initial_reconstruction": 0}
    assert expected_work(19)["world_model"] == 324
    assert expected_work(20)["world_model"] == 342


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="Pinned Breakout checkpoint not cached")
@torch.no_grad()
def test_real_engine_rollout_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    driver = EngineRollout(CHECKPOINT, device="cpu", greedy=True)
    try:
        # CPU checks retain real state/admit/plan/forward/commit; only the CUDA sampling kernel is replaced.
        for key, resource in driver.engine._resources.items():
            if key.endswith("_sampler"):
                monkeypatch.setattr(resource, "sample", lambda ids, logits: logits.argmax(-1))
        for horizon in (1, 20):
            records = driver.rollout(torch.zeros(3, 64, 64), torch.arange(horizon) % 4, 900)
            arrays = pack(records)
            validate_arrays(arrays, horizon)
            assert dict(driver.calls) | {"initial_reconstruction": 0} == expected_work(horizon)
    finally:
        driver.close()


def test_partial_rollout_is_rejected():
    with pytest.raises(ValueError):
        validate_arrays(
            {
                "frames": np.zeros((0, 64, 64, 3), dtype="uint8"),
                "reward": np.zeros(0, dtype="float32"),
                "ending": np.zeros(0, dtype="bool"),
            },
            1,
        )
