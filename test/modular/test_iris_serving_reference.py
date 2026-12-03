"""Ordered HTTP reference comparisons reject permutations and stale workloads."""

import numpy as np
import pytest

from scripts.iris import serving_reference as reference


def outputs(horizon):
    return {"frames": np.broadcast_to(np.arange(horizon, dtype=np.uint8)[:, None, None, None] * 3,
                                     (horizon, 64, 64, 3)).copy(),
            "reward": np.zeros(horizon, dtype=np.float32), "ending": np.zeros(horizon, dtype=np.bool_)}


def test_ordered_reference_accepts_bounded_pixels_and_preserves_actual_arrays(tmp_path, monkeypatch):
    image, archive = tmp_path / "image.png", tmp_path / "reference.npz"
    image.write_bytes(b"same input")
    monkeypatch.setattr(reference, "capture", lambda url, path, horizon, seed: outputs(horizon))
    assert reference.record_reference("baseline", image, archive)["passed"]

    def near(url, path, horizon, seed):
        result = outputs(horizon)
        result["frames"] += 1
        return result

    monkeypatch.setattr(reference, "capture", near)
    actual = tmp_path / "actual.npz"
    report = reference.compare_reference("variant", image, archive, actual)
    assert report["passed"] and all(case["max_pixel_error"] == 1 for case in report["cases"])
    with np.load(actual, allow_pickle=False) as arrays:
        assert arrays["h20/frames"].shape == (20, 64, 64, 3)


@pytest.mark.parametrize("fault", ["ordering", "reward", "ending", "shape", "input"])
def test_ordered_reference_rejects_divergence_and_keeps_failure_data(tmp_path, monkeypatch, fault):
    image, archive = tmp_path / "image.png", tmp_path / "reference.npz"
    image.write_bytes(b"same input")
    monkeypatch.setattr(reference, "capture", lambda url, path, horizon, seed: outputs(horizon))
    reference.record_reference("baseline", image, archive)

    def faulty(url, path, horizon, seed):
        result = outputs(horizon)
        if fault == "ordering" and horizon > 1:
            result["frames"] = result["frames"][::-1]
        elif fault == "reward":
            result["reward"][0] = 1
        elif fault == "ending":
            result["ending"][0] = True
        elif fault == "shape":
            result["frames"] = result["frames"][:0]
        return result

    monkeypatch.setattr(reference, "capture", faulty)
    if fault == "input":
        image.write_bytes(b"different input")
    actual = tmp_path / "failed.npz"
    with pytest.raises((AssertionError, ValueError)):
        reference.compare_reference("variant", image, archive, actual)
    assert actual.is_file()


def test_unstable_same_code_control_cannot_create_a_reference(tmp_path, monkeypatch):
    image, archive = tmp_path / "image.png", tmp_path / "reference.npz"
    image.write_bytes(b"same input")
    calls = []

    def capture(url, path, horizon, seed):
        result = outputs(horizon)
        result["ending"][0] = bool(calls)
        calls.append(horizon)
        return result

    monkeypatch.setattr(reference, "capture", capture)
    with pytest.raises(AssertionError):
        reference.record_reference("baseline", image, archive)
    assert not archive.exists()
