"""Array diagnostics retain partial requests and distinguish hashes from pixel error."""

import base64
import json

import numpy as np
import pytest

from scripts.iris.concurrent_outputs import capture_one, capture_run, compare_runs, differences


def values(h=1):
    return {
        "frames": np.zeros((h, 64, 64, 3), dtype="uint8"),
        "reward": np.zeros(h, dtype="float32"),
        "ending": np.zeros(h, dtype="bool"),
    }


@pytest.mark.parametrize("fault", ["none", "rounding", "large", "reward", "ending"])
def test_pixel_magnitude_and_scalar_checks(fault):
    a, b = values(), values()
    if fault in ("rounding", "large"):
        a["frames"][0, 2, 3, 1] = 1 if fault == "rounding" else 2
    elif fault == "reward":
        a["reward"][0] = 1
    elif fault == "ending":
        a["ending"][0] = True
    result = differences(a, b, 1)
    assert result["passed"] == (fault in ("none", "rounding"))
    if fault == "large":
        assert result["first_pixel_over_tolerance_frame_y_x_channel"] == [0, 2, 3, 1]


@pytest.mark.parametrize("complete", [True, False])
def test_capture_keeps_arrays_even_when_stream_is_truncated(tmp_path, monkeypatch, complete):
    requests = pytest.importorskip("requests")
    payloads = [("video_frame", bytes(12288)), ("scalar", bytes(4)), ("tensor", bytes(1))]
    lines = [
        json.dumps({"modality": name, "data": base64.b64encode(data).decode()}).encode()
        for name, data in payloads[: 3 if complete else 1]
    ]

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, chunk_size=None):
            return iter(lines)

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: Response())
    image = tmp_path / "input.png"
    image.write_bytes(b"input")
    output = tmp_path / "arrays.npz"
    row = capture_one("http://unused", image, 1, 900, output, 0)
    assert row["passed"] == complete
    with np.load(output) as arrays:
        assert arrays["frames"].shape == (1, 64, 64, 3)
        assert arrays["reward"].shape == ((1,) if complete else (0,))
    assert json.loads(output.with_suffix(".json").read_text())["passed"] == complete


def test_concurrent_capture_compares_by_request_identity_and_rejects_different_input(tmp_path, monkeypatch):
    import scripts.iris.concurrent_outputs as module

    def capture(url, image, horizon, seed, output, index):
        np.savez_compressed(output, **values(horizon))
        return {"index": index, "seed": seed, "arrays": output.name, "passed": True}

    monkeypatch.setattr(module, "capture_one", capture)
    image = tmp_path / "image.png"
    image.write_bytes(b"shared")
    for label in ("a", "b"):
        capture_run("unused", image, tmp_path / label, [1, 2], [1, 2], 4, 900, label)
    output = tmp_path / "compare.json"
    report = compare_runs(tmp_path / "a", tmp_path / "b", output)
    assert report["passed"] and len(report["cases"]) == 16
    path = tmp_path / "b/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["seed"] = 901
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seed"):
        compare_runs(tmp_path / "a", tmp_path / "b", output)
