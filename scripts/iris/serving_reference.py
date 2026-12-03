"""Record/check ordered Rust HTTP outputs; correctness diagnostics, not timing."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

HORIZONS = (1, 19, 20)
SEED = 700


def capture(url, image_path, horizon, seed):
    import requests

    from benchmark.iris_graphs import RolloutResult
    from mstar.client.media import parse_ndjson_line

    result = RolloutResult(horizon)
    payloads = {name: [] for name in result.counts}
    started = time.perf_counter()
    with requests.post(url.rstrip("/") + "/generate", data={
        "streaming": "true", "input_modalities": "image", "output_modalities": "video_frame,scalar,tensor",
        "model_kwargs": json.dumps({"actions": [i % 4 for i in range(horizon)], "seed": seed}),
    }, files=[("files", (image_path.name, image_path.read_bytes()))],
            headers={"Accept": "application/x-ndjson"}, stream=True, timeout=(30, 1800)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            chunk = parse_ndjson_line(line.decode())
            if chunk is None:
                continue
            result.ingest(chunk, time.perf_counter() - started)
            if chunk["modality"] in payloads:
                payloads[chunk["modality"]].append(chunk["bytes"])
    result.finish(time.perf_counter() - started)
    return {
        "frames": np.frombuffer(b"".join(payloads["video_frame"]), dtype=np.uint8).reshape(horizon, 64, 64, 3),
        "reward": np.frombuffer(b"".join(payloads["scalar"]), dtype="<f4"),
        "ending": np.frombuffer(b"".join(payloads["tensor"]), dtype=np.uint8).astype(np.bool_),
    }


def compare_arrays(actual, expected, horizon):
    shapes = {"frames": (horizon, 64, 64, 3), "reward": (horizon,), "ending": (horizon,)}
    dtypes = {"frames": np.dtype("uint8"), "reward": np.dtype("float32"), "ending": np.dtype("bool")}
    for name, shape in shapes.items():
        for values in (actual, expected):
            if values[name].shape != shape or values[name].dtype != dtypes[name]:
                raise ValueError(f"Invalid {name} shape/dtype at horizon {horizon}")
    maximum = int(np.abs(actual["frames"].astype(np.int16) - expected["frames"].astype(np.int16)).max())
    result = {"horizon": horizon, "max_pixel_error": maximum,
              "reward_equal": bool(np.array_equal(actual["reward"], expected["reward"])),
              "ending_equal": bool(np.array_equal(actual["ending"], expected["ending"]))}
    if maximum > 1 or not result["reward_equal"] or not result["ending_equal"]:
        raise AssertionError(f"Ordered serving outputs disagree: {result}")
    return result


def metadata(image_path):
    return {"schema": 1, "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(), "seed": SEED,
            "horizons": list(HORIZONS), "actions": {str(h): [i % 4 for i in range(h)] for h in HORIZONS}}


def record_reference(url, image_path, archive):
    arrays, cases = {}, []
    for horizon in HORIZONS:
        first = capture(url, image_path, horizon, SEED)
        # Same-code repetition establishes a control before cross-server comparisons.
        repeated = capture(url, image_path, horizon, SEED)
        cases.append(compare_arrays(repeated, first, horizon))
        arrays.update({f"h{horizon}/{name}": value for name, value in first.items()})
    archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, metadata=np.array(json.dumps(metadata(image_path))), **arrays)
    return {"passed": True, "mode": "record", "metadata": metadata(image_path), "same_code_control": cases}


def compare_reference(url, image_path, archive, actual_archive):
    actual, cases = {}, []
    try:
        with np.load(archive, allow_pickle=False) as reference:
            if json.loads(str(reference["metadata"])) != metadata(image_path):
                raise ValueError("Reference image/actions/seed/schema do not match this workload")
            for horizon in HORIZONS:
                output = capture(url, image_path, horizon, SEED)
                actual.update({f"h{horizon}/{name}": value for name, value in output.items()})
                expected = {name: reference[f"h{horizon}/{name}"] for name in output}
                cases.append(compare_arrays(output, expected, horizon))
    finally:
        # Retain the first failing request too, so ordering/pixel failures are inspectable.
        actual_archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(actual_archive, **actual)
    return {"passed": True, "mode": "compare", "metadata": metadata(image_path), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "compare"))
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (record_reference(args.url, args.image, args.reference) if args.mode == "record" else
                  compare_reference(args.url, args.image, args.reference, args.output.with_suffix(".npz")))
    except Exception as error:
        result = {"passed": False, "mode": args.mode, "error": f"{type(error).__name__}: {error}"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
