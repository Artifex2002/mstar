"""Retain concurrent HTTP arrays and timing diagnostics, including partial failures.

These synchronization/disk-heavy captures are correctness diagnostics, not
throughput measurements. Compare matching H/concurrency/index/seed requests.
"""

import argparse
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark.iris_graphs import RolloutResult

MODALITIES = ("video_frame", "scalar", "tensor")


def arrays_from_payloads(payloads):
    return {
        "frames": np.frombuffer(b"".join(payloads["video_frame"]), dtype=np.uint8).reshape(-1, 64, 64, 3),
        "reward": np.frombuffer(b"".join(payloads["scalar"]), dtype="<f4"),
        "ending": np.frombuffer(b"".join(payloads["tensor"]), dtype=np.uint8).astype(np.bool_),
    }


def capture_one(url, image, horizon, seed, output, index):
    import requests

    from mstar.client.media import parse_ndjson_line

    payloads = {name: [] for name in MODALITIES}
    result = RolloutResult(horizon)
    arrivals = {name: [] for name in MODALITIES}
    rid = "iris-arrays-" + uuid.uuid4().hex
    report = {
        "index": index,
        "seed": seed,
        "horizon": horizon,
        "request_id": rid,
        "arrays": output.name,
        "passed": False,
    }
    started = time.perf_counter()
    try:
        with requests.post(
            url.rstrip("/") + "/generate",
            data={
                "request_id": rid,
                "streaming": "true",
                "input_modalities": "image",
                "output_modalities": "video_frame,scalar,tensor",
                "model_kwargs": json.dumps({"actions": [i % 4 for i in range(horizon)], "seed": seed}),
            },
            files=[("files", (image.name, image.read_bytes()))],
            headers={"Accept": "application/x-ndjson"},
            stream=True,
            timeout=(30, 1800),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=None):
                chunk = parse_ndjson_line(line.decode("utf-8"))
                if chunk is None:
                    continue
                elapsed = time.perf_counter() - started
                result.ingest(chunk, elapsed)
                modality = chunk["modality"]
                if modality in payloads:
                    payloads[modality].append(chunk["bytes"])
                    arrivals[modality].append(elapsed)
        report.update(result.finish(time.perf_counter() - started))
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["counts"] = result.counts
    finally:
        np.savez_compressed(output, **arrays_from_payloads(payloads))
        report["arrivals_s"] = arrivals
        output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


def capture_run(url, image, output, horizons, concurrency, requests, seed, label):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": 1,
        "label": label,
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "horizons": horizons,
        "concurrency": concurrency,
        "requests": requests,
        "seed": seed,
        "initial_reconstruction": False,
        "diagnostic_only": True,
        "cases": [],
        "passed": False,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    for horizon in horizons:
        for cap in concurrency:
            rows = []
            with ThreadPoolExecutor(max_workers=cap) as pool:
                futures = {
                    pool.submit(
                        capture_one, url, image, horizon, seed + i, output / f"h{horizon}-c{cap}-i{i}.npz", i
                    ): i
                    for i in range(requests)
                }
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        row = future.result()
                    except Exception as error:
                        row = {
                            "index": index,
                            "seed": seed + index,
                            "passed": False,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    rows.append(row)
            manifest["cases"].append(
                {"horizon": horizon, "concurrency": cap, "requests": sorted(rows, key=lambda r: r["index"])}
            )
            path.write_text(json.dumps(manifest, indent=2))
    manifest["passed"] = all(row["passed"] for case in manifest["cases"] for row in case["requests"])
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def differences(actual, expected, horizon):
    from scripts.iris.standalone_eval import validate_arrays

    validate_arrays(actual, horizon)
    validate_arrays(expected, horizon)
    delta = np.abs(actual["frames"].astype(np.int16) - expected["frames"].astype(np.int16))
    bad = np.argwhere(delta > 1)
    result = {
        "max_pixel_error": int(delta.max()),
        "mean_absolute_pixel_error": float(delta.mean()),
        "pixels_different": int(np.count_nonzero(delta)),
        "pixels_over_tolerance": int(np.count_nonzero(delta > 1)),
        "first_pixel_over_tolerance_frame_y_x_channel": bad[0].tolist() if bad.size else None,
        "reward_equal": bool(np.array_equal(actual["reward"], expected["reward"])),
        "ending_equal": bool(np.array_equal(actual["ending"], expected["ending"])),
    }
    result["passed"] = result["max_pixel_error"] <= 1 and result["reward_equal"] and result["ending_equal"]
    return result


def compare_runs(actual_dir, reference_dir, output):
    actual = json.loads((actual_dir / "manifest.json").read_text())
    reference = json.loads((reference_dir / "manifest.json").read_text())
    for key in ("image_sha256", "horizons", "concurrency", "requests", "seed", "initial_reconstruction"):
        if actual[key] != reference[key]:
            raise ValueError("Mismatched workload field: " + key)
    report = {
        "actual": str(actual_dir),
        "reference": str(reference_dir),
        "cases": [],
        "passed": False,
        "pixel_tolerance": 1,
        "diagnostic_only": True,
    }
    try:
        lookup = {
            (case["horizon"], case["concurrency"], row["index"]): row
            for case in reference["cases"]
            for row in case["requests"]
        }
        expected_count = len(actual["horizons"]) * len(actual["concurrency"]) * actual["requests"]
        for case in actual["cases"]:
            for row in case["requests"]:
                other = lookup[case["horizon"], case["concurrency"], row["index"]]
                item = {
                    "horizon": case["horizon"],
                    "concurrency": case["concurrency"],
                    "index": row["index"],
                    "seed": row["seed"],
                    "actual_arrays": row.get("arrays"),
                    "reference_arrays": other.get("arrays"),
                }
                if not row["passed"] or not other["passed"] or row["seed"] != other["seed"]:
                    item.update(passed=False, error="Incomplete request or mismatched seed; retained partial evidence")
                else:
                    with (
                        np.load(actual_dir / row["arrays"], allow_pickle=False) as a,
                        np.load(reference_dir / other["arrays"], allow_pickle=False) as b,
                    ):
                        item.update(differences(a, b, case["horizon"]))
                report["cases"].append(item)
        report["passed"] = (
            actual["passed"]
            and reference["passed"]
            and len(report["cases"]) == expected_count
            and all(item["passed"] for item in report["cases"])
        )
    finally:
        output.write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--url", required=True)
    capture.add_argument("--image", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--label", required=True)
    capture.add_argument("--horizons", type=int, nargs="+", default=[1, 19, 20])
    capture.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    capture.add_argument("--requests", type=int, default=20)
    capture.add_argument("--seed", type=int, default=900)
    compare = sub.add_parser("compare")
    compare.add_argument("--actual", type=Path, required=True)
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "capture":
        if min(args.requests, *args.horizons, *args.concurrency) < 1 or max(args.horizons) > 20 or args.seed < 0:
            parser.error("Positive counts, nonnegative seed and horizons <=20 required")
        report = capture_run(
            args.url, args.image, args.output, args.horizons, args.concurrency, args.requests, args.seed, args.label
        )
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = compare_runs(args.actual, args.reference, args.output)
    print(json.dumps({"passed": report["passed"], "output": str(args.output)}, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
