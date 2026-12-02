"""Identical native-HTTP workloads for iris, iris_split and iris_async deployments.

Run one arm at a time, with the same GPU and serving settings. This measures the
real scheduler, graph routing, resource lifecycle and streamed client outputs.
"""

import argparse
import hashlib
import json
import statistics
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


class RolloutResult:
    def __init__(self, horizon):
        self.horizon = horizon
        self.counts = dict.fromkeys(("video_frame", "scalar", "tensor"), 0)
        self.digests = {name: hashlib.sha256() for name in self.counts}
        self.frame_times = []

    def ingest(self, chunk, elapsed):
        modality, payload = chunk["modality"], chunk["bytes"]
        if modality == "error":
            raise RuntimeError(payload.decode("utf-8", "replace"))
        if modality not in self.counts:
            if payload:
                raise ValueError(f"Unexpected IRIS output modality: {modality!r}")
            return
        expected = {"video_frame": 64 * 64 * 3, "scalar": 4, "tensor": 1}[modality]
        if len(payload) != expected:
            raise ValueError(f"Invalid {modality} payload: {len(payload)} bytes, expected {expected}")
        if modality == "scalar" and struct.unpack("<f", payload)[0] not in (-1.0, 0.0, 1.0):
            raise ValueError("Invalid IRIS reward")
        if modality == "tensor" and payload not in (b"\x00", b"\x01"):
            raise ValueError("Invalid IRIS ending flag")
        self.counts[modality] += 1
        self.digests[modality].update(payload)
        if modality == "video_frame":
            self.frame_times.append(elapsed)

    def finish(self, elapsed):
        if any(count != self.horizon for count in self.counts.values()):
            raise ValueError(f"Incomplete IRIS rollout: expected {self.horizon} of each output, got {self.counts}")
        return {
            "total_s": elapsed, "first_frame_s": self.frame_times[0],
            "frame_gaps_s": [right - left for left, right in zip(self.frame_times, self.frame_times[1:], strict=False)],
            "counts": self.counts, "sha256": {name: digest.hexdigest() for name, digest in self.digests.items()},
        }


def generate(url, filename, image, horizon, seed):
    import requests

    from mstar.client.media import parse_ndjson_line

    result = RolloutResult(horizon)
    started = time.perf_counter()
    with requests.post(url.rstrip("/") + "/generate", data={
        "streaming": "true", "input_modalities": "image", "output_modalities": "video_frame,scalar,tensor",
        "model_kwargs": json.dumps({"actions": [index % 4 for index in range(horizon)], "seed": seed}),
    }, files=[("files", (filename, image))], headers={"Accept": "application/x-ndjson"},
            stream=True, timeout=1800) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=None):
            chunk = parse_ndjson_line(line.decode("utf-8"))
            if chunk is not None:
                result.ingest(chunk, time.perf_counter() - started)
    return {"seed": seed, **result.finish(time.perf_counter() - started)}


def measure(url, filename, image, horizon, concurrency, requests, seed):
    trials = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(generate, url, filename, image, horizon, seed + index): index
                   for index in range(requests)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                trials.append({"index": index, **future.result()})
            except Exception as error:  # Persist failed trials; never turn them into apparent throughput wins.
                trials.append({"index": index, "seed": seed + index, "error": str(error)})
    wall = time.perf_counter() - started
    good = [trial for trial in trials if "error" not in trial]
    gaps = [gap for trial in good for gap in trial["frame_gaps_s"]]
    return {
        "concurrency": concurrency, "requested": requests, "completed": len(good), "failed": requests - len(good),
        "wall_s": wall, "frames_per_s": sum(trial["counts"]["video_frame"] for trial in good) / wall,
        "median_request_ms": statistics.median(trial["total_s"] for trial in good) * 1000 if good else None,
        "median_first_frame_ms": statistics.median(trial["first_frame_s"] for trial in good) * 1000 if good else None,
        "median_frame_gap_ms": statistics.median(gaps) * 1000 if gaps else None,
        "trials": sorted(trials, key=lambda trial: trial["index"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--image", type=Path, required=True, help="The same 64x64 RGB image for all arms")
    parser.add_argument("--label", required=True)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup-waves", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.horizon < 1 or args.requests < 1 or args.warmup_waves < 1
            or any(value < 1 for value in args.concurrency) or args.seed < 0):
        parser.error("Horizon, counts, concurrency and warmup must be positive; seed must be nonnegative")
    if args.output.exists():
        parser.error("Choose a new output path; existing results are never overwritten")
    image = args.image.read_bytes()
    rows = []
    for concurrency in args.concurrency:
        for _ in range(args.warmup_waves):
            warmup = measure(args.url, args.image.name, image, args.horizon, concurrency, concurrency, args.seed)
            if warmup["failed"]:
                raise RuntimeError(f"Warmup failed: {warmup['trials']}")
        row = measure(args.url, args.image.name, image, args.horizon, concurrency,
                      max(args.requests, 5 * concurrency), args.seed)
        rows.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "trials"}), flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump({"label": args.label, "client_commit": commit, "image_sha256": hashlib.sha256(image).hexdigest(),
                   "horizon": args.horizon, "seed": args.seed, "warmup_waves": args.warmup_waves,
                   "rows": rows}, file, indent=2)
    return int(any(row["failed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
