"""Matched native-HTTP client with bounded per-frame arrival timestamps."""

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmark.iris_graphs import RolloutResult


def generate(url, image, horizon, seed, request_id):
    import requests

    from mstar.client.media import parse_ndjson_line

    result = RolloutResult(horizon)
    arrivals = []
    started = time.monotonic_ns()
    with requests.post(
        url.rstrip("/") + "/generate",
        data={
            "request_id": request_id,
            "streaming": "true",
            "input_modalities": "image",
            "output_modalities": "video_frame,scalar,tensor",
            "model_kwargs": json.dumps({"actions": [i % 4 for i in range(horizon)], "seed": seed}),
        },
        files=[("files", ("input.png", image))],
        stream=True,
        headers={"Accept": "application/x-ndjson"},
        timeout=(30, 1800),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=None):
            chunk = parse_ndjson_line(line.decode())
            if chunk is None:
                continue
            stamp = time.monotonic_ns()
            result.ingest(chunk, (stamp - started) / 1e9)
            if chunk["modality"] == "video_frame":
                arrivals.append(stamp)
    ended = time.monotonic_ns()
    return {
        "request_id": request_id,
        "seed": seed,
        "sent_ns": started,
        "received_ns": arrivals,
        "ended_ns": ended,
        **result.finish((ended - started) / 1e9),
    }


def measure(url, image, horizon, concurrency, count, seed, token):
    started = time.monotonic_ns()
    trials = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(generate, url, image, horizon, seed + i, f"{token}-i{i}"): i for i in range(count)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                trials.append({"index": index, **future.result()})
            except Exception as error:
                trials.append({"index": index, "request_id": f"{token}-i{index}", "error": str(error)})
    ended = time.monotonic_ns()
    good = [r for r in trials if "error" not in r]
    wall = (ended - started) / 1e9
    return {
        "clock": "CLOCK_MONOTONIC",
        "started_ns": started,
        "ended_ns": ended,
        "horizon": horizon,
        "concurrency": concurrency,
        "requested": count,
        "completed": len(good),
        "failed": count - len(good),
        "wall_s": wall,
        "frames": sum(r["counts"]["video_frame"] for r in good),
        "frames_per_s": sum(r["counts"]["video_frame"] for r in good) / wall,
        "median_first_frame_ms": statistics.median(r["first_frame_s"] for r in good) * 1000 if good else None,
        "median_request_ms": statistics.median(r["total_s"] for r in good) * 1000 if good else None,
        "trials": sorted(trials, key=lambda r: r["index"]),
    }
