"""Matched native-HTTP client with bounded per-frame arrival timestamps."""

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmark.iris_graphs import RolloutResult


def generate(url, image, horizon, seed, request_id, *, deadline=None):
    import requests

    from mstar.client.media import parse_ndjson_line

    remaining = deadline - time.monotonic() if deadline is not None else 1800
    if remaining <= 0:
        raise TimeoutError("Client workload deadline reached")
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
        timeout=(min(30, remaining), min(1800, remaining)),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=None):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Client workload deadline reached")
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


def measure(url, image, horizon, concurrency, count, seed, token, *, deadline=None):
    started = time.monotonic_ns()
    trials = []
    pool = ThreadPoolExecutor(max_workers=concurrency)
    futures = {}
    try:
        options = {"deadline": deadline} if deadline is not None else {}
        futures = {
            pool.submit(generate, url, image, horizon, seed + i, f"{token}-i{i}", **options): i for i in range(count)
        }
        timeout = max(0, deadline - time.monotonic()) if deadline is not None else None
        for future in as_completed(futures, timeout=timeout):
            index = futures[future]
            try:
                trials.append({"index": index, **future.result()})
            except Exception as error:
                trials.append({"index": index, "request_id": f"{token}-i{index}", "error": str(error)})
    finally:
        # On cancellation the owning controller must reach server teardown,
        # rather than waiting for every queued HTTP request to time out.
        pool.shutdown(wait=deadline is None, cancel_futures=deadline is not None)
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
