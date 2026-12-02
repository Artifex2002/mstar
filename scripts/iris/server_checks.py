"""Baseline IRIS HTTP correctness, concurrent requests and observed cancellation cleanup.

Run against a dedicated Rust-frontend server started with --enable-metrics.
An abort must be observed, not inferred from closing an already-finished stream.
"""

import argparse
import json
import time
import uuid
from pathlib import Path


def snapshot(text):
    from prometheus_client.parser import text_string_to_metric_families

    samples = [sample for family in text_string_to_metric_families(text) for sample in family.samples]
    names = ("mstar_requests_in_flight", "mstar_conductor_requests", "mstar_kv_pages_used")
    values = {name: {json.dumps(sample.labels, sort_keys=True): sample.value
                     for sample in samples if sample.name == name} for name in names}
    if any(not value for value in values.values()):
        raise ValueError("Required API/conductor/KV metrics missing; use --enable-metrics and wait for worker status")
    values["aborts"] = sum(sample.value for sample in samples
                          if sample.name == "mstar_requests_total" and sample.labels.get("outcome") == "abort")
    return values


def idle(values, expected_pages=None):
    return (all(value == 0 for name in ("mstar_requests_in_flight", "mstar_conductor_requests")
                for value in values[name].values())
            and (expected_pages is None or values["mstar_kv_pages_used"] == expected_pages))


def wait_idle(url, expected_pages=None, timeout=60):
    import requests

    started, stable, latest = time.monotonic(), 0, None
    while time.monotonic() - started < timeout:
        response = requests.get(url + "/metrics", timeout=10)
        response.raise_for_status()
        try:
            latest = snapshot(response.text)
        except ValueError:
            time.sleep(1.1)
            continue
        stable = stable + 1 if idle(latest, expected_pages) else 0
        # Status is periodically sampled; give late worker/conductor updates time to arrive.
        if stable >= 2 and time.monotonic() - started >= 3:
            return latest
        time.sleep(1.1)
    raise TimeoutError(f"Requests/KV did not return to idle within {timeout}s: {latest}")


def cancel_once(url, filename, image, seed):
    import requests

    from mstar.client.media import parse_ndjson_line

    rid = "iris-colab-cancel-" + uuid.uuid4().hex
    with requests.post(url + "/generate", data={
        "request_id": rid, "streaming": "true", "input_modalities": "image",
        "output_modalities": "video_frame,scalar,tensor",
        "model_kwargs": json.dumps({"actions": [index % 4 for index in range(20)], "seed": seed}),
    }, files=[("files", (filename, image))], headers={"Accept": "application/x-ndjson"},
            stream=True, timeout=(30, 1800)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            chunk = parse_ndjson_line(line.decode())
            if chunk is None:
                continue
            if chunk["modality"] == "error":
                raise RuntimeError(chunk["bytes"].decode("utf-8", "replace"))
            if chunk["modality"] == "video_frame":
                return rid  # Close this partially consumed stream here, while requesting 20 frames.
    raise RuntimeError("Cancellation request produced no video frame")


def check(url, image_path):
    from benchmark.iris_graphs import generate, measure

    image, filename = image_path.read_bytes(), image_path.name
    baseline = wait_idle(url)
    pages = baseline["mstar_kv_pages_used"]
    sequential = {horizon: generate(url, filename, image, horizon, 700) for horizon in (1, 19, 20)}
    repeated = generate(url, filename, image, 20, 700)
    if repeated["sha256"] != sequential[20]["sha256"]:
        raise AssertionError("Repeating the same single-request seed changed output payloads")
    concurrent = measure(url, filename, image, 20, concurrency=4, requests=8, seed=900)
    if concurrent["failed"]:
        raise AssertionError(f"Concurrent requests failed: {concurrent['trials']}")
    before = wait_idle(url, pages)
    cancellation = []
    for attempt in range(3):
        rid = cancel_once(url, filename, image, 1100 + attempt)
        after = wait_idle(url, pages)
        cancellation.append({"request_id": rid, "after": after})
        if after["aborts"] > before["aborts"]:
            break
    else:
        raise AssertionError(
            "No server abort was observed; cancellation was not exercised (request may finish too fast)"
        )
    recovery = generate(url, filename, image, 20, 1200)
    final = wait_idle(url, pages)
    return {"passed": True, "sequential": sequential, "repeat": repeated, "concurrent": concurrent,
            "idle_before": baseline, "cancellation": cancellation, "recovery": recovery, "idle_after": final,
            "cleanup_scope": "API/conductor idle, KV pages back at warm baseline, and a successful recovery request"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = check(args.url.rstrip("/"), args.image)
    except Exception as error:
        result = {"passed": False, "error": f"{type(error).__name__}: {error}"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
