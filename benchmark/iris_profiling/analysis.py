"""Pure event/counter analysis and strict study-completeness checks."""

import collections
import math
import re
import statistics

MODELS = ("iris", "iris_split", "iris_async", "iris_frame")
COUNT_FIELD = re.compile(r"([\w.]+#): p50=([\d.]+) p95=([\d.]+) mean=([\d.]+) n=(\d+)")


def count_fields(line):
    return {
        name: {"mean": float(mean), "n": int(n), "sum_estimate": float(mean) * int(n)}
        for name, _p50, _p95, mean, n in COUNT_FIELD.findall(line)
    }


def valid_client(data):
    try:
        h, n = data["horizon"], data["requested"]
        return bool(
            n > 0
            and data["completed"] == n
            and data["failed"] == 0
            and data["frames"] == h * n
            and len(data["trials"]) == n
            and {r["index"] for r in data["trials"]} == set(range(n))
            and len({r["request_id"] for r in data["trials"]}) == n
            and all(
                "error" not in r
                and r["counts"] == dict.fromkeys(("video_frame", "scalar", "tensor"), h)
                and len(r["received_ns"]) == h
                and 0 < r["first_frame_s"] <= r["total_s"]
                and all(a <= b for a, b in zip(r["received_ns"], r["received_ns"][1:], strict=False))
                for r in data["trials"]
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def rows(event, wanted):
    for i, rid in enumerate(event.get("request_ids", [])):
        if rid in wanted:
            yield rid, event["frames"][i], i


def correlate_worker_ids(worker, bindings, wanted):
    """Use API bridge bindings while retaining the original raw event files."""
    by_client, by_key, issues = {}, {}, []
    for event in bindings.get("events", []):
        if event.get("event") != "submission_bound" or event.get("request_id") not in wanted:
            continue
        rid, key = event["request_id"], event.get("submission_key")
        if not isinstance(key, str) or not key:
            issues.append("Invalid submission-key binding")
            continue
        if rid in by_client and by_client[rid] != key:
            issues.append("Client ID maps to multiple submissions within one cohort")
        if key in by_key and by_key[key] != rid:
            issues.append("Submission key maps to multiple client IDs")
        by_client[rid], by_key[key] = key, rid
    if set(by_client) != wanted:
        issues.append("Missing authoritative submission-key bindings for client requests")
    unknown = {
        key
        for event in worker["events"]
        if event["event"] == "engine_begin"
        for key in event.get("request_ids", [])
        if key not in by_key
    }
    if unknown:
        issues.append("Unbound engine submissions observed during the cohort")
    translated = []
    for event in worker["events"]:
        event = dict(event)
        if "request_ids" in event:
            event["request_ids"] = [by_key.get(key) for key in event["request_ids"]]
        if "request_id" in event:
            event["request_id"] = by_key.get(event["request_id"])
        translated.append(event)
    return {**worker, "events": translated}, by_client, issues


def analyze_events(worker, frontend, client, model, bindings=None):
    h, n = client["horizon"], client["requested"]
    wanted = {r["request_id"] for r in client["trials"]}
    issues = []
    identity_map = {}
    if bindings is not None:
        worker, identity_map, mapping_issues = correlate_worker_ids(worker, bindings, wanted)
        issues.extend(mapping_issues)
        if bindings.get("errors") or bindings.get("dropped"):
            issues.append("Bridge recorder dropped mappings or reported errors")
    for doc in (worker, frontend):
        if doc.get("dropped") or doc.get("errors"):
            issues.append("Recorder dropped events or reported observer errors")
    if not valid_client(client):
        issues.append("Incomplete client cohort")
    counts, hist = collections.Counter(), collections.Counter()
    per_request_counts = collections.defaultdict(collections.Counter)
    per_request_regions = collections.Counter()
    frame_events = collections.defaultdict(dict)
    executions = {}
    real_tokens = padded_tokens = 0
    region_calls = 0
    region_batches = 0
    fallback = 0
    replay_batch_ids = set()
    for event in worker["events"]:
        name = event["event"]
        matched = list(rows(event, wanted))
        if event.get("batch_id") and matched:
            entry = executions.setdefault(
                event["batch_id"],
                {
                    k: event[k]
                    for k in ("batch_id", "node", "walk", "request_ids", "frames", "ticks", "kinds", "spans")
                    if k in event
                },
            )
            if name in (
                "selected",
                "engine_begin",
                "engine_end",
                "gpu_done_observed",
                "postprocess_begin",
                "postprocess_end",
                "output_registered",
            ):
                entry.setdefault(name, event["t_ns"])
            if name == "whole_replay":
                entry["padded_rows"], entry["slot"] = event["padded_rows"], event.get("slot")
        if name == "engine_begin":
            for rid, frame, _i in matched:
                if 0 <= frame < h:
                    counts[event["node"]] += 1
                    per_request_counts[rid][event["node"]] += 1
        if name in ("whole_replay", "region_resolved") and matched:
            if name == "whole_replay":
                replay_batch_ids.add(event["batch_id"])
            else:
                region_calls += len(matched)
                region_batches += 1
                per_request_regions.update(rid for rid, _, _ in matched)
                fallback += int(not event["captured"])
            bs = len(event["request_ids"])
            padded = event.get("padded_rows")
            kind = event.get("region") or event["kinds"][0]
            span = (16 if "_prime_" in kind else 1) if name == "region_resolved" else event["spans"][0]
            if padded is not None:
                hist[event["node"], kind, bs, padded, span] += 1
                if event["node"] == "world_model":
                    real_tokens += bs * span
                    padded_tokens += padded * span
        for rid, frame, i in matched:
            if not 0 <= frame < h:
                continue
            output = frame_events[rid, frame]
            if event.get("node") == "image_decoder" and name in (
                "selected",
                "engine_begin",
                "engine_end",
                "gpu_done_observed",
                "output_registered",
            ):
                output.setdefault("decoder_" + name, event["t_ns"])
                output.setdefault("decoder_batch_id", event["batch_id"])
            if (
                event.get("node") == ("world_heads" if model == "iris_split" else "world_model")
                and name == "gpu_done_observed"
            ):
                last = 17 if frame % 19 == 0 else 16
                if model == "iris_frame" or event["ticks"][i] == last:
                    output.setdefault("producer_gpu_done_observed", event["t_ns"])
                    output.setdefault("producer_batch_id", event["batch_id"])
        if name == "stream_arrival_observed" and event.get("request_id") in wanted:
            frame_events[event["request_id"], event["frame"]].setdefault(
                event["signal"] + "_arrival_observed", event["t_ns"]
            )
        if name == "producer_outputs_stored":
            for rid, frame, i in matched:
                last = 17 if frame % 19 == 0 else 16
                if model == "iris_frame" or event["ticks"][i] == last:
                    frame_events[rid, frame].setdefault("producer_outputs_stored", event["t_ns"])
        if name == "decoder_ready_observed" and event.get("request_id") in wanted:
            frame_events[event["request_id"], event["frame"]].setdefault(name, event["t_ns"])
    expected = {
        "image_encoder": n,
        "world_model": n * (h if model == "iris_frame" else 17 * h + math.ceil(h / 19)),
        "image_decoder": n * h,
    }
    if model == "iris_split":
        expected["world_heads"] = n * (17 * h + math.ceil(h / 19))
    unit_counts = {k: v // n for k, v in expected.items()}
    if any(dict(per_request_counts[rid]) != unit_counts for rid in wanted):
        issues.append("Per-request execution counts disagree")
    if model == "iris_frame" and any(per_request_regions[rid] != 17 * h + math.ceil(h / 19) for rid in wanted):
        issues.append("Per-request inner region counts disagree")
    if dict(counts) != expected:
        issues.append(f"Execution counts disagree: {dict(counts)} != {expected}")
    if model == "iris_frame" and region_calls != n * (17 * h + math.ceil(h / 19)):
        issues.append("Missing piecewise region executions")
    for event in worker["events"]:
        if event["event"] == "engine_begin" and list(rows(event, wanted)):
            if (
                not (model == "iris_frame" and event["node"] == "world_model")
                and event["batch_id"] not in replay_batch_ids
            ):
                issues.append("Whole-node eager fallback or missing replay observation")
                break
    if fallback:
        issues.append("Piecewise eager fallback")
    for event in frontend.get("events", []):
        if event["event"] == "api_body_yield" and event["modality"] == "video_frame" and event["request_id"] in wanted:
            frame_events[event["request_id"], event["index"]]["api_body_yield"] = event["t_ns"]
    delays = collections.defaultdict(list)
    timeline = []
    links = [
        ("producer_gpu_done_observed", "decoder_ready_observed"),
        ("frame_codes_arrival_observed", "decoder_ready_observed"),
        ("decoder_ready_observed", "decoder_selected"),
        ("decoder_selected", "decoder_engine_begin"),
        ("decoder_output_registered", "api_body_yield"),
        ("api_body_yield", "client_received"),
    ]
    for trial in client["trials"]:
        if "received_ns" not in trial:
            continue
        for frame, stamp in enumerate(trial["received_ns"]):
            events = frame_events[trial["request_id"], frame]
            events["client_received"] = stamp
            required = [
                "producer_gpu_done_observed",
                "decoder_selected",
                "decoder_engine_begin",
                "decoder_gpu_done_observed",
                "api_body_yield",
            ]
            if model == "iris_async":
                required += [
                    "decoder_ready_observed",
                    "frame_codes_arrival_observed",
                    "frame_reward_class_arrival_observed",
                    "frame_ending_class_arrival_observed",
                ]
            missing = [key for key in required if key not in events]
            if missing:
                issues.append("Missing frame correlation: " + ",".join(missing))
            for left, right in links:
                if left in events and right in events:
                    delta = (events[right] - events[left]) / 1e6
                    if delta < 0:
                        issues.append("Negative causal interval: " + left + " -> " + right)
                    else:
                        delays[left + "_to_" + right].append(delta)
            timeline.append({"request_id": trial["request_id"], "frame": frame, **events})
    elapsed_cpu = worker["ended"]["cpu_ns"] - worker["started"]["cpu_ns"]
    if elapsed_cpu < 0:
        issues.append("Invalid CPU counter interval")
    return {
        "passed": not issues,
        "issues": sorted(set(issues)),
        "logical_counts": dict(counts),
        "submission_keys_by_client_id": identity_map,
        "logical_counts_by_request": {rid: dict(v) for rid, v in per_request_counts.items()},
        "piecewise_call_rows": region_calls,
        "whole_replay_batches": len(replay_batch_ids),
        "piecewise_replay_batches": region_batches,
        "worker_cpu_ms_per_frame": elapsed_cpu / 1e6 / (h * n),
        "world_token_weighted_padding_efficiency": real_tokens / padded_tokens if padded_tokens else None,
        "batch_histogram": [
            {"node": k[0], "kind": k[1], "real_rows": k[2], "padded_rows": k[3], "span": k[4], "batches": v}
            for k, v in sorted(hist.items())
        ],
        "delay_ms": {
            key: {"median": statistics.median(values), "min": min(values), "max": max(values)}
            for key, values in delays.items()
            if values
        },
        "timeline": timeline,
        "executions": list(executions.values()),
        "clock": "CLOCK_MONOTONIC",
        "limitations": [
            "GPU done timestamps here are host observations after existing waits.",
            "API body yield is not a kernel socket-write timestamp.",
            "Decoder readiness is first observed policy readiness, not an unsampled hardware arrival.",
        ],
    }


def complete(rows_, expected):
    return bool(
        expected
        and len(rows_) == len(expected)
        and {tuple(r["key"]) for r in rows_} == expected
        and all(r.get("passed") for r in rows_)
    )


def checklist(state):
    s = state["settings"]
    pairs = {(m, c) for m in MODELS for c in s["concurrency"]}

    def keys(rounds):
        return {(r, m, c) for r in range(rounds) for m, c in pairs}

    clean = bool(state["shutdowns"] and all(r["graceful"] for r in state["shutdowns"]))
    correctness_keys = {(phase, m) for phase in ("pre", "post") for m in MODELS}
    return {
        "prior_evidence": bool(state.get("prior_evidence")),
        "collector_smoke": bool(state.get("collector_smoke")),
        "gpu_qualification": bool(state.get("gpu_qualification")),
        "correctness": bool(state.get("plain_correctness")) and complete(state["correctness"], correctness_keys),
        "performance_controls": complete(state["baseline"], keys(s["baseline_rounds"])),
        "worker_profiling": complete(state["phases"], keys(s["phase_rounds"])),
        "gpu_graph_traces": bool(state.get("nsys_pilot")) and complete(state["graph"], keys(s["trace_rounds"])),
        "gpu_node_traces": bool(state.get("nsys_pilot"))
        and complete(state["node"], {(r, m, 1) for r in range(s["trace_rounds"]) for m in MODELS}),
        "overhead_assessed": bool(state.get("overhead_assessed")),
        "figures_generated": bool(state.get("figures_generated")),
        "clean_shutdowns": clean,
    }
