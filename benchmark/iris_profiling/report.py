"""Build reviewable tables and figures, even when some collection stages failed."""

import base64
import csv
import html
import json
import os
import statistics
from pathlib import Path

from benchmark.iris_profiling.analysis import MODELS


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def matched_overhead(state):
    rows = []
    for mode in ("phases", "graph", "node"):
        for actual in state[mode]:
            if not actual.get("passed"):
                continue
            reference = next((r for r in state["baseline"] if r["key"] == actual["key"] and r.get("passed")), None)
            if reference is None:
                continue
            control = reference if mode == "phases" else reference.get("short_control")
            if control is None or not control.get("passed"):
                continue
            a, b = actual["client"], control["client"]
            if (a["requested"], a["horizon"], a["concurrency"]) != (b["requested"], b["horizon"], b["concurrency"]):
                continue
            fps = (a["frames_per_s"] / b["frames_per_s"] - 1) * 100
            first = (a["median_first_frame_ms"] / b["median_first_frame_ms"] - 1) * 100
            rows.append(
                {
                    "mode": mode,
                    "repeat": actual["key"][0],
                    "model": actual["key"][1],
                    "concurrency": actual["key"][2],
                    "requests": a["requested"],
                    "throughput_change_percent": fps,
                    "first_frame_change_percent": first,
                    "within_5_percent_target": abs(fps) <= 5 and abs(first) <= 5,
                }
            )
    return rows


def joined_timeline(cpu, gpu):
    """Join by recorded launch identities, never by CPU/GPU temporal overlap."""
    out = []
    by_batch = gpu.get("gpu_by_batch", {})
    for frame in cpu["timeline"]:
        frame = dict(frame)
        for side in ("producer", "decoder"):
            record = by_batch.get(frame.get(side + "_batch_id"))
            if record:
                frame[side + "_gpu_start"] = record["start_ns"]
                frame[side + "_gpu_end"] = record["end_ns"]
        out.append(frame)
    return out


def generate(output, state):
    # Colab exports an inline backend from its notebook environment. The
    # isolated report interpreter need not have that module; matplotlib reads
    # MPLBACKEND during import, before a later use("Agg") could fix it.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    rows, batches, delays, kernels, gpu_stats, timelines, executions = [], [], [], [], [], [], []
    for mode in ("baseline", "phases", "graph", "node"):
        for result in state[mode]:
            if "client" not in result:
                continue
            client = result["client"]
            key = {
                "mode": mode,
                "repeat": result["key"][0],
                "model": result["key"][1],
                "concurrency": result["key"][2],
                "passed": result["passed"],
            }
            rows.append(
                {
                    **key,
                    "frames_per_s": client["frames_per_s"],
                    "first_frame_ms": client["median_first_frame_ms"],
                    "request_ms": client.get("median_request_ms"),
                    "worker_cpu_ms_per_frame": result["worker_cpu_ms_per_frame"],
                }
            )
            if result.get("events_analysis"):
                analysis = read(result["events_analysis"])
                batches.extend({**key, **r} for r in analysis["batch_histogram"])
                delays.extend({**key, "interval": k, **v} for k, v in analysis["delay_ms"].items())
                timeline = analysis["timeline"]
                gpu = {}
                if result.get("nsight_report"):
                    gpu = read(Path(result["nsight_report"]).with_suffix(".analysis.json"))
                    timeline = joined_timeline(analysis, gpu)
                    kernels.extend({**key, **k} for k in gpu["top_kernels"])
                    gpu_stats.append(
                        {
                            **key,
                            **{
                                k: v
                                for k, v in gpu.items()
                                if k not in ("gpu_by_batch", "top_kernels", "issues", "limitations")
                            },
                        }
                    )
                by_batch = gpu.get("gpu_by_batch", {})
                producer_intervals, decoder_intervals = [], []
                for batch in analysis.get("executions", []):
                    device = by_batch.get(batch["batch_id"], {})
                    executions.append({**key, **batch, **{k: v for k, v in device.items() if k != "intervals_ns"}})
                    target = decoder_intervals if batch["node"] == "image_decoder" else producer_intervals
                    if batch["node"] in ("image_decoder", "world_model", "world_heads"):
                        target.extend(device.get("intervals_ns", []))
                if gpu and result.get("nsight_report"):
                    from benchmark.iris_profiling.nsight import interval_union

                    overlap = (
                        interval_union(producer_intervals)
                        + interval_union(decoder_intervals)
                        - interval_union(producer_intervals + decoder_intervals)
                    ) / 1e6
                    gpu_stats[-1]["producer_decoder_activity_overlap_ms"] = overlap
                timelines.extend({**key, **t} for t in timeline)
    overhead = matched_overhead(state)
    for name, values in [
        ("performance", rows),
        ("batches", batches),
        ("frame_intervals", delays),
        ("kernels", kernels),
        ("gpu_activity", gpu_stats),
        ("frame_timeline", timelines),
        ("execution_timeline", executions),
        ("profiler_overhead", overhead),
    ]:
        table(out / (name + ".csv"), values)
    expected = state["settings"]["phase_rounds"] * 8 + state["settings"]["trace_rounds"] * 12
    state["overhead_assessed"] = len(overhead) == expected
    # This is a conservative interpretation flag, not a claim that a 5% threshold
    # establishes causality. Show all paired observations and fresh-boot variation.
    state["low_perturbation_target_met"] = bool(overhead and all(r["within_5_percent_target"] for r in overhead))
    plot_files = []

    def finish(name, fig):
        fig.tight_layout()
        path = figures / (name + ".png")
        fig.savefig(path, dpi=180)
        fig.savefig(figures / (name + ".pdf"))
        plt.close(fig)
        plot_files.append(path)

    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, field, label in zip(
            axes, ("frames_per_s", "first_frame_ms"), ("Output frames/s", "Median first frame (ms)"), strict=True
        ):
            for ci, c in enumerate((1, 4)):
                for mi, model in enumerate(MODELS):
                    values = [
                        r[field]
                        for r in rows
                        if r["mode"] == "baseline" and r["passed"] and r["concurrency"] == c and r["model"] == model
                    ]
                    if values:
                        x = mi + (ci - 0.5) * 0.24
                        ax.scatter([x] * len(values), values, s=18, alpha=0.6, color=f"C{ci}")
                        ax.plot([x - 0.07, x + 0.07], [statistics.median(values)] * 2, color=f"C{ci}", linewidth=3)
                ax.plot([], [], "o", color=f"C{ci}", label=f"C={c}")
            ax.set(xticks=range(4), xticklabels=MODELS, ylabel=label)
            ax.tick_params(axis="x", rotation=20)
            ax.legend()
        fig.suptitle("Unprofiled controls: points are independent server restarts; bars are medians")
        finish("performance_controls", fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        for mi, mode in enumerate(("baseline", "phases", "graph", "node")):
            values = [r for r in rows if r["passed"] and r["mode"] == mode and r["concurrency"] == 1]
            for i, model in enumerate(MODELS):
                y = [r["worker_cpu_ms_per_frame"] for r in values if r["model"] == model]
                ax.scatter([i + (mi - 1.5) * 0.15] * len(y), y, s=20, color=f"C{mi}")
            ax.scatter([], [], label=mode, color=f"C{mi}")
        ax.set(xticks=range(4), xticklabels=MODELS, ylabel="Worker process CPU ms / delivered frame")
        ax.legend()
        finish("worker_cpu_per_frame", fig)
    if batches:
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        for ax, model in zip(axes, MODELS, strict=True):
            selected = [
                r
                for r in batches
                if r["mode"] == "phases"
                and r["model"] == model
                and r["node"] == "world_model"
                and r["concurrency"] == 4
            ]
            counts = {}
            for r in selected:
                k = (r["real_rows"], r["padded_rows"])
                counts[k] = counts.get(k, 0) + r["batches"]
            keys = sorted(counts)
            ax.bar(range(len(keys)), [counts[k] for k in keys])
            ax.set(
                title=model,
                xticks=range(len(keys)),
                xticklabels=[f"{a}/{b}" for a, b in keys],
                xlabel="Real / capture rows",
                ylabel="Executed batches",
            )
        finish("batch_geometry", fig)
    # The phase table deliberately shows separate spans, not a misleading stack.
    phase_rows = []
    phase_names = [
        "worker.schedule.cpu",
        "worker.gpu_thread.prepare_inputs.cpu",
        "worker.plan_thread.pre_plan.cpu",
        "worker.postprocess.event_sync",
        "await_gpu",
    ]
    for r in state["phases"]:
        if not r.get("passed") or not r.get("phase_summary"):
            continue
        for name, stats in read(r["phase_summary"])["phases"].items():
            phase_rows.append(
                {"repeat": r["key"][0], "model": r["key"][1], "concurrency": r["key"][2], "phase": name, **stats}
            )
    table(out / "worker_phases.csv", phase_rows)
    if phase_rows:
        fig, axes = plt.subplots(len(phase_names), 1, figsize=(10, 11), sharex=True)
        for ax, phase in zip(axes, phase_names, strict=True):
            for i, model in enumerate(MODELS):
                values = [
                    r["mean_ms"]
                    for r in phase_rows
                    if r["model"] == model and r["concurrency"] == 4 and r["phase"] == phase
                ]
                ax.scatter([i] * len(values), values)
            ax.set(
                ylabel="Wall ms" if phase in ("await_gpu", "worker.postprocess.event_sync") else "Thread CPU ms",
                title=phase,
            )
        axes[-1].set(xticks=range(4), xticklabels=MODELS)
        fig.suptitle("Individual phase means: nested spans and waits are not summed")
        finish("worker_phases", fig)
    if timelines:
        fig, axes = plt.subplots(4, 1, figsize=(13, 11))
        for ax, model in zip(axes, MODELS, strict=True):
            selected = [
                t
                for t in timelines
                if t["model"] == model and t["mode"] == "node" and t["repeat"] == 0 and t["concurrency"] == 1
            ]
            if not selected:
                ax.set_title(model + ": GPU-correlated timeline unavailable")
                continue
            rid = selected[0]["request_id"]
            selected = [r for r in selected if r["request_id"] == rid]
            origin = min(r.get("producer_gpu_start", r["producer_gpu_done_observed"]) for r in selected)
            for row in selected:
                f = row["frame"]
                for side, color in (("producer", "C0"), ("decoder", "C1")):
                    if side + "_gpu_start" in row:
                        a, b = row[side + "_gpu_start"], row[side + "_gpu_end"]
                        ax.broken_barh([((a - origin) / 1e6, (b - a) / 1e6)], (f - 0.3, 0.6), color=color)
                ax.scatter((row["client_received"] - origin) / 1e6, f, marker="|", color="black")
            ax.set(
                title=model + ": final producer call, decoder GPU span, client receipt",
                xlabel="Milliseconds from first displayed producer call",
                ylabel="Frame (zero based)",
            )
        finish("correlated_frame_timelines", fig)
        async_rows = [
            t
            for t in timelines
            if t["model"] in ("iris", "iris_async")
            and t["mode"] == "phases"
            and t["repeat"] == 0
            and t["concurrency"] == 4
        ]
        if async_rows:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, model in zip(axes, ("iris", "iris_async"), strict=True):
                for row in async_rows:
                    if row["model"] != model:
                        continue
                    start = row["producer_gpu_done_observed"]
                    for field, color in [
                        ("decoder_selected", "C0"),
                        ("decoder_gpu_done_observed", "C1"),
                        ("api_body_yield", "C2"),
                        ("client_received", "C3"),
                    ]:
                        if field in row:
                            ax.scatter(row["frame"] + 1, (row[field] - start) / 1e6, s=8, color=color)
                for label, color in [
                    ("decoder selected", "C0"),
                    ("decoder done observed", "C1"),
                    ("API body yield", "C2"),
                    ("client receipt", "C3"),
                ]:
                    ax.scatter([], [], s=10, color=color, label=label)
                ax.set(title=model, xlabel="Frame", ylabel="ms after producer completion observed")
                ax.legend(fontsize=7)
            finish("async_delivery", fig)
    if executions:
        fig, axes = plt.subplots(4, 1, figsize=(13, 11))
        for ax, model in zip(axes, MODELS, strict=True):
            chosen = [
                r
                for r in executions
                if r["model"] == model and r["mode"] == "node" and r["repeat"] == 0 and r["concurrency"] == 1
            ]
            if not chosen:
                ax.set_title(model + ": no correlated CPU/GPU execution excerpt")
                continue
            rid = chosen[0]["request_ids"][0]
            chosen = [r for r in chosen if rid in r["request_ids"] and r["frames"][r["request_ids"].index(rid)] < 2]
            origin = min(r["selected"] for r in chosen if "selected" in r)
            nodes = list(dict.fromkeys(r["node"] for r in chosen))
            for r in chosen:
                y = nodes.index(r["node"])
                if "selected" in r and "engine_end" in r:
                    ax.broken_barh(
                        [((r["selected"] - origin) / 1e6, (r["engine_end"] - r["selected"]) / 1e6)],
                        (2 * y + 0.1, 0.55),
                        color="C0",
                    )
                if "start_ns" in r:
                    ax.broken_barh(
                        [((r["start_ns"] - origin) / 1e6, (r["end_ns"] - r["start_ns"]) / 1e6)],
                        (2 * y + 0.8, 0.55),
                        color="C1",
                    )
            ax.set(
                title=model + ": blue = selection to host forward return; orange = GPU activity span",
                yticks=[2 * i + 0.7 for i in range(len(nodes))],
                yticklabels=nodes,
                xlabel="ms from first selection (first two frames)",
            )
        finish("cpu_gpu_execution_excerpts", fig)
    state["figures_generated"] = bool(
        rows
        and batches
        and phase_rows
        and timelines
        and gpu_stats
        and any(p.name == "correlated_frame_timelines.png" for p in plot_files)
    )
    evidence = [
        {
            "question": "Serial versus Frame outer overhead",
            "evidence": "worker_cpu_per_frame, worker_phases.csv, batches.csv",
            "status": "Compare actual CPU/frame and batch geometry; no automatic causal conclusion.",
        },
        {
            "question": "Split boundary cost",
            "evidence": "logical counts in *analysis.json; phases, GPU activity and memcpy tables",
            "status": "Distinguish logical handoffs from measured physical copies.",
        },
        {
            "question": "Async first-frame delay",
            "evidence": "frame_timeline.csv, async_delivery, queue observations in raw events",
            "status": (
                "Locate measured intervals; exact transport publication and socket-write times are not collected."
            ),
        },
        {
            "question": "Batch, padding and context refresh",
            "evidence": "batches.csv, frame 19/20 in frame_timeline.csv, kernel summaries",
            "status": "Frame outer-step GPU spans include multiple inner calls; use Nsight IRIS_REGION ranges to zoom.",
        },
    ]
    dump(out / "evidence_map.json", evidence)
    # Recompute after flags change; this report must never say COMPLETE merely
    # because figures could be rendered from a partial collection.
    from benchmark.iris_profiling.analysis import checklist

    checks = checklist(state)
    status = "COMPLETE" if all(checks.values()) else "INCOMPLETE"
    pictures = "".join(
        "<h2>"
        + html.escape(p.stem)
        + '</h2><img style="width:100%;max-width:1300px" src="data:image/png;base64,'
        + base64.b64encode(p.read_bytes()).decode()
        + '">'
        for p in plot_files
    )
    report = f"""<!doctype html><meta charset="utf-8"><title>IRIS four-graph profiling</title>
    <body style="font:16px system-ui;max-width:1400px;margin:40px auto;padding:20px">
    <h1>IRIS four-graph profiling: {status}</h1>
    <pre>{html.escape(json.dumps(checks, indent=2))}</pre>
    <p>Points represent server restarts, not independent requests. Ranges are observed ranges, not confidence intervals.
    GPU-active interval unions are not SM occupancy. Nested/wait phase spans are not additive.
    API body yield is an HTTP body observation, not a socket-write timestamp.</p>
    <p>Low-perturbation 5% target met for all matched observations: {state["low_perturbation_target_met"]}.
    If false, treat detailed traces as diagnostic evidence and check whether ranking/batching changed
    before causal claims.</p>
    <h2>Missing evidence / collection errors</h2><pre>{html.escape(json.dumps(state.get("errors", {}), indent=2))}</pre>
    {pictures}<h2>Evidence and remaining uncertainty</h2><pre>{html.escape(json.dumps(evidence, indent=2))}</pre>
    <p>Full numeric tables, original logs, bounded raw events, correctness arrays,
    and Nsight reports accompany this file.</p></body>"""
    (out / "report.html").write_text(report)
