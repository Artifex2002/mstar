"""Exploratory quick-study figures; missing cells stay missing, never zero."""

import base64
import html
import os
from pathlib import Path

from benchmark.iris_profiling.quick import MODELS
from benchmark.iris_profiling.report import table
from benchmark.iris_profiling.runner import read

LIMITS = (
    "Exploratory subset, not completion of the full profiling protocol. One fresh server per graph/arm; "
    "two cohorts share that boot. Dots/ranges are observations, not confidence intervals. "
    "The baseline retains constructor-only worker identification and untimed CPU-counter reads. "
    "Process CPU/frame includes all worker threads; it is CPU consumption, not critical-path wall latency. "
    "Phase means cover interior windows and different work per scheduled step. Never sum nested, keyed/unkeyed "
    "or wait/work spans, or divide partial-window sums by whole-cohort frames. event_sync waits for GPU "
    "completion; await_gpu waits for the GPU thread's host work. Small event_sync alone does not rule out "
    "hidden host synchronizations. Row-window counters are not actual real/padded batch histograms. "
    "GPU traces, when available, cover Serial/Frame only, two requests each, without per-request/batch attribution. "
    "Kernel-duration sums, interval unions and graph spans differ; kernel-active fraction is not SM occupancy. "
    "No Async internal queue-delay diagnosis or producer/decoder GPU overlap is established by this subset. "
    "Use measured CPU/frame and client controls to motivate hypotheses; phase plots alone cannot prove causality."
)


def render(output):
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output)
    state = read(out / "summary.json")
    rows, phases, overhead, frames, gpu, kernels = [], [], [], [], [], []
    for arm in ("baseline", "phases"):
        for r in state.get(arm, []):
            if "client" not in r:
                continue
            key = dict(model=r["model"], arm=arm, concurrency=r["concurrency"], repeat=r["key"][-1], passed=r["passed"])
            client = r["client"]
            rows.append(
                {
                    **key,
                    "frames_per_s": client["frames_per_s"],
                    "first_frame_ms": client["median_first_frame_ms"],
                    "request_ms": client["median_request_ms"],
                    "worker_cpu_ms_per_frame": r["worker_cpu_ms_per_frame"],
                }
            )
            for trial in client["trials"]:
                frames.append(
                    {
                        **key,
                        "request_id": trial["request_id"],
                        "first_frame_ms": trial["first_frame_s"] * 1000,
                        "inter_frame_gaps_ms": [x * 1000 for x in trial["frame_gaps_s"]],
                    }
                )
            if r.get("phase_summary"):
                doc = read(r["phase_summary"])
                phases.extend({**key, "phase": name, **value} for name, value in doc["phases"].items())
    for r in rows:
        if r["arm"] != "phases" or r["concurrency"] != 4 or not r["passed"]:
            continue
        ref = next(
            (
                b
                for b in rows
                if b["arm"] == "baseline" and b["model"] == r["model"] and b["repeat"] == r["repeat"] and b["passed"]
            ),
            None,
        )
        if ref:
            overhead.append(
                {
                    "model": r["model"],
                    "repeat": r["repeat"],
                    "throughput_change_percent": (r["frames_per_s"] / ref["frames_per_s"] - 1) * 100,
                    "first_frame_change_percent": (r["first_frame_ms"] / ref["first_frame_ms"] - 1) * 100,
                }
            )
    for r in state.get("node", []):
        if not r.get("trace"):
            continue
        trace = r["trace"]
        gpu.append(
            {
                "model": r["model"],
                "passed": r["passed"],
                "issues": trace["issues"],
                **{
                    k: trace.get(k)
                    for k in (
                        "kernel_activities",
                        "cuda_graph_launches",
                        "memcpy_bytes",
                        "kernel_duration_sum_ms",
                        "observed_kernel_active_fraction",
                    )
                },
            }
        )
        kernels.extend({"model": r["model"], **k} for k in trace.get("top_kernels", []))
        control = next((c for c in state.get("trace_controls", []) if c["model"] == r["model"]), None)
        if control and r["passed"]:
            gpu[-1]["throughput_change_vs_short_control_percent"] = (
                r["client"]["frames_per_s"] / control["client"]["frames_per_s"] - 1
            ) * 100
    for name, data in (
        ("performance", rows),
        ("phases", phases),
        ("profiler_effect", overhead),
        ("client_frame_intervals", frames),
        ("gpu_summary", gpu),
        ("top_kernels", kernels),
    ):
        table(out / (name + ".csv"), data)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    images = []

    def finish(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", dpi=180)
        plt.close(fig)
        images.append(figures / (name + ".png"))

    if rows:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, field, label in zip(
            axes,
            ("frames_per_s", "first_frame_ms", "worker_cpu_ms_per_frame"),
            ("Output frames/s", "Median first-frame latency (ms)", "Worker process CPU ms/frame"),
            strict=True,
        ):
            for i, model in enumerate(MODELS):
                for arm, offset, color in (("baseline", -0.12, "tab:blue"), ("phases", 0.12, "tab:orange")):
                    values = [
                        r[field]
                        for r in rows
                        if r["model"] == model and r["arm"] == arm and r["concurrency"] == 4 and r["passed"]
                    ]
                    ax.scatter(
                        [i + offset] * len(values), values, color=color, alpha=0.7, label=arm if i == 0 else None
                    )
            ax.set_xticks(range(4), ["Serial", "Frame", "Split", "Async"])
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
        axes[0].legend()
        fig.suptitle("H=20, C=4; two cohorts per server/arm (exploratory)")
        finish(fig, "client_and_cpu")
    if phases:
        # A keyed walk can carry different work across graphs. Retain names and
        # units; never present these means as CPU cost per output frame.
        names = (
            "worker.gpu_thread.prepare_inputs",
            "worker.gpu_thread.exec",
            "worker.plan_thread.pre_plan",
            "worker.postprocess.route",
            "worker.postprocess.event_sync",
            "await_gpu",
        )
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
        for ax, name in zip(axes.flat, names, strict=True):
            for i, model in enumerate(MODELS):
                for cap, offset, color in ((1, -0.12, "tab:green"), (4, 0.12, "tab:orange")):
                    values = [
                        p["mean_ms"]
                        for p in phases
                        if p["phase"] == name and p["model"] == model and p["concurrency"] == cap and p["passed"]
                    ]
                    ax.scatter([i + offset] * len(values), values, color=color, label=f"C={cap}" if i == 0 else None)
            ax.set_title(name.replace("worker.", ""), fontsize=9)
            ax.set_xticks(range(4), ["Serial", "Frame", "Split", "Async"], fontsize=8)
            ax.set_ylabel("Wall ms / invocation")
            ax.set_ylim(bottom=0)
        axes.flat[0].legend()
        fig.suptitle("Phase and wait observations; different work per step, no additive totals")
        finish(fig, "phase_observations")
    title = "IRIS quick profiling — " + ("core collected" if state.get("quick_core_complete") else "PARTIAL")
    body = f"<h1>{html.escape(title)}</h1><p>{html.escape(LIMITS)}</p>"
    body += "<h2>Collection status</h2><pre>" + html.escape(str(state.get("quick_checklist", {}))) + "</pre>"
    body += "<p>" + html.escape(state.get("gpu_status", "GPU traces not attempted")) + "</p>"
    body += "<pre>" + html.escape(str(state.get("errors", {}))) + "</pre>"
    for name, data in (("Client / process CPU", rows), ("Profiler effect at C4 (%)", overhead), ("Optional GPU", gpu)):
        body += f"<h2>{html.escape(name)}</h2><pre>{html.escape(str(data))}</pre>"
    for image in images:
        encoded = base64.b64encode(image.read_bytes()).decode()
        body += f'<img style="max-width:100%" src="data:image/png;base64,{encoded}">'
    body += "<p>Raw phase and per-request frame intervals are in CSV files. Compare graphs using common CPU/frame "
    body += "and client units; inspect keyed phase names for explanations. Missing points remain missing.</p>"
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>IRIS quick profile</title>'
        "<style>body{font:16px system-ui;max-width:1200px;margin:2em auto}pre{white-space:pre-wrap}</style>" + body
    )
