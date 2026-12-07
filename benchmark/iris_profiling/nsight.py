"""Version-adaptive Nsight SQLite analysis; missing activity never passes."""

import collections
import re
import sqlite3
import statistics


def interval_union(intervals, lower=None, upper=None):
    merged = []
    for start, end in sorted(intervals):
        start = max(start, lower) if lower is not None else start
        end = min(end, upper) if upper is not None else end
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def pid_matches(value, pid):
    return value is not None and (int(value) == pid or int(value) >> 24 == pid)


def analyze_sqlite(path, worker_pid, granularity, *, require_batch_correlations=True):
    issues = []
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        def records(table):
            return [dict(row) for row in conn.execute(f'SELECT * FROM "{table}"')] if table in tables else []

        strings = {row["id"]: row["value"] for row in records("StringIds")}

        def text(row):
            value = row.get("text")
            if isinstance(value, str):
                return value
            return strings.get(row.get("textId"), "")

        nvtx = [row for row in records("NVTX_EVENTS") if pid_matches(row.get("globalTid"), worker_pid)]
        sync = collections.defaultdict(list)
        for row in nvtx:
            match = re.fullmatch(r"IRIS_SYNC:([\w-]+):(\d+)", text(row))
            if match:
                sync[match[1]].append((row["start"], int(match[2])))
        if len(sync) != 1:
            return {
                "passed": False,
                "issues": ["Missing or ambiguous worker clock markers"],
                "tables": sorted(tables),
                "path": str(path),
            }
        token, anchors = next(iter(sync.items()))
        if len(anchors) < 2:
            issues.append("Only one worker clock anchor")
        offsets = [host - device for device, host in anchors]
        offset = statistics.median(offsets)
        uncertainty = max(offsets) - min(offsets)
        if uncertainty > 2_000_000:
            issues.append("Profiler/host clock drift exceeds 2ms")
        lower, upper = min(x[0] for x in anchors), max(x[0] for x in anchors)

        def activity(table):
            return [
                r
                for r in records(table)
                if pid_matches(r.get("globalPid"), worker_pid)
                and r.get("end", 0) > lower
                and r.get("start", upper) < upper
            ]

        kernels = activity("CUPTI_ACTIVITY_KIND_KERNEL")
        if not kernels:
            kernels = activity("CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
        graphs = activity("CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        copies = activity("CUPTI_ACTIVITY_KIND_MEMCPY")
        api = []
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            api.extend(
                r
                for r in records(table)
                if pid_matches(r.get("globalTid"), worker_pid) and lower <= r["start"] <= upper
            )
        launches = [r for r in api if "GraphLaunch" in strings.get(r.get("nameId"), "")]
        if not launches:
            issues.append("No worker CUDA-graph launches in collection")
        if not (kernels or graphs):
            issues.append("No worker GPU activity in collection")
        if granularity == "node" and not any(r.get("graphNodeId") for r in kernels):
            issues.append("No per-node captured kernel activity")
        batches = []
        for r in nvtx:
            name = text(r)
            if name.startswith("IRIS_BATCH:") and r.get("end") is not None:
                batches.append((r["start"], r["end"], r["globalTid"], name.split(":", 1)[1]))
        if not batches and require_batch_correlations:
            issues.append("No worker batch NVTX ranges")
        # CUDA launch correlation, not temporal overlap between CPU and GPU.
        api_batch = {}
        for start, end, tid, batch_id in batches:
            for call in api:
                if call.get("globalTid") == tid and start <= call["start"] <= end:
                    api_batch[call.get("correlationId")] = batch_id
        gpu_by_batch = {}
        uncorrelated = 0
        # Graph-level capture can contain both opaque captured graphs and
        # visible eager staging kernels. Neither set may hide the other. Node
        # mode uses individual kernels so graph spans do not fill their gaps.
        correlated_activity = kernels + graphs if granularity == "graph" else kernels
        for event in correlated_activity:
            batch_id = api_batch.get(event.get("correlationId"))
            if batch_id is None:
                uncorrelated += 1
                continue
            item = gpu_by_batch.setdefault(
                batch_id, {"start_ns": float("inf"), "end_ns": 0, "activities": 0, "intervals_ns": []}
            )
            item["start_ns"] = min(item["start_ns"], event["start"] + offset)
            item["end_ns"] = max(item["end_ns"], event["end"] + offset)
            item["activities"] += 1
            item.setdefault("intervals_ns", []).append([event["start"] + offset, event["end"] + offset])
        coverage = len(gpu_by_batch) / len(batches) if batches else 0
        if coverage < 0.95 and require_batch_correlations:
            issues.append("Less than 95% of worker batches have CUDA activity correlation")
        names = collections.defaultdict(lambda: [0, 0])
        for k in kernels:
            name = strings.get(k.get("demangledName"), strings.get(k.get("shortName"), "unknown"))
            names[name][0] += 1
            names[name][1] += k["end"] - k["start"]
        for batch_id, item in gpu_by_batch.items():
            entries = [r for r in launches if api_batch.get(r.get("correlationId")) == batch_id]
            if entries:
                enqueue = min(r["start"] for r in entries) + offset
                item["first_graph_api_start_ns"] = enqueue
                item["first_gpu_after_graph_api_start_ms"] = (item["start_ns"] - enqueue) / 1e6
        directions = collections.defaultdict(lambda: {"count": 0, "bytes": 0})
        for copy in copies:
            key = str(copy.get("copyKind", "unknown"))
            directions[key]["count"] += 1
            directions[key]["bytes"] += copy.get("bytes", 0)
        duration = upper - lower
        return {
            "passed": not issues,
            "issues": issues,
            "path": str(path),
            "token": token,
            "worker_pid": worker_pid,
            "granularity": granularity,
            "per_batch_activity_source": "graph-and-kernel-spans" if granularity == "graph" else "kernel-intervals",
            "clock_offset_ns": offset,
            "clock_anchor_spread_ns": uncertainty,
            "window_ns": [lower + offset, upper + offset],
            "cuda_graph_launches": len(launches),
            "kernel_activities": len(kernels),
            "graph_activities": len(graphs),
            "memcpy_activities": len(copies),
            "memcpy_bytes": sum(r.get("bytes", 0) for r in copies),
            "memcpy_by_copy_kind": dict(directions),
            "stream_ids": sorted({r["streamId"] for r in kernels + graphs + copies if "streamId" in r}),
            "context_ids": sorted({r["contextId"] for r in kernels + graphs + copies if "contextId" in r}),
            "observed_kernel_active_fraction": interval_union([(r["start"], r["end"]) for r in kernels], lower, upper)
            / duration
            if duration and kernels
            else None,
            "graph_elapsed_union_fraction": interval_union([(r["start"], r["end"]) for r in graphs], lower, upper)
            / duration
            if duration and graphs
            else None,
            "kernel_duration_sum_ms": sum(r["end"] - r["start"] for r in kernels) / 1e6,
            "batch_correlations_required": require_batch_correlations,
            "correlated_batch_fraction": coverage if batches else None,
            "uncorrelated_activities": uncorrelated,
            "gpu_by_batch": gpu_by_batch,
            "top_kernels": [
                {"name": k, "calls": v[0], "duration_sum_ms": v[1] / 1e6}
                for k, v in sorted(names.items(), key=lambda x: x[1][1], reverse=True)[:30]
            ],
            "limitations": ([] if require_batch_correlations else [
                "Aggregate worker trace only; no request, frame or batch attribution is validated."
            ]) + [
                "Profiler-perturbed activity; kernel-active fraction is not SM occupancy.",
                "Kernel duration sums can exceed elapsed time when streams overlap.",
            ],
        }
