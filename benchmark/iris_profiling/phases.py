"""Read existing phase windows without adding nested spans or waits together."""

import collections

from benchmark.iris_profiling.analysis import count_fields
from benchmark.worker_phases.phases import parse_line, segment


def summarize(path, start_unix=None, end_unix=None):
    previous = {}
    selected, counters = [], collections.defaultdict(lambda: [0.0, 0])
    all_records = 0
    with open(path) as source:
        for line in source:
            record = parse_line(line)
            if record is None:
                continue
            all_records += 1
            prev = previous.get(record.worker)
            previous[record.worker] = record
            # A flush's timestamp marks its end, not its start. Retain a window
            # only when both consecutive flushes belong to this workload.
            if start_unix is not None and (
                prev is None or prev.ts is None or record.ts is None or prev.ts < start_unix or record.ts > end_unix
            ):
                continue
            selected.append(record)
            for name, counter in count_fields(line).items():
                counters[name][0] += counter["sum_estimate"]
                counters[name][1] += counter["n"]
    sums = collections.defaultdict(lambda: [0.0, 0])
    for record in selected:
        for name, value in record.phases.items():
            sums[name][0] += value.mean * value.n
            sums[name][1] += value.n
    durations = {
        key: {"mean_ms": total / n, "duration_sum_estimate_ms": total, "samples": n}
        for key, (total, n) in sums.items()
        if n
    }
    return {
        "records": len(selected),
        "all_records": all_records,
        "window_unix": [start_unix, end_unix],
        "phases": durations,
        "count_fields": {
            key: {"sum_estimate": total, "samples": n, "mean": total / n} for key, (total, n) in counters.items() if n
        },
        "segments": [
            {
                "worker": s.worker,
                "iterations": list(s.iters),
                "records": len(s.records),
                "mean_inflight_rows": s.mean_bs,
                "phases": s.summary(),
            }
            for s in segment(selected)
        ],
        "limitations": [
            "Rounded window means: sums are estimates, not raw samples.",
            "Keyed/unkeyed spans and parent/child spans can duplicate time; do not sum them.",
            "Waits are reported separately from work; GPU event time can contain launch gaps.",
            "Phase windows cover an interior subset; do not divide their sum by whole-cohort frames.",
            "Row counters and window bs are not real/padded execution histograms.",
        ],
    }
