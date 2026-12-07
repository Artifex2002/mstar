"""Profiling must preserve execution and reject missing/uncorrelated evidence."""

import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.iris_profiling import probe
from benchmark.iris_profiling.analysis import MODELS, analyze_events, checklist, valid_client
from benchmark.iris_profiling.control import Recorder, command
from benchmark.iris_profiling.nsight import analyze_sqlite, interval_union
from benchmark.iris_profiling.phases import summarize
from benchmark.iris_profiling.report import joined_timeline, matched_overhead

ROOT = Path(__file__).resolve().parents[2]


def client(h=1):
    return {
        "horizon": h,
        "requested": 1,
        "completed": 1,
        "failed": 0,
        "frames": h,
        "trials": [
            {
                "index": 0,
                "request_id": "wire",
                "counts": dict.fromkeys(("video_frame", "scalar", "tensor"), h),
                "received_ns": [1000 + i * 1000 for i in range(h)],
                "first_frame_s": 0.1,
                "total_s": 0.2,
            }
        ],
    }


def events(model, h=1):
    worker = {
        "mode": "events",
        "events": [],
        "started": {"cpu_ns": 0},
        "ended": {"cpu_ns": 1000},
        "dropped": 0,
        "errors": [],
    }
    frontend = {"events": []}
    stamp = 0

    def add(name, node, frame, tick=0, **extra):
        nonlocal stamp
        stamp += 1
        value = {
            "event": name,
            "t_ns": stamp,
            "node": node,
            "request_ids": ["wire"],
            "frames": [frame],
            "ticks": [tick],
            "spans": [1],
            "kinds": ["observation"],
            "batch_id": f"{node}-{frame}-{tick}",
            **extra,
        }
        worker["events"].append(value)

    def execute(node, frame, tick=0):
        add("selected", node, frame, tick)
        add("engine_begin", node, frame, tick)
        if node != "world_model" or model != "iris_frame":
            add("whole_replay", node, frame, tick, padded_rows=1)
        add("gpu_done_observed", node, frame, tick)

    execute("image_encoder", 0)
    for frame in range(h):
        calls = 18 if frame % 19 == 0 else 17
        for tick in range(1 if model == "iris_frame" else calls):
            execute("world_model", frame, tick)
            if model == "iris_split":
                execute("world_heads", frame, tick)
        if model == "iris_frame":
            for i in range(calls):
                add(
                    "region_resolved",
                    "world_model",
                    frame,
                    region=f"epoch_{frame // 19}_observation_{i}",
                    real_rows=1,
                    padded_rows=1,
                    captured=True,
                )
        if model == "iris_async":
            for signal in ("frame_codes", "frame_reward_class", "frame_ending_class"):
                stamp += 1
                worker["events"].append(
                    {
                        "event": "stream_arrival_observed",
                        "t_ns": stamp,
                        "request_id": "wire",
                        "frame": frame,
                        "signal": signal,
                    }
                )
            stamp += 1
            worker["events"].append(
                {"event": "decoder_ready_observed", "t_ns": stamp, "request_id": "wire", "frame": frame}
            )
        execute("image_decoder", frame)
        add("output_registered", "image_decoder", frame)
        stamp += 1
        frontend["events"].append(
            {"event": "api_body_yield", "t_ns": stamp, "request_id": "wire", "index": frame, "modality": "video_frame"}
        )
    return worker, frontend


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("h", [1, 20])
def test_real_work_counts_and_frame_correlation(model, h):
    w, f = events(model, h)
    report = analyze_events(w, f, client(h), model)
    assert report["passed"], report["issues"]
    assert report["logical_counts"]["world_model"] == (h if model == "iris_frame" else 17 * h + (h + 18) // 19)
    assert len(report["timeline"]) == h
    assert report["timeline"][-1]["decoder_batch_id"]
    if model == "iris_split":
        assert report["timeline"][0]["producer_batch_id"].startswith("world_heads-")


@pytest.mark.parametrize("damage", ["missing_row", "missing_replay", "missing_frontend", "dropped", "observer_error"])
def test_partial_observation_cannot_pass(damage):
    w, f = events("iris")
    if damage == "missing_row":
        w["events"] = [r for r in w["events"] if not (r["event"] == "engine_begin" and r["node"] == "image_encoder")]
    if damage == "missing_replay":
        w["events"] = [r for r in w["events"] if r["event"] != "whole_replay"]
    if damage == "missing_frontend":
        f["events"] = []
    if damage == "dropped":
        w["dropped"] = 1
    if damage == "observer_error":
        w["errors"] = ["metadata failed"]
    assert not analyze_events(w, f, client(), "iris")["passed"]


def state():
    def entries(keys):
        return [{"key": list(key), "passed": True} for key in keys]

    s = {"concurrency": [1, 4], "baseline_rounds": 5, "phase_rounds": 3, "trace_rounds": 2}
    pairs = [(m, c) for m in MODELS for c in (1, 4)]
    return {
        "settings": s,
        "shutdowns": [{"graceful": True}],
        "plain_correctness": True,
        "prior_evidence": True,
        "collector_smoke": True,
        "gpu_qualification": True,
        "nsys_pilot": True,
        "overhead_assessed": True,
        "figures_generated": True,
        "correctness": entries((p, m) for p in ("pre", "post") for m in MODELS),
        **{
            stage: entries((r, m, c) for r in range(rounds) for m, c in pairs if stage != "node" or c == 1)
            for stage, rounds in [("baseline", 5), ("phases", 3), ("graph", 2), ("node", 2)]
        },
    }


@pytest.mark.parametrize("stage", ["correctness", "baseline", "phases", "graph", "node"])
@pytest.mark.parametrize("damage", ["missing", "failed", "duplicate"])
def test_completion_requires_all_fresh_boot_repetitions(stage, damage):
    s = state()
    assert all(checklist(s).values())
    if damage == "missing":
        s[stage].pop()
    elif damage == "failed":
        s[stage][0]["passed"] = False
    else:
        s[stage][-1] = s[stage][0]
    assert not all(checklist(s).values())


def test_plain_control_pilot_and_clean_shutdown_are_required():
    for flag in ("plain_correctness", "gpu_qualification", "nsys_pilot", "overhead_assessed"):
        assert not all(checklist(state() | {flag: False}).values())
    assert not all(checklist(state() | {"shutdowns": [{"graceful": False}]}).values())
    bad = client()
    bad["trials"][0]["counts"]["video_frame"] = 0
    assert not valid_client(bad)


def test_observer_calls_original_once_and_keeps_context_even_on_error(monkeypatch):
    class Target:
        def action(self, x):
            seen.append(("original", x, recorder.local.meta))
            return x + 2

    recorder = SimpleNamespace(active=True, errors=[], local=threading.local())
    recorder.local.meta = "outer"
    monkeypatch.setattr(probe, "_recorder", recorder)
    seen = []
    probe._wrap(Target, "action", lambda *_: "inner", lambda *_: (_ for _ in ()).throw(ValueError("probe")), True)
    assert Target().action(3) == 5
    assert seen == [("original", 3, "inner")]
    assert recorder.local.meta == "outer" and "ValueError" in recorder.errors[0]
    recorder.active = False
    assert Target().action(4) == 6
    assert len(seen) == 2


def test_metadata_uses_host_snapshot_and_wire_identity(monkeypatch):
    monkeypatch.setenv("IRIS_PROFILE_MODEL", "iris")
    info = SimpleNamespace(request_id="wire", dynamic_loop_iter_counts={"rollout_loop": 20})
    snap = SimpleNamespace(dynamic_loop_iter_counts={"rollout_loop": 19, "token_loop": 0}, stream_chunks={})
    batch = SimpleNamespace(
        node_name="world_model",
        request_ids=[7],
        per_request_info={7: info},
        per_request_input_metadata={7: snap},
        step_context=SimpleNamespace(graph_walk="imagine"),
    )
    result = probe.metadata(batch)
    assert result["request_ids"] == ["wire"] and result["frames"] == [19]
    assert result["kinds"] == ["prime"] and result["spans"] == [16] and result["epochs"] == [1]
    batch.node_name = "image_decoder"
    snap.stream_chunks = {"frame_codes": SimpleNamespace(start_offset=4)}
    assert probe.metadata(batch)["frames"] == [4]


def test_control_is_bounded_private_and_rejects_bad_sequences(tmp_path):
    recorder = Recorder(tmp_path, limit=2)
    with pytest.raises(RuntimeError, match="No profiling cohort"):
        command(recorder.socket_path, {"action": "stop"})
    with pytest.raises(RuntimeError, match="Invalid profiling token"):
        command(recorder.socket_path, {"action": "start", "token": "../escape"})
    assert recorder.socket_path.stat().st_mode & 0o777 == 0o600
    command(recorder.socket_path, {"action": "start", "token": "bounded"})
    for _ in range(3):
        recorder.record("test")
    status = command(recorder.socket_path, {"action": "stop"})
    doc = json.loads(Path(status["path"]).read_text())
    assert status["events"] == 2 and doc["dropped"] == 1
    assert doc["ended"]["mono_ns"] >= doc["started"]["mono_ns"]
    assert doc["ended"]["cpu_ns"] >= doc["started"]["cpu_ns"]
    command(recorder.socket_path, {"action": "start", "token": "reset"})
    assert recorder.ready == {} and recorder.errors == []
    command(recorder.socket_path, {"action": "stop"})


def test_phase_windows_are_clipped_by_both_flush_boundaries_and_counts_survive(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    p = tmp_path / "phases.log"
    p.write_text(
        "\n".join(
            f"2026-12-06 00:00:0{i} INFO Worker worker_0 phase-timing iter={i * 50} bs=4.00: "
            "worker.schedule.cpu: p50=1.00ms p95=2.00ms mean=1.25ms n=50 | "
            "rows.imagine#: p50=4.00 p95=4.00 mean=4.00 n=50"
            for i in range(4)
        )
    )
    start = 1796515200  # UTC 2026-12-06
    # Derive clock from parser so this check remains about clipping, not a date constant.
    from benchmark.worker_phases.phases import parse_line

    start = parse_line(p.read_text().splitlines()[0]).ts
    doc = summarize(p, start + 0.5, start + 3.1)
    assert doc["records"] == 2
    assert doc["count_fields"]["rows.imagine#"]["sum_estimate"] == 400
    assert doc["phases"]["worker.schedule.cpu"]["mean_ms"] == 1.25


def make_sqlite(path, wrong_pid=False, no_gpu=False, no_anchor=False):
    pid = (999 if wrong_pid else 42) << 24
    with sqlite3.connect(path) as c:
        c.executescript("""CREATE TABLE StringIds(id INTEGER,value TEXT);
        CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,
        nameId INTEGER,correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,
        correlationId INTEGER,graphNodeId INTEGER,demangledName INTEGER);
        """)
        c.executemany("INSERT INTO StringIds VALUES(?,?)", [(1, "cudaGraphLaunch"), (2, "my_kernel")])
        if not no_anchor:
            c.executemany(
                "INSERT INTO NVTX_EVENTS VALUES(?,?,?,?)",
                [
                    (100, None, pid, "IRIS_SYNC:cohort:1100"),
                    (300, None, pid, "IRIS_SYNC:cohort:1300"),
                    (120, 180, pid, "IRIS_BATCH:batch"),
                ],
            )
        c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(125,140,?,1,17)", [pid])
        if not no_gpu:
            c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(150,200,?,17,4,2)", [pid])


@pytest.mark.parametrize("damage", ["wrong_pid", "no_gpu", "no_anchor"])
def test_nsight_pilot_rejects_client_only_or_empty_traces(tmp_path, damage):
    path = tmp_path / "trace.sqlite"
    make_sqlite(path, **{damage: True})
    assert not analyze_sqlite(path, 42, "node")["passed"]


def test_nsight_joins_launch_correlations_and_merges_gpu_intervals(tmp_path):
    path = tmp_path / "trace.sqlite"
    make_sqlite(path)
    result = analyze_sqlite(path, 42, "node")
    assert result["passed"], result["issues"]
    assert result["gpu_by_batch"]["batch"]["start_ns"] == 1150
    assert result["observed_kernel_active_fraction"] == 0.25
    assert interval_union([(1, 4), (3, 6), (8, 12)], 2, 10) == 6
    assert joined_timeline({"timeline": [{"producer_batch_id": "batch"}]}, result)[0]["producer_gpu_end"] == 1200


def test_profiler_overhead_requires_matching_short_controls():
    s = state()
    control = {"requested": 40, "horizon": 20, "concurrency": 1, "frames_per_s": 40, "median_first_frame_ms": 50}
    short = control | {"requested": 4}
    s["baseline"] = [
        {"key": [0, "iris", 1], "passed": True, "client": control, "short_control": {"passed": True, "client": short}}
    ]
    s["phases"] = []
    s["node"] = []
    s["graph"] = [{"key": [0, "iris", 1], "passed": True, "client": short | {"frames_per_s": 20}}]
    rows = matched_overhead(s)
    assert len(rows) == 1 and rows[0]["throughput_change_percent"] == -50
    assert not rows[0]["within_5_percent_target"]
    s["baseline"][0]["short_control"]["client"] = control
    assert not matched_overhead(s)


def test_empty_report_is_incomplete_and_can_be_read(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmark.iris_profiling.report import generate

    s = state() | {k: [] for k in ("baseline", "phases", "graph", "node")}
    generate(tmp_path, s)
    assert not s["overhead_assessed"] and not s["figures_generated"]
    assert "INCOMPLETE" in (tmp_path / "report.html").read_text()


def test_prior_evidence_is_audited_and_does_not_claim_new_profiles():
    data = json.loads((ROOT / "docs/design/iris-evaluation-t4-20261205.json").read_text())
    assert data["archive_crc_verified"] and data["stage_matrix_verified"]
    assert data["concurrent_arrays"]["channels_over_tolerance"] == 0
    assert data["concurrent_arrays"]["rewards_and_endings_exact"]
    assert set(data["prior_phase_windows_by_model"]) == set(MODELS)
    assert all(v["count_fields"] for v in data["prior_phase_windows_by_model"].values())


def test_selected_speculation_can_be_declined_before_execution(monkeypatch):
    monkeypatch.setenv("IRIS_PROFILE_MODEL", "iris")
    snap = SimpleNamespace(dynamic_loop_iter_counts={"rollout_loop": 1, "token_loop": 17}, stream_chunks={})
    batch = SimpleNamespace(
        node_name="world_model",
        request_ids=[7],
        per_request_info={7: SimpleNamespace(request_id="wire")},
        per_request_input_metadata={7: snap},
        step_context=SimpleNamespace(graph_walk="imagine"),
    )
    assert probe.metadata(batch)["kinds"] == ["past_schedule"]
    assert probe.metadata(batch)["spans"] == [0]


def test_report_renders_correlated_figures_from_synthetic_evidence(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmark.iris_profiling.report import generate

    s = state() | {k: [] for k in ("baseline", "phases", "graph", "node")}
    for model in MODELS:
        w, f = events(model)
        analysis = analyze_events(w, f, client(), model)
        path = tmp_path / (model + "-cpu.json")
        path.write_text(json.dumps(analysis))
        gpu = {
            "gpu_by_batch": {
                b["batch_id"]: {
                    "start_ns": b["engine_begin"],
                    "end_ns": b["gpu_done_observed"],
                    "activities": 1,
                    "intervals_ns": [[b["engine_begin"], b["gpu_done_observed"]]],
                }
                for b in analysis["executions"]
            },
            "top_kernels": [],
            "passed": True,
        }
        report = tmp_path / (model + ".nsys-rep")
        report.with_suffix(".analysis.json").write_text(json.dumps(gpu))
        result = {
            "key": [0, model, 1],
            "passed": True,
            "worker_cpu_ms_per_frame": 0.1,
            "client": {"frames_per_s": 4, "median_first_frame_ms": 10},
            "events_analysis": str(path),
            "nsight_report": str(report),
        }
        s["baseline"].append(result | {"nsight_report": None})
        s["node"].append(result)
    generate(tmp_path, s)
    assert not s["overhead_assessed"]
    assert (tmp_path / "figures/cpu_gpu_execution_excerpts.png").stat().st_size > 1000
    assert (tmp_path / "execution_timeline.csv").exists()
    assert "INCOMPLETE" in (tmp_path / "report.html").read_text()


def test_stream_frame_identity_follows_registration_not_transport_arrival_order():
    from collections import deque

    buffer = SimpleNamespace(_num_buffer_writes=3, _tensor_ids_in_order=deque([(101, None), (102, None)]))
    assert probe.arrival_offset(buffer, 102) == 4
    assert probe.arrival_offset(buffer, 101) == 3
    with pytest.raises(ValueError, match="registered ordinal"):
        probe.arrival_offset(buffer, 103)


@pytest.mark.parametrize("argv", [[], ["--help"], ["--source-hash"]])
def test_frontend_build_probes_do_not_turn_into_serving_launches(tmp_path, monkeypatch, argv):
    import subprocess
    import sys

    binary = tmp_path / "mstar-server-profile"
    marker = tmp_path / "unexpected-server"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f'if "--profile-events-dir" in sys.argv: pathlib.Path({str(marker)!r}).touch()\n'
        'print("built from sources 0000000000000000 0000000000000000")\n'
        "sys.exit(2 if len(sys.argv) == 1 else 0)\n"
    )
    binary.chmod(0o755)
    original = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", probe.profiled_frontend_launcher(original, str(tmp_path), "events"))
    result = subprocess.run([str(binary), *argv], check=False, capture_output=True, text=True, timeout=10)
    assert result.returncode == (0 if argv else 2)
    assert "built from sources" in result.stdout
    assert not marker.exists()


def test_real_frontend_launch_adds_control_flag_once_and_preserves_plain_launches():
    seen = []

    def popen(argv, **kw):
        seen.append((argv, kw))
        return "process"

    args = ["/tmp/mstar-server-profile", "iris", "8600", "/tmp/bridge", "/tmp/uploads"]
    launch = probe.profiled_frontend_launcher(popen, "/tmp/boot", "events")
    assert launch(args, cwd="/tmp") == "process"
    assert seen[-1] == (args + ["--profile-events-dir", "/tmp/boot"], {"cwd": "/tmp"})
    assert args == ["/tmp/mstar-server-profile", "iris", "8600", "/tmp/bridge", "/tmp/uploads"]
    launch(seen[-1][0])
    assert seen[-1][0].count("--profile-events-dir") == 1
    assert probe.profiled_frontend_launcher(popen, "/tmp/boot", "identity") is popen


def test_colab_inline_backend_does_not_break_the_isolated_report_process(tmp_path):
    pytest.importorskip("matplotlib")
    import os
    import subprocess
    import sys

    evidence = state() | {k: [] for k in ("baseline", "phases", "graph", "node")}
    state_path = tmp_path / "summary.json"
    state_path.write_text(json.dumps(evidence))
    program = (
        "import json,sys;from pathlib import Path;from benchmark.iris_profiling.report import generate;"
        'p=Path(sys.argv[1]);generate(p,json.loads((p/"summary.json").read_text()))'
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        env={**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "INCOMPLETE" in (tmp_path / "report.html").read_text()


def test_runner_manifest_includes_nested_correctness_manifests(tmp_path):
    from benchmark.iris_profiling import runner

    pytest.importorskip("matplotlib")
    s = state() | {k: [] for k in ("baseline", "phases", "graph", "node")}
    study = runner.Study.__new__(runner.Study)
    study.out, study.state_path, study.state = tmp_path, tmp_path / "summary.json", s
    case = tmp_path / "correctness/case"
    case.mkdir(parents=True)
    (case / "manifest.json").write_text('{"passed": false}')
    study.finalize()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert "correctness/case/manifest.json" in {r["path"] for r in manifest}


@pytest.mark.parametrize("stage", ["pre", "post"])
def test_failed_correctness_stage_returns_nonzero_and_post_requires_pre(tmp_path, monkeypatch, stage):
    import sys

    from benchmark.iris_profiling import runner

    evidence = state()
    evidence["correctness"] = []
    evidence["errors"] = {}
    visited = []

    class FailedStudy:
        state = evidence

        def __init__(self, _path):
            pass

        def correctness(self, phase):
            visited.append(phase)

        def done(self, _stage, key):
            return False

        def save(self):
            self.state["checklist"] = checklist(self.state)

    monkeypatch.setattr(runner, "Study", FailedStudy)
    monkeypatch.setattr(sys, "argv", ["runner", "--settings", str(tmp_path / "settings.json"), "--stage", stage])
    assert runner.main() == 1
    assert visited == (["pre"] if stage == "pre" else [])


def test_graph_tracing_keeps_captured_graphs_alongside_visible_eager_kernels(tmp_path):
    path = tmp_path / "mixed.sqlite"
    make_sqlite(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
            "(start INTEGER,end INTEGER,globalPid INTEGER,correlationId INTEGER)"
        )
        connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(190,260,?,17)", [42 << 24])
    graph = analyze_sqlite(path, 42, "graph")
    assert graph["passed"]
    assert graph["gpu_by_batch"]["batch"]["activities"] == 2
    assert graph["gpu_by_batch"]["batch"]["end_ns"] == 1260
    assert graph["graph_elapsed_union_fraction"] == 0.35
    node = analyze_sqlite(path, 42, "node")
    assert node["gpu_by_batch"]["batch"]["activities"] == 1
    assert node["gpu_by_batch"]["batch"]["end_ns"] == 1200
    assert node["observed_kernel_active_fraction"] == 0.25


def test_failed_collector_smoke_blocks_the_longer_gpu_qualification(tmp_path, monkeypatch):
    import sys

    from benchmark.iris_profiling import runner

    evidence = state() | {"collector_smoke": False, "errors": {}}

    class FailedSmoke:
        state = evidence

        def __init__(self, _path):
            pass

        def qualification(self):
            raise AssertionError("GPU qualification must not start")

        def save(self):
            self.state["checklist"] = checklist(self.state)

    monkeypatch.setattr(runner, "Study", FailedSmoke)
    monkeypatch.setattr(
        sys, "argv", ["runner", "--settings", str(tmp_path / "settings.json"), "--stage", "qualification"]
    )
    assert runner.main() == 1
    assert "Collector/shutdown smoke did not pass" in evidence["errors"]["qualification"]


@pytest.mark.parametrize("observer_errors", [[], ["metadata observer failed"]])
def test_successful_array_checks_are_retained_when_shutdown_fails(tmp_path, monkeypatch, observer_errors):
    import contextlib

    from benchmark.iris_profiling import runner
    from scripts.iris import concurrent_outputs

    study = runner.Study.__new__(runner.Study)
    study.out = tmp_path
    study.s = {"concurrency": [1, 4], "correctness_requests": 20, "image": str(tmp_path / "input.png"), "port": 8600}
    study.state = {"correctness": [], "plain_references": {f"h{h}-c{c}": "unused" for h in (1, 19, 20) for c in (1, 4)}}
    study.save = lambda: None
    study.reference_control = lambda: None
    study.identities = lambda *a, **kw: [{"socket": "fake"}]
    monkeypatch.setattr(runner, "MODELS", ("iris",))
    monkeypatch.setattr(runner, "command", lambda *a, **kw: {})
    event_path = tmp_path / "events.json"
    event_path.write_text('{"events": []}')
    monkeypatch.setattr(
        runner, "stop_recorder", lambda *_: {"path": str(event_path), "dropped": 0, "errors": observer_errors}
    )
    monkeypatch.setattr(concurrent_outputs, "capture_run", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(concurrent_outputs, "compare_runs", lambda *a, **kw: {"passed": True})

    @contextlib.contextmanager
    def server(*a, **kw):
        yield tmp_path
        raise RuntimeError("Unclean server shutdown")

    study.server = server
    study.correctness("pre")
    result = study.state["correctness"][0]
    assert result["numerical_passed"] is True
    assert result["passed"] is False
    assert not study.done("correctness", ("pre", "iris"))
    assert "Unclean server shutdown" in result["error"]


def test_bridge_records_exact_submission_bindings_without_changing_submission_behavior(tmp_path):
    class Bridge:
        def __init__(self, _server, _directory):
            self._keys = {}
            self.called = []

        def _submit(self, msg):
            self.called.append(msg)
            if not msg.get("refused"):
                self._keys[msg["sub"]] = msg["engine_key"]
            return "original-result"

    probe.instrument_bridge(Bridge, str(tmp_path))
    bridge = Bridge(None, "unused")
    r = bridge._iris_profile_recorder
    assert r.role == "bridge"
    # The control socket arms collection before any HTTP request is submitted.
    command(r.socket_path, {"action": "start", "token": "mapping"})
    accepted = {"rid": "client.7", "sub": 11, "engine_key": "client.7#42"}
    refused = {"rid": "client.7", "sub": 12, "refused": True}
    assert bridge._submit(accepted) == "original-result"
    assert bridge._submit(refused) == "original-result"
    stopped = command(r.socket_path, {"action": "stop"})
    doc = json.loads(Path(stopped["path"]).read_text())
    assert bridge.called == [accepted, refused]
    assert not doc["errors"] and not doc["dropped"] and len(doc["events"]) == 1
    event = doc["events"][0]
    assert event["event"] == "submission_bound"
    assert event["request_id"] == "client.7" and event["submission_key"] == "client.7#42"
    # Inactive collection doesn't add events or alter the original call.
    assert bridge._submit(accepted) == "original-result"
    assert len(r.events) == 1


def test_submission_mapping_preserves_generations_and_does_not_mutate_raw_events():
    from copy import deepcopy

    w, f = events("iris")
    c = client()
    c["trials"][0]["request_id"] = "client.7"
    for event in f["events"]:
        event["request_id"] = "client.7"
    for event in w["events"]:
        event["request_ids"] = ["client.7#42"]
    original = deepcopy(w)
    bindings = {"events": [{"event": "submission_bound", "request_id": "client.7", "submission_key": "client.7#42"}]}
    assert not analyze_events(w, f, c, "iris")["passed"]  # The original bug discarded every engine row.
    result = analyze_events(w, f, c, "iris", bindings=bindings)
    assert result["passed"], result["issues"]
    assert result["submission_keys_by_client_id"] == {"client.7": "client.7#42"}
    assert result["logical_counts"] == {"image_encoder": 1, "world_model": 18, "image_decoder": 1}
    assert w == original


@pytest.mark.parametrize("damage", ["missing", "ambiguous_client", "ambiguous_key", "dropped", "old_generation"])
def test_bad_submission_bindings_cannot_silently_merge_requests(damage):
    from copy import deepcopy

    w, f = events("iris")
    c = client()
    # Old and current generations must not be merged when a client ID is reused.
    c["trials"][0]["request_id"] = "wire"
    for event in f["events"]:
        event["request_id"] = "wire"
    for event in w["events"]:
        event["request_ids"] = ["wire#5"]
    pair = {"event": "submission_bound", "request_id": "wire", "submission_key": "wire#5"}
    bindings = {"events": [pair]}
    if damage == "missing":
        bindings["events"] = []
    elif damage == "ambiguous_client":
        bindings["events"].append(pair | {"submission_key": "wire#6"})
    elif damage == "ambiguous_key":
        # Both clients are in the measured cohort; neither can share an engine key.
        c["trials"].append(c["trials"][0] | {"index": 1, "request_id": "other"})
        c.update(requested=2, completed=2, frames=2)
        bindings["events"].append(pair | {"request_id": "other"})
    elif damage == "dropped":
        bindings["dropped"] = 1
    else:
        old = deepcopy(w["events"][1])
        old.update(event="engine_begin", request_ids=["wire#4"], batch_id="old-generation")
        w["events"].append(old)
    result = analyze_events(w, f, c, "iris", bindings=bindings)
    assert not result["passed"]
    if damage == "old_generation":
        assert result["logical_counts"]["image_encoder"] == 1  # Old submission was never merged.
        assert "Unbound engine submissions observed during the cohort" in result["issues"]


def test_binding_observer_wraps_the_real_bridge_submit_method(tmp_path):
    import asyncio

    from mstar.api_server.rust_frontend import RustFrontendBridge

    class API:
        def __init__(self):
            self.calls = []

        def submit_request(self, **kw):
            self.calls.append(kw)
            return kw["request_id"]

        def submission_key(self, rid):
            return rid + "#37"

        def iter_result_chunks(self, rid):
            return ("result", rid)

    class Bridge(RustFrontendBridge):
        def __init__(self, server, _directory):
            self.server, self._keys, self.relays = server, {}, []

        async def _relay(self, rid, sub, chunks):
            self.relays.append((rid, sub, chunks))

    probe.instrument_bridge(Bridge, str(tmp_path))
    api = API()
    bridge = Bridge(api, "unused")
    r = bridge._iris_profile_recorder
    command(r.socket_path, {"action": "start", "token": "real-bridge"})

    async def submit():
        bridge._submit({"rid": "actual-client", "sub": 3})
        await asyncio.sleep(0)

    asyncio.run(submit())
    result = command(r.socket_path, {"action": "stop"})
    document = json.loads(Path(result["path"]).read_text())
    assert len(api.calls) == 1 and api.calls[0]["request_id"] == "actual-client"
    assert bridge.relays == [("actual-client", 3, ("result", "actual-client"))]
    assert document["events"][0]["submission_key"] == "actual-client#37"
    assert not document["errors"] and not document["dropped"]


def test_uploaded_gpu_smoke_trace_has_complete_work_after_explicit_identity_join():
    document = json.loads((ROOT / "test/modular/fixtures/iris_profiling_smoke_20261207.json").read_text())
    worker, frontend, request = (document[k] for k in ("worker", "frontend", "client"))
    # Reproduces the uploaded failure, without a GPU or inventing engine events.
    original = analyze_events(worker, frontend, request, "iris")
    assert original["logical_counts"] == {} and not original["passed"]
    # This fixture's pair is explicitly reconstructed, not claimed as an event
    # collected by the new bridge observer. Its observation is tested separately.
    bindings = {"events": [{"event": "submission_bound", **document["derived_identity_pair"]}]}
    fixed = analyze_events(worker, frontend, request, "iris", bindings=bindings)
    assert fixed["passed"], fixed["issues"]
    assert fixed["logical_counts"] == {"image_encoder": 1, "world_model": 18, "image_decoder": 1}
    assert fixed["whole_replay_batches"] == 20 and len(fixed["timeline"]) == 1


def test_instrumented_startup_requires_the_bridge_mapping_recorder(tmp_path):
    from benchmark.iris_profiling.runner import Study

    study = Study.__new__(Study)
    for role in ("worker", "frontend"):
        (tmp_path / f"{role}-1.json").write_text(json.dumps({"role": role}))
    with pytest.raises(RuntimeError, match="bridge recorder"):
        study.identities(tmp_path, frontend=True)
    (tmp_path / "bridge-2.json").write_text('{"role": "bridge"}')
    assert {r["role"] for r in study.identities(tmp_path, frontend=True)} == {"worker", "frontend", "bridge"}


def test_real_trace_cohort_uses_the_bridge_bindings_in_its_verdict(tmp_path, monkeypatch):
    from benchmark.iris_profiling import runner
    from scripts.iris import server_checks

    fixture = json.loads((ROOT / "test/modular/fixtures/iris_profiling_smoke_20261207.json").read_text())
    boot = tmp_path / "boot"
    boot.mkdir()
    identities = [{"role": role, "socket": role} for role in ("worker", "frontend", "bridge")]
    stops = {}
    for role in ("worker", "frontend", "bridge"):
        document = fixture.get(role) or {"events": [{"event": "submission_bound", **fixture["derived_identity_pair"]}]}
        path = boot / f"smoke-{role}-1-events.json"
        path.write_text(json.dumps(document))
        stops[role] = {"path": str(path), "dropped": 0, "errors": []}
    study = runner.Study.__new__(runner.Study)
    image = tmp_path / "image.png"
    image.write_bytes(b"client input stub")
    study.s = {"port": 8600, "image": str(image)}
    study.identities = lambda *a, **kw: identities
    monkeypatch.setattr(server_checks, "wait_idle", lambda *_: None)
    monkeypatch.setattr(runner, "command", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(runner, "stop_recorder", lambda i: stops[i["role"]])
    monkeypatch.setattr(runner, "measure", lambda *a, **kw: fixture["client"])
    result = study.cohort(boot, "iris", 1, 1, "smoke", horizon=1)
    assert result["passed"], result.get("event_issues")
    analysis = json.loads(Path(result["events_analysis"]).read_text())
    assert analysis["submission_keys_by_client_id"] == {
        fixture["derived_identity_pair"]["request_id"]: fixture["derived_identity_pair"]["submission_key"]
    }
    assert analysis["logical_counts"]["world_model"] == 18
