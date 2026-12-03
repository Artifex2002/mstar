"""Benchmark evidence must cover every arm and request, across fresh server runs."""

import ast
import contextlib
import datetime
import json
import math
import sys
import types
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("iris", "iris_split", "iris_async", "iris_frame")
SETTINGS = {"repeats": 2, "horizons": [1, 19, 20], "concurrency": [1, 2, 4],
            "requests": 20, "warmup_waves": 5, "seed": 900}
COMMIT = "c02fa41b250d01f85e5aa4857c7d3a6d450a6e42"


def notebook_tree():
    notebook = json.loads((ROOT / "notebooks/iris_fourway_benchmark_colab.ipynb").read_text())
    return ast.parse("\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"))


def functions(*names, **namespace):
    nodes = [node for node in notebook_tree().body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "iris-benchmark-functions", "exec"), namespace)
    return namespace


def document(horizon=19):
    return {
        "label": "iris_async", "client_commit": COMMIT, "image_sha256": "image-sha",
        "horizon": horizon, "seed": 900, "warmup_waves": 5,
        "rows": [{"concurrency": concurrency, "failed": 0, "completed": 20, "requested": 20,
                  "wall_s": 10.0, "frames_per_s": 2.0 * horizon,
                  "median_request_ms": 100.0, "median_first_frame_ms": 10.0,
                  "trials": [{"index": i, "seed": 900 + i, "total_s": 0.1, "first_frame_s": 0.01,
                              "counts": dict.fromkeys(("video_frame", "scalar", "tensor"), horizon),
                              "frame_gaps_s": [0.001] * (horizon - 1)} for i in range(20)]}
                 for concurrency in (1, 2, 4)],
    }


def test_rounds_balance_graph_order_and_restart_every_arm():
    order = functions("round_order")["round_order"]
    for repeat in range(4):
        assert set(order(ARMS, repeat)) == set(ARMS)
        assert len(order(ARMS, repeat)) == 4
    for repeat in (0, 2):
        assert order(ARMS, repeat) == tuple(reversed(order(ARMS, repeat + 1)))


@pytest.mark.parametrize("fault", ["none", "missing_row", "missing_trial", "duplicate_trial", "failed",
                                   "wrong_count", "wrong_seed", "missing_gap", "nan_rate", "wrong_commit",
                                   "wrong_image", "wrong_horizon", "wrong_label", "wrong_warmup"])
def test_result_validator_checks_raw_trials_and_matched_workload(fault):
    valid = functions("valid_result", math=math)["valid_result"]
    data = document()
    row = data["rows"][0]
    if fault == "missing_row":
        data["rows"].pop()
    elif fault == "missing_trial":
        row["trials"].pop()
    elif fault == "duplicate_trial":
        row["trials"][1]["index"] = 0
    elif fault == "failed":
        row["failed"] = 1
    elif fault == "wrong_count":
        row["trials"][0]["counts"]["video_frame"] = 18
    elif fault == "wrong_seed":
        row["trials"][0]["seed"] = 1
    elif fault == "missing_gap":
        row["trials"][0]["frame_gaps_s"].pop()
    elif fault == "nan_rate":
        row["frames_per_s"] = float("nan")
    elif fault == "wrong_commit":
        data["client_commit"] = "old"
    elif fault == "wrong_image":
        data["image_sha256"] = "different"
    elif fault == "wrong_horizon":
        data["horizon"] = 20
    elif fault == "wrong_label":
        data["label"] = "iris"
    elif fault == "wrong_warmup":
        data["warmup_waves"] = 1
    assert valid(data, "iris_async", 19, SETTINGS, COMMIT, "image-sha") == (fault == "none")


def test_complete_comparison_requires_all_workloads_restarts_controls_and_clean_shutdowns():
    complete = functions("comparison_complete")["comparison_complete"]
    state = {"models": list(ARMS), "settings": SETTINGS, "gpu_preflight": True, "configs_matched": True,
             "baseline_reference": True, "serving_controls": dict.fromkeys(ARMS, True),
             "shutdowns": [{"graceful": True}],
             "benchmarks": [{"repeat": repeat, "model": model, "horizon": horizon, "valid": True}
                            for repeat in range(2) for model in ARMS for horizon in (1, 19, 20)]}
    assert complete(state)
    for mutation in ("missing", "duplicate", "failed", "bad_control", "bad_stop", "missing_stop", "one_restart"):
        changed = deepcopy(state)
        if mutation == "missing":
            changed["benchmarks"].pop()
        elif mutation == "duplicate":
            changed["benchmarks"][-1] = changed["benchmarks"][0]
        elif mutation == "failed":
            changed["benchmarks"][0]["valid"] = False
        elif mutation == "bad_control":
            changed["serving_controls"]["iris_async"] = False
        elif mutation == "bad_stop":
            changed["shutdowns"][0]["graceful"] = False
        elif mutation == "missing_stop":
            changed["shutdowns"] = []
        elif mutation == "one_restart":
            changed["settings"]["repeats"] = 1
        assert not complete(changed), mutation


@pytest.mark.parametrize("fail_body,escalation", [(False, False), (True, False), (False, True)])
def test_server_stops_after_body_failure_and_refuses_reuse_after_escalation(tmp_path, fail_body, escalation):
    reports = tmp_path / "reports"
    reports.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    calls = []
    pid_file = state_dir / "iris-fourway-probe-run.pid"

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if "start" in args:
            pid_file.write_text("123")
        if "stop" in args:
            (reports / "probe-stop.log").write_text("ignored SIGINT" if escalation else "stopped")
            pid_file.unlink()
        return 0

    state = {"shutdowns": []}
    ns = functions("server", contextlib=contextlib, Path=Path, GPU_CLEAN=True,
                   TASK_ROOT=tmp_path, REPORTS=reports, RUN_ID="run", REPO=tmp_path,
                   ENV={"SERVER_STATE_DIR": str(state_dir)}, PORT=8300, PYTHON="python",
                   CONFIGS={"iris": "iris.yaml"}, SERVER_HELPER="server.sh", SERVER_BIN="mstar-server",
                   PHASE_PERIOD=20, STATE=state, run=run, save_state=lambda: None)
    server = ns["server"]
    if fail_body or escalation:
        with pytest.raises(RuntimeError):
            with server("iris", "probe"):
                if fail_body:
                    raise RuntimeError("client failed")
    else:
        with server("iris", "probe"):
            pass
    assert "stop" in calls[-1][0]
    start = next(kwargs for args, kwargs in calls if "start" in args)
    assert start["overrides"]["MSTAR_PHASE_TIMING"] == "0"
    assert state["shutdowns"][0]["graceful"] == (not escalation)
    if escalation:
        with pytest.raises(RuntimeError, match="prior server"):
            with server("iris", "next"):
                pytest.fail("A dirty GPU must not run the next arm")


def test_embedded_programs_parse_and_phase_windows_exclude_warmup(tmp_path):
    assignments = {node.targets[0].id: node.value for node in notebook_tree().body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)}
    for name, value in assignments.items():
        if name.endswith("_code"):
            ast.parse(ast.literal_eval(value))
    workload = tmp_path / "workload.json"
    workload.write_text(json.dumps({"started": 100, "ended": 104, "instrumented": True, "result": {"failed": 0}}))
    log = tmp_path / "server.log"
    log.write_text("\n".join(
        f"{datetime.datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S} INFO Worker worker_0 phase-timing "
        f"iter={i * 20} bs=4.00: iter_total: p50=1.00ms p95=2.00ms mean=1.50ms n=20"
        for i, ts in enumerate((99, 101, 102, 103, 105), 1)
    ))
    table, output = tmp_path / "phases.txt", tmp_path / "phases.json"
    original = sys.argv
    try:
        sys.argv = ["parse", str(log), str(workload), str(table), str(output)]
        exec(compile(ast.literal_eval(assignments["parse_phase_code"]), "phase-parser", "exec"), {})
    finally:
        sys.argv = original
    data = json.loads(output.read_text())
    assert data["records"] == 2
    assert [r["iter"] for s in data["segments"] for r in s["records"]] == [60, 80]


def test_final_cell_downloads_partial_evidence_when_setup_failed(tmp_path, monkeypatch):
    """A failure before the benchmark helper definitions must still yield a ZIP."""
    import zipfile

    notebook = json.loads((ROOT / "notebooks/iris_fourway_benchmark_colab.ipynb").read_text())
    reports = tmp_path / "reports"
    reports.mkdir()
    state = {"settings": SETTINGS, "benchmarks": [], "worker_phases": dict.fromkeys(ARMS, False),
             "setup_error": "dependency installation failed"}
    downloads = []
    google = types.ModuleType("google")
    google.__path__ = []
    colab = types.ModuleType("google.colab")
    colab.files = types.SimpleNamespace(download=downloads.append)
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ns = {"STATE": state, "ARMS": ARMS, "RUN_PHASES": True, "REPORTS": reports,
          "TASK_ROOT": tmp_path, "RUN_ID": "partial", "zipfile": zipfile, "json": json,
          "save_state": lambda: (reports / "summary.json").write_text(json.dumps(state))}
    exec(compile("".join(notebook["cells"][-1]["source"]), "final-cell", "exec"), ns)
    assert len(downloads) == 1
    with zipfile.ZipFile(downloads[0]) as bundle:
        result = json.loads(bundle.read("summary.json"))
    assert result["all_checks_passed"] is False and result["performance_measured"] is False
    assert result["setup_error"] == state["setup_error"]
