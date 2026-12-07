"""Quick profiling budgets, honest completion, trace scope and partial export."""

import ast
import contextlib
import hashlib
import json
import signal
import sqlite3
import sys
import time
import types
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("requests")

from benchmark.iris_profiling.nsight import analyze_sqlite
from benchmark.iris_profiling.quick import MODELS, PROTOCOL, BudgetExpiredError, QuickStudy, completion
from benchmark.iris_profiling.runner import Study, read, write
from test.modular.test_iris_profiling import make_sqlite

ROOT = Path(__file__).resolve().parents[2]


def notebook():
    return json.loads((ROOT / "notebooks/iris_quick_profiling_colab.ipynb").read_text())


def settings(tmp_path):
    path = tmp_path / "settings.json"
    write(
        path,
        dict(
            repo=str(ROOT),
            output=str(tmp_path),
            protocol=PROTOCOL,
            requests=20,
            warmup_waves=5,
            work_deadline_monotonic=time.monotonic() + 600,
            last_boot_monotonic=time.monotonic() + 500,
        ),
    )
    return path


def test_cells_embedded_programs_and_budget_settings_parse():
    nb = notebook()
    assert nb["metadata"]["accelerator"] == "GPU"
    code = ""
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        source = "".join(cell["source"])
        code += source + "\n"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if any(isinstance(t, ast.Name) and t.id.endswith("_code") for t in node.targets):
                    ast.parse(node.value.value)
    assert "STARTED + 50 * 60" in code and "STARTED + 45 * 60" in code
    assert '"requests": 20' in code and '"startup_timeout": 240' in code
    assert '"--features"' not in code  # Only the plain frontend is built.
    assert "INSTALL_NSIGHT" not in code
    assert code.index("sampling_preflight_code,") < code.index('"develop",')
    pins = [
        n.value.value
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_COMMIT" for t in n.targets)
    ]
    assert len(pins) == 1 and len(pins[0]) == 40 and all(c in "0123456789abcdef" for c in pins[0])


def test_collection_matrix_pairs_arms_without_full_success(tmp_path, monkeypatch):
    study = QuickStudy(settings(tmp_path))
    boots, warmups = [], []

    @contextlib.contextmanager
    def server(model, label, **kw):
        boots.append((model, kw["phase_period"]))
        yield tmp_path

    monkeypatch.setattr(study, "server", server)
    monkeypatch.setattr(study, "warmup", warmups.append)
    monkeypatch.setattr(study, "spotcheck", lambda *a: None)
    monkeypatch.setattr(
        study,
        "cohort",
        lambda boot, model, cap, count, token: {
            "passed": True,
            "model": model,
            "concurrency": cap,
            "workload_unix": [0, 1],
            "requested": count,
        },
    )
    monkeypatch.setattr("benchmark.iris_profiling.quick.summarize", lambda *a: {"records": 3})
    study.collect()
    assert boots == [
        ("iris", 0),
        ("iris", 20),
        ("iris_frame", 20),
        ("iris_frame", 0),
        ("iris_split", 0),
        ("iris_split", 20),
        ("iris_async", 20),
        ("iris_async", 0),
    ]
    assert len(study.state["baseline"]) == 8 and len(study.state["phases"]) == 16
    assert all(r["requested"] == 20 for stage in ("baseline", "phases") for r in study.state[stage])
    assert set(warmups) == {1, 4}
    assert not read(study.state_path)["all_checks_passed"]


def test_complete_subset_still_does_not_claim_full_protocol(tmp_path):
    study = QuickStudy(settings(tmp_path))
    study.state.update(prior_runtime_unchanged=True, shutdowns=[{"graceful": True}] * 8)
    study.state["correctness"] = [{"key": [m, arm], "passed": True} for m in MODELS for arm in ("baseline", "phases")]
    study.state["baseline"] = [{"key": [m, 4, r], "passed": True} for m in MODELS for r in range(2)]
    study.state["phases"] = [{"key": [m, c, r], "passed": True} for m in MODELS for c in (1, 4) for r in range(2)]
    study.save()
    doc = read(study.state_path)
    assert doc["quick_core_complete"] and not doc["all_checks_passed"]
    study.state["phases"].pop()
    assert not completion(study.state)["worker_profiles"]
    study.state["shutdowns"][0] = {"graceful": False}
    assert not completion(study.state)["graceful_stops"]


def test_budget_declines_new_boot_and_disarms_before_cleanup(tmp_path, monkeypatch):
    study = QuickStudy(settings(tmp_path))
    calls = []
    monkeypatch.setattr(signal, "setitimer", lambda kind, seconds: calls.append(seconds))

    @contextlib.contextmanager
    def server(*a, **kw):
        try:
            yield tmp_path
        finally:
            assert calls[-1] == 0  # Even on a deadline exception, cleanup is not re-interrupted by the timer.

    monkeypatch.setattr(Study, "server", server)
    with pytest.raises(BudgetExpiredError), study.server("iris", "test"):
        raise BudgetExpiredError("deadline")
    assert calls[0] > 0 and calls[-1] == 0
    study.s["last_boot_monotonic"] = time.monotonic() - 1
    with pytest.raises(BudgetExpiredError), study.server("iris", "too-late"):
        pytest.fail("Should not start a server")


@pytest.mark.parametrize("damage", [None, "wrong_pid", "no_gpu", "no_anchor"])
def test_aggregate_trace_does_not_weaken_full_trace_contract(tmp_path, damage):
    path = tmp_path / "trace.sqlite"
    make_sqlite(path, **({damage: True} if damage else {}))
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM NVTX_EVENTS WHERE text LIKE 'IRIS_BATCH:%'")
    assert not analyze_sqlite(path, 42, "node")["passed"]
    quick = analyze_sqlite(path, 42, "node", require_batch_correlations=False)
    assert quick["passed"] is (damage is None)
    if damage is None:
        assert quick["correlated_batch_fraction"] is None and not quick["gpu_by_batch"]
        assert quick["kernel_activities"] == 1
        assert any("no request" in s for s in quick["limitations"])


def test_download_retains_partial_evidence_checksums_and_nested_manifest(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "setup.log").write_text("setup expired")
    (reports / "trace.sqlite").write_text("excluded")
    (reports / "spotchecks").mkdir()
    (reports / "spotchecks/manifest.json").write_text('{"passed":true}')
    downloads = []
    colab = types.ModuleType("google.colab")
    colab.files = types.SimpleNamespace(download=downloads.append)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ns = dict(
        REPORTS=reports,
        TASK_ROOT=tmp_path,
        RUN_ID="partial",
        STATE={"setup_complete": False},
        json=json,
        zipfile=zipfile,
        hashlib=hashlib,
    )
    exec(compile("".join(notebook()["cells"][-1]["source"]), "export", "exec"), ns)
    with zipfile.ZipFile(downloads[0]) as archive:
        doc = json.loads(archive.read("summary.json"))
        assert not doc["quick_core_complete"] and not doc["all_checks_passed"]
        manifest = json.loads(archive.read("manifest.json"))
        assert set(r["path"] for r in manifest) == set(archive.namelist()) - {"manifest.json"}
        assert "trace.sqlite" not in archive.namelist()
        assert all(hashlib.sha256(archive.read(r["path"])).hexdigest() == r["sha256"] for r in manifest)


def test_report_renders_completed_and_partial_points_without_zero_fill(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmark.iris_profiling.quick_report import render

    study = QuickStudy(settings(tmp_path))
    client = dict(
        frames_per_s=40,
        median_first_frame_ms=50,
        median_request_ms=500,
        trials=[dict(request_id="client-0", first_frame_s=0.05, frame_gaps_s=[0.02])],
    )
    row = dict(key=["iris", 4, 0], passed=True, model="iris", concurrency=4, client=client, worker_cpu_ms_per_frame=2)
    study.state["baseline"] = [row]
    study.state["phases"] = [row | {"client": client | {"frames_per_s": 36}}]
    study.save()
    render(tmp_path)
    assert "PARTIAL" in (tmp_path / "report.html").read_text()
    assert (tmp_path / "figures/client_and_cpu.pdf").stat().st_size > 100
    assert "-9.999" in (tmp_path / "profiler_effect.csv").read_text()
    assert len((tmp_path / "performance.csv").read_text().splitlines()) == 3


def test_expired_http_deadline_does_not_issue_request(monkeypatch):
    import requests

    from benchmark.iris_profiling.client import generate

    monkeypatch.setattr(requests, "post", lambda *a, **kw: pytest.fail("Expired request reached HTTP"))
    with pytest.raises(TimeoutError, match="deadline"):
        generate("http://unused", b"image", 20, 900, "request", deadline=time.monotonic() - 1)


def test_client_deadline_returns_without_waiting_for_queued_requests(monkeypatch):
    import threading

    from benchmark.iris_profiling import client

    release = threading.Event()
    started = threading.Event()

    def blocked(*a, **kw):
        started.set()
        release.wait(timeout=5)
        return {}

    monkeypatch.setattr(client, "generate", blocked)
    before = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            client.measure("http://unused", b"image", 20, 1, 20, 900, "test", deadline=before + 0.1)
        assert started.is_set()
        assert time.monotonic() - before < 1
    finally:
        release.set()


def test_quick_phase_and_trace_boots_keep_identity_only_observers(tmp_path, monkeypatch):
    study = QuickStudy(settings(tmp_path))
    study.s.update(
        cache_root=str(tmp_path / "cache"),
        plain_binary="plain-server",
        profile_binary="profile-server",
        port=8600,
        nsys="nsys",
        startup_timeout=240,
    )
    calls = []

    def run(args, log, **kw):
        calls.append((list(map(str, args)), kw))
        return 0

    monkeypatch.setattr(study, "run", run)
    monkeypatch.setattr(study, "identities", lambda *a, **kw: [])
    with study.server("iris", "phase-arm", phase_period=20):
        pass
    command, options = calls[0]
    assert options["env"]["MSTAR_PHASE_TIMING"] == "20"
    assert options["env"]["IRIS_PROFILE_MODE"] == "identity"
    assert command[-1] == "plain-server" and "240" in command
    calls.clear()
    with study.server("iris", "trace-arm", trace_mode="node", capture_ranges=1):
        pass
    command, options = calls[0]
    assert "--cuda-graph-trace=node" in command and "--enable-nvtx" in command
    assert options["env"]["MSTAR_PHASE_TIMING"] == "0"
    assert options["env"]["IRIS_PROFILE_MODE"] == "identity"


def test_configurations_match_and_prior_qualification_is_reused_explicitly(tmp_path):
    import subprocess

    study = QuickStudy(settings(tmp_path))
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"test-artifact")
    study.s.update(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        image=str(artifact),
        checkpoint=str(artifact),
        plain_binary=str(artifact),
    )
    study.configure()
    assert study.state["prior_runtime_unchanged"]
    assert (tmp_path / "prior-qualification.json").exists()
    assert all((tmp_path / (m + ".yaml")).exists() for m in MODELS)
    assert not study.state["quick_core_complete"]
