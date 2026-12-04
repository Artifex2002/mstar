"""Evaluation stage gates must not accept skipped models or incomplete work."""

import ast
import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def tree():
    nb = json.loads((ROOT / "notebooks/iris_evaluation_colab.ipynb").read_text())
    return ast.parse("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"))


def test_embedded_programs_are_valid_python_and_workload_excludes_reconstruction():
    for node in tree().body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id.endswith("_code"):
                ast.parse(ast.literal_eval(node.value))
    nb = json.loads((ROOT / "notebooks/iris_evaluation_colab.ipynb").read_text())
    assert nb["metadata"]["accelerator"] == "GPU"
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert c["execution_count"] is None and c["outputs"] == []


def test_every_stage_requires_full_matrix_and_its_numerical_controls():
    names = ("matrix_complete", "evaluation_checklist")
    nodes = [n for n in tree().body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "evaluation-gates", "exec"), ns)
    models = ["iris", "iris_split", "iris_async", "iris_frame"]

    def entries(keys):
        return [{"key": list(key), "passed": True} for key in keys]

    diag = {(r, m) for r in range(2) for m in models}
    state = {
        "models": models,
        "settings": {"horizons": [1, 19, 20], "diagnostic_rounds": 2, "standalone_rounds": 3, "http_rounds": 3},
        "gpu_preflight": True,
        "configs_matched": True,
        "greedy_reference": True,
        "reference_cuda": True,
        "shutdowns": [{"graceful": True}],
        "diagnostics": entries(diag),
        "comparisons": entries(diag - {(0, "iris")}),
        "standalone": entries({(r, a) for r in range(3) for a in ("official", "eager", "captured")}),
        "http": entries({(r, m, h) for r in range(3) for m in ("eager", "captured") for h in (1, 19, 20)}),
        "worker_phases": dict.fromkeys(models, True),
        "device_memory": {"phases-" + m: {"passed": True} for m in models},
    }
    check = ns["evaluation_checklist"]
    assert all(check(state).values())
    for stage, key in [
        ("diagnostics", "concurrent_pixel_equivalence"),
        ("comparisons", "concurrent_pixel_equivalence"),
        ("standalone", "standalone_reference_and_modes"),
        ("http", "paired_http_modes"),
    ]:
        for mutation in ("missing", "failed", "duplicate"):
            changed = deepcopy(state)
            if mutation == "missing":
                changed[stage].pop()
            elif mutation == "failed":
                changed[stage][0]["passed"] = False
            else:
                changed[stage][-1] = changed[stage][0]
            assert not check(changed)[key], (stage, mutation)
    for flag in ("greedy_reference", "reference_cuda"):
        assert not check(state | {flag: False})["standalone_reference_and_modes"]
    assert not check(state | {"device_memory": {}})["sampled_device_memory"]
    assert not check(state | {"worker_phases": {}})["worker_phases"]


def test_final_cell_downloads_evidence_after_setup_failure(tmp_path, monkeypatch):
    import sys
    import types
    import zipfile

    notebook = json.loads((ROOT / "notebooks/iris_evaluation_colab.ipynb").read_text())
    reports = tmp_path / "reports"
    reports.mkdir()
    state = {"settings": {"switches": {"diagnostics": True}}, "setup_error": "dependency installation failed"}
    downloads = []
    google = types.ModuleType("google")
    google.__path__ = []
    colab = types.ModuleType("google.colab")
    colab.files = types.SimpleNamespace(download=downloads.append)
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ns = {
        "STATE": state, "REPORTS": reports, "TASK_ROOT": tmp_path, "RUN_ID": "partial",
        "zipfile": zipfile, "json": json,
        "save_state": lambda: (reports / "summary.json").write_text(json.dumps(state)),
    }
    exec(compile("".join(notebook["cells"][-1]["source"]), "final-cell", "exec"), ns)
    assert len(downloads) == 1
    with zipfile.ZipFile(downloads[0]) as bundle:
        result = json.loads(bundle.read("summary.json"))
    assert result["all_checks_passed"] is False
    assert result["setup_error"] == state["setup_error"]
