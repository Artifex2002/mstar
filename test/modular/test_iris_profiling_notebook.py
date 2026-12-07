"""The Colab study must remain runnable and retain failures for diagnosis."""

import ast
import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def notebook():
    return json.loads((ROOT / "notebooks/iris_profiling_colab.ipynb").read_text())


def test_all_cells_and_embedded_programs_parse_and_have_no_saved_output():
    nb = notebook()
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    stages = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if any(isinstance(t, ast.Name) and t.id.endswith("_code") for t in node.targets):
                    ast.parse(node.value.value)
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
            ):
                if node.value.func.id == "stage":
                    stages.append(ast.literal_eval(node.value.args[0]))
    assert stages == [
        "configure",
        "smoke",
        "qualification",
        "pre",
        "pilot",
        "baseline",
        "phases",
        "graph",
        "node",
        "post",
        "finalize",
    ]


def test_default_settings_match_full_protocol_and_source_pin_is_immutable():
    nb = notebook()
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    tree = ast.parse(code)
    literal = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                literal[node.targets[0].id] = node.value.value
    pin = literal["SOURCE_COMMIT"]
    assert len(pin) == 40 and all(c in "0123456789abcdef" for c in pin)
    assert literal["REQUIRE_T4"] and literal["PORT"] == 8600
    assert '"baseline_rounds": 5' in code and '"phase_rounds": 3' in code and '"trace_rounds": 2' in code
    assert '"requests": 40' in code and '"correctness_requests": 20' in code
    assert '"concurrency": [1, 4]' in code
    assert code.index("sampling_preflight_code,") < code.index('"develop",')
    assert "mstar-server-plain" in code and "mstar-server-profile" in code
    assert '"--features"' in code and '"profiling::tests"' in code
    assert '"boot_id"' in code and "Resume settings/allocation changed" in code


def test_download_cell_survives_setup_failure_and_excludes_sqlite(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "setup.log").write_text("CUDA runtime unavailable")
    (reports / "trace.sqlite").write_text("reconstructible export")
    nested = reports / "correctness" / "case"
    nested.mkdir(parents=True)
    (nested / "manifest.json").write_text('{"passed": true}')
    downloads = []
    google = types.ModuleType("google")
    google.__path__ = []
    colab = types.ModuleType("google.colab")
    colab.files = types.SimpleNamespace(download=downloads.append)
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ns = {
        "STATE": {"all_checks_passed": False, "setup_error": "CUDA unavailable"},
        "REPORTS": reports,
        "TASK_ROOT": tmp_path,
        "RUN_ID": "partial",
        "json": json,
        "zipfile": zipfile,
    }
    exec(compile("".join(notebook()["cells"][-1]["source"]), "download-cell", "exec"), ns)
    assert len(downloads) == 1
    with zipfile.ZipFile(downloads[0]) as archive:
        doc = json.loads(archive.read("summary.json"))
        assert not doc["all_checks_passed"] and "setup_error" in doc["setup"]
        assert "setup.log" in archive.namelist() and "trace.sqlite" not in archive.namelist()
        manifest = json.loads(archive.read("manifest.json"))
        assert set(r["path"] for r in manifest) == set(archive.namelist()) - {"manifest.json"}
        assert all(hashlib.sha256(archive.read(r["path"])).hexdigest() == r["sha256"] for r in manifest)
