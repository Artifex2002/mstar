"""Colab acceptance must distinguish real completion/cleanup from missing evidence."""

import ast
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts.iris.server_checks import idle, snapshot

ROOT = Path(__file__).resolve().parents[2]


def metrics(api=0, running=0, draining=0, pages=0, aborts=1):
    return f'''
mstar_requests_in_flight{{model_name="iris"}} {api}
mstar_conductor_requests{{model_name="iris",state="running"}} {running}
mstar_conductor_requests{{model_name="iris",state="draining"}} {draining}
mstar_kv_pages_used{{model_name="iris",component="world_model",resource="world_kv"}} {pages}
mstar_requests_total{{model_name="iris",outcome="abort"}} {aborts}
'''


def test_idle_requires_conductor_drain_and_matching_kv_pages():
    pytest.importorskip("prometheus_client")
    baseline = snapshot(metrics())
    assert idle(baseline, baseline["mstar_kv_pages_used"])
    for changed in (metrics(api=1), metrics(running=1), metrics(draining=1), metrics(pages=1)):
        assert not idle(snapshot(changed), baseline["mstar_kv_pages_used"])
    assert snapshot(metrics(aborts=3))["aborts"] == 3
    with pytest.raises(ValueError, match="missing"):
        snapshot("mstar_requests_in_flight 0\n")


def test_colab_code_cells_parse_and_are_unexecuted():
    path = ROOT / "notebooks/iris_baseline_colab.ipynb"
    assert path.is_file()
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            ast.parse("".join(cell["source"]))


def test_junit_acceptance_requires_expected_cases_and_no_skips(tmp_path):
    notebook = json.loads((ROOT / "notebooks/iris_baseline_colab.ipynb").read_text())
    function = next(node for cell in notebook["cells"] if cell["cell_type"] == "code"
                    for node in ast.parse("".join(cell["source"])).body
                    if isinstance(node, ast.FunctionDef) and node.name == "junit_ok")
    namespace = {"ET": ET}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "notebook-junit-check", "exec"), namespace)
    accepted = namespace["junit_ok"]
    path = tmp_path / "results.xml"
    assert not accepted(path, 2)
    for contents, expected in (("<testsuite/>", False),
                               ("<testsuite><testcase/></testsuite>", False),
                               ("<testsuite><testcase/><testcase><skipped/></testcase></testsuite>", False),
                               ("<testsuite><testcase/><testcase><error/></testcase></testsuite>", False),
                               ("<testsuite><testcase/><testcase/></testsuite>", True)):
        path.write_text(contents)
        assert accepted(path, 2) == expected


def test_colab_installs_sampler_dependency_and_preflights_before_rust_build():
    for filename in ("iris_baseline_colab.ipynb", "iris_step5_cuda.ipynb"):
        notebook = json.loads((ROOT / "notebooks" / filename).read_text())
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        calls = [node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "run" and node.args
                 and isinstance(node.args[0], ast.List)]
        installs = [call for call in calls if any(isinstance(arg, ast.Constant) and arg.value == "install"
                                                for arg in call.args[0].elts)]
        dependency_call = next(call for call in installs if any(
            isinstance(arg, ast.Constant) and arg.value == "flashinfer-python==0.6.14" for arg in call.args[0].elts
        ))
        packages = {arg.value for arg in dependency_call.args[0].elts if isinstance(arg, ast.Constant)}
        assert {"torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0"} <= packages
        if filename == "iris_baseline_colab.ipynb":
            smoke = next(call for call in calls if any(isinstance(arg, ast.Name) and arg.id == "sampling_preflight_code"
                                                       for arg in call.args[0].elts))
            rust = next(call for call in calls if any(isinstance(arg, ast.Constant) and arg.value == "develop"
                                                      for arg in call.args[0].elts))
            assert dependency_call.lineno < smoke.lineno < rust.lineno
