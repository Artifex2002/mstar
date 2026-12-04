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


@pytest.mark.parametrize("filename", [
    "iris_baseline_colab.ipynb", "iris_step5_cuda.ipynb", "iris_frame_colab.ipynb", "iris_variants_colab.ipynb",
    "iris_fourway_benchmark_colab.ipynb",
    "iris_evaluation_colab.ipynb",
])
def test_colab_code_cells_parse_and_are_unexecuted(filename):
    path = ROOT / "notebooks" / filename
    assert path.is_file()
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            ast.parse("".join(cell["source"]))


@pytest.mark.parametrize("filename", [
    "iris_baseline_colab.ipynb", "iris_frame_colab.ipynb", "iris_variants_colab.ipynb",
])
def test_junit_acceptance_requires_expected_cases_and_no_skips(tmp_path, filename):
    notebook = json.loads((ROOT / "notebooks" / filename).read_text())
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
    for filename in ("iris_baseline_colab.ipynb", "iris_step5_cuda.ipynb",
                     "iris_frame_colab.ipynb", "iris_variants_colab.ipynb", "iris_fourway_benchmark_colab.ipynb",
                     "iris_evaluation_colab.ipynb"):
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
        if filename != "iris_step5_cuda.ipynb":
            smoke = next(call for call in calls if any(isinstance(arg, ast.Name) and arg.id == "sampling_preflight_code"
                                                       for arg in call.args[0].elts))
            rust = next(call for call in calls if any(isinstance(arg, ast.Constant) and arg.value == "develop"
                                                      for arg in call.args[0].elts))
            assert dependency_call.lineno < smoke.lineno < rust.lineno


def test_diagnostics_run_after_acceptance_failure_and_cannot_replace_acceptance():
    notebook = json.loads((ROOT / "notebooks/iris_baseline_colab.ipynb").read_text())
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(code)
    assignments = {node.targets[0].id: node for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    # A top-level call, so a failed capture result cannot gate its evidence away.
    diagnostic = assignments["DIAG_EXIT"]
    assert isinstance(diagnostic.value, ast.Call) and diagnostic.value.func.id == "run"
    assert "test_controlled_capture_matrix" in ast.unparse(diagnostic.value)
    ready = assignments["GPU_READY"]
    assert assignments["CAP_EXIT"].lineno < diagnostic.lineno < ready.lineno
    module = ast.Module(body=[ready], type_ignores=[])
    checks = ("gpu_preflight", "cpu_prerequisites", "gpu_reference", "cuda_capture", "capture_diagnostics")
    namespace = {"STATE": dict.fromkeys(checks, True)}
    exec(compile(module, "notebook-ready-gate", "exec"), namespace)
    assert namespace["GPU_READY"]
    for missing in ("cuda_capture", "capture_diagnostics"):
        namespace["STATE"] = dict.fromkeys(checks, True) | {missing: False}
        exec(compile(module, "notebook-ready-gate", "exec"), namespace)
        assert not namespace["GPU_READY"]


def test_frame_notebook_requires_all_gpu_controls_and_serves_the_frame_model():
    notebook = json.loads((ROOT / "notebooks/iris_frame_colab.ipynb").read_text())
    tree = ast.parse("\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"))
    assignments = {node.targets[0].id: node for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    frame_call = assignments["FRAME_EXIT"].value
    assert isinstance(frame_call, ast.Call) and frame_call.func.id == "run"
    assert "test/modular/test_iris_frame_cuda.py" in ast.unparse(frame_call)
    ready = assignments["GPU_READY"]
    checks = ("gpu_preflight", "cpu_prerequisites", "baseline_gpu_reference", "baseline_capture", "frame_capture")
    module = ast.Module(body=[ready], type_ignores=[])
    namespace = {"STATE": dict.fromkeys(checks, True)}
    exec(compile(module, "frame-gpu-gate", "exec"), namespace)
    assert namespace["GPU_READY"]
    for missing in checks:
        namespace["STATE"] = dict.fromkeys(checks, True) | {missing: False}
        exec(compile(module, "frame-gpu-gate", "exec"), namespace)
        assert not namespace["GPU_READY"]
    config_code = ast.literal_eval(assignments["config_code"].value)
    assert 'Path("configs/iris_frame.yaml")' in config_code
    server = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "server")
    launches = [node for node in ast.walk(server) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "run" and isinstance(node.args[0], ast.List)]
    command = next(node.args[0].elts for node in launches if any(isinstance(arg, ast.Constant) and arg.value == "start"
                                                              for arg in node.args[0].elts))
    strings = [arg.value for arg in command if isinstance(arg, ast.Constant)]
    assert strings[strings.index("serve") + 1] == "iris_frame"
    # Final acceptance is recomputed from the stage results, never a cached pass.
    final = next(node for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Subscript) and isinstance(node.targets[0].slice, ast.Constant)
                 and node.targets[0].slice.value == "all_checks_passed")
    checklist = next(node for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Subscript) and isinstance(node.targets[0].slice, ast.Constant)
                     and node.targets[0].slice.value == "frame_checklist")
    module = ast.Module(body=[checklist, final], type_ignores=[])
    namespace = {"STATE": dict.fromkeys((*checks, "serving"), True)}
    exec(compile(module, "frame-final-gate", "exec"), namespace)
    assert namespace["STATE"]["all_checks_passed"]
    for missing in (*checks, "serving"):
        namespace["STATE"] = dict.fromkeys((*checks, "serving"), True) | {missing: False}
        exec(compile(module, "frame-final-gate", "exec"), namespace)
        assert not namespace["STATE"]["all_checks_passed"]


def test_variant_notebook_keeps_arm_failures_independent_and_requires_ordered_serving():
    from copy import deepcopy

    notebook = json.loads((ROOT / "notebooks/iris_variants_colab.ipynb").read_text())
    tree = ast.parse("\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("common_ready", "arm_ready", "all_qualified")]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "variant-qualification-gates", "exec"), namespace)
    common = ("gpu_preflight", "cpu_prerequisites", "baseline_gpu_reference", "baseline_capture",
              "baseline_serving_reference")
    stages = ("cpu", "cuda", "ordered_serving_parity", "serving")
    arms = ("iris_split", "iris_async")
    good = dict.fromkeys(common, True) | {"arms": {model: dict.fromkeys(stages, True) for model in arms}}
    assert namespace["all_qualified"](good)
    for model in arms:
        for failed in stages:
            state = deepcopy(good)
            state["arms"][model][failed] = False
            assert not namespace["all_qualified"](state)
            assert namespace["arm_ready"](state, next(arm for arm in arms if arm != model))
    for failed in common:
        state = deepcopy(good) | {failed: False}
        assert not any(namespace["arm_ready"](state, model) for model in arms)
    assert not namespace["all_qualified"](dict.fromkeys(common, True) | {"arms": {}})

    assignments = {node.targets[0].id: node for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
    assert ast.literal_eval(assignments["ARMS"].value) == arms
    tests = ast.literal_eval(assignments["ARM_CUDA_TESTS"].value)
    assert tests == {model: f"test/modular/test_{model}_cuda.py" for model in arms}
    server = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "server")
    command = next(node.args[0].elts for node in ast.walk(server) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "run"
                   and isinstance(node.args[0], ast.List)
                   and any(isinstance(arg, ast.Constant) and arg.value == "serve" for arg in node.args[0].elts))
    serve = next(i for i, arg in enumerate(command) if isinstance(arg, ast.Constant) and arg.value == "serve")
    assert isinstance(command[serve + 1], ast.Name) and command[serve + 1].id == "model"
    loops = [node for node in tree.body if isinstance(node, ast.For)]
    serving = next(node for node in loops if "ordered_serving_parity" in ast.unparse(node))
    assert any(isinstance(node, ast.Try) for node in serving.body)
    assert "scripts/iris/serving_reference.py" in ast.unparse(serving)
    assert "scripts/iris/server_checks.py" in ast.unparse(serving)
