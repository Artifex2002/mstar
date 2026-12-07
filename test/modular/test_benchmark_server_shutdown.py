"""Benchmark shutdown must distinguish live descendants from exited zombies."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[2] / ".claude/skills/benchmarking/scripts/server.sh"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="The serving lifecycle uses POSIX processes")


def state_of(pid):
    return subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()


@pytest.fixture
def helper_env(tmp_path):
    env = os.environ.copy()
    env["SERVER_STATE_DIR"] = str(tmp_path / "state")
    Path(env["SERVER_STATE_DIR"]).mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gpu = bin_dir / "nvidia-smi"
    gpu.write_text('#!/bin/sh\necho "0, 0 MiB"\n')
    gpu.chmod(0o755)
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    return env


def test_exited_unreaped_child_is_not_a_live_server(helper_env):
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        for _ in range(100):
            if "Z" in state_of(process.pid):
                break
            time.sleep(0.01)
        assert "Z" in state_of(process.pid)
        os.kill(process.pid, 0)  # This is the old check: it succeeds for a zombie.
        functions = HELPER.read_text().split("\ncase ${1:-} in")[0]
        result = subprocess.run(
            ["bash", "-c", functions + '\nlive_pid "$1"', "test", str(process.pid)],
            env=helper_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert result.returncode == 1, result.stderr
    finally:
        process.wait(timeout=10)


def test_running_child_is_still_considered_live(helper_env):
    process = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"])
    try:
        functions = HELPER.read_text().split("\ncase ${1:-} in")[0]
        result = subprocess.run(
            ["bash", "-c", functions + '\nlive_pid "$1"', "test", str(process.pid)],
            env=helper_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture
def deployment(tmp_path, helper_env):
    processes, children = [], []

    def start(delay):
        program = tmp_path / "deployment.py"
        program.write_text("""import os,signal,sys,time
from pathlib import Path
base=Path(sys.argv[1]);delay=float(sys.argv[2]);parent=os.getpid()
child=os.fork()
if child==0:
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    (base/'ready').touch()
    while os.getppid()==parent: time.sleep(.01)
    time.sleep(delay)
    (base/'child-exited').touch()
    os._exit(0)
signal.signal(signal.SIGINT,lambda *_:os._exit(0))
(base/'child-pid').write_text(str(child))
while True: time.sleep(1)
""")
        root = subprocess.Popen(
            [sys.executable, str(program), str(tmp_path), str(delay)],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(root)
        for _ in range(500):
            if (tmp_path / "ready").exists() and (tmp_path / "child-pid").exists():
                break
            time.sleep(0.01)
        child = int((tmp_path / "child-pid").read_text())
        children.append(child)
        state = Path(helper_env["SERVER_STATE_DIR"])
        (state / "test.pid").write_text(str(root.pid))
        (state / "test.listener").write_text(str(root.pid))
        (state / "test.port").write_text("")
        return root, child

    yield start
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
    for child in children:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_owned_child_can_finish_after_its_parent_without_forced_cleanup(deployment, helper_env, tmp_path):
    root, _child = deployment(0.25)
    result = subprocess.run(
        ["bash", str(HELPER), "stop", "test"], env=helper_env, capture_output=True, text=True, check=False, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reaping leftover processes" not in result.stdout
    assert "ignored SIGINT" not in result.stdout
    from benchmark.iris_profiling.runner import graceful_stop

    assert graceful_stop(result.returncode, result.stdout)
    assert (tmp_path / "child-exited").exists()
    assert root.wait(timeout=5) == 0


def test_live_stubborn_descendant_is_diagnosed_and_still_forces_cleanup(deployment, helper_env, tmp_path):
    deployment(60)
    result = subprocess.run(
        ["bash", str(HELPER), "stop", "test"], env=helper_env, capture_output=True, text=True, check=False, timeout=25
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "reaping leftover processes of 'test':" in result.stdout
    assert "leftover process identity (pid ppid session state executable)" in result.stdout
    from benchmark.iris_profiling.runner import graceful_stop

    assert not graceful_stop(result.returncode, result.stdout)
    assert not (tmp_path / "child-exited").exists()
