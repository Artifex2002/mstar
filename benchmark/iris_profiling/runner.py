"""Resumable, owned-server collection for the IRIS profiling Colab notebook."""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from benchmark.iris_profiling.analysis import MODELS, analyze_events, checklist, valid_client
from benchmark.iris_profiling.client import measure
from benchmark.iris_profiling.control import command
from benchmark.iris_profiling.nsight import analyze_sqlite


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def order(repeat):
    base = tuple(MODELS)
    if repeat == 4:
        return base[::-1]
    shift = repeat % 4
    return base[shift:] + base[:shift]


def graceful_stop(status, text):
    return status == 0 and "ignored SIGINT" not in text and "reaping leftover processes" not in text


def stop_recorder(identity):
    for _attempt in range(1000):
        status = command(identity["socket"], {"action": "status"})
        if not status.get("busy"):
            try:
                return command(identity["socket"], {"action": "stop"})
            except RuntimeError as error:
                if "still in flight" not in str(error):
                    raise
        time.sleep(0.001)
    raise RuntimeError("Observer callbacks did not drain")


class Study:
    def __init__(self, settings_path):
        self.settings_path = Path(settings_path).resolve()
        self.s = read(settings_path)
        self.repo, self.out = Path(self.s["repo"]), Path(self.s["output"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "summary.json"
        if self.state_path.exists():
            self.state = read(self.state_path)
            if self.state["settings"] != self.s:
                raise ValueError("Resume settings changed; use a new report directory")
        else:
            self.state = {
                "settings": self.s,
                "shutdowns": [],
                "correctness": [],
                "baseline": [],
                "phases": [],
                "graph": [],
                "node": [],
                "nsys_pilot": False,
                "collector_smoke": False,
                "all_checks_passed": False,
                "errors": {},
            }
        self.env = os.environ.copy()
        self.env.update(
            PYTHONPATH=str(self.repo),
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONUNBUFFERED="1",
            TZ="UTC",
            SERVER_STATE_DIR=str(self.out / "server-state"),
        )
        self.env.pop("TRITON_CACHE_DIR", None)
        self.save()

    def save(self):
        self.state["checklist"] = checklist(self.state)
        self.state["all_checks_passed"] = all(self.state["checklist"].values())
        write(self.state_path, self.state)

    def run(self, args, log, env=None, check=True, timeout=3600):
        print("Running:", " ".join(map(str, args)), flush=True)
        with Path(log).open("a") as file:
            file.write("\nCOMMAND: " + json.dumps(list(map(str, args))) + "\n")
            file.flush()
            result = subprocess.run(
                list(map(str, args)),
                cwd=self.repo,
                env=env or self.env,
                stdout=file,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        if check and result.returncode:
            raise RuntimeError(f"Command failed ({result.returncode}); see {log}")
        return result.returncode

    def record(self, stage, key, **values):
        row = {"key": list(key), **values}
        self.state[stage] = [r for r in self.state[stage] if r["key"] != list(key)] + [row]
        self.save()

    def done(self, stage, key):
        return any(r["key"] == list(key) and r.get("passed") for r in self.state[stage])

    def identities(self, boot, frontend=False):
        workers = [read(p) for p in boot.glob("worker-*.json")]
        fronts = [read(p) for p in boot.glob("frontend-*.json")]
        bridges = [read(p) for p in boot.glob("bridge-*.json")]
        if len(workers) != 1 or (frontend and (len(fronts) != 1 or len(bridges) != 1)):
            raise RuntimeError(
                f"Expected one worker, native frontend and bridge recorder: {workers}, {fronts}, {bridges}"
            )
        return workers + fronts + bridges

    @contextlib.contextmanager
    def server(self, model, label, mode="baseline", capture_ranges=2, *, phase_period=None, trace_mode=None):
        if any(not r["graceful"] for r in self.state["shutdowns"]):
            raise RuntimeError("Prior shutdown was not graceful; use a fresh GPU runtime")
        boot = self.out / "boots" / (label + "-" + uuid.uuid4().hex[:6])
        boot.mkdir(parents=True)
        helper = self.repo / ".claude/skills/benchmarking/scripts/server.sh"
        name = "iris-profile-" + boot.name
        period = phase_period if phase_period is not None else self.s["phase_period"] if mode == "phases" else 0
        env = {
            **self.env,
            "IRIS_PROFILE_BOOT": str(boot),
            "IRIS_PROFILE_MODE": "identity" if mode == "baseline" else "events",
            "IRIS_PROFILE_MODEL": model,
            "MSTAR_PHASE_TIMING": str(period),
            "TORCHINDUCTOR_CACHE_DIR": str(Path(self.s["cache_root"]) / boot.name),
        }
        env["PYTHONPATH"] = str(self.repo / "benchmark/iris_profiling/bootstrap") + os.pathsep + str(self.repo)
        binary = self.s["plain_binary"] if mode == "baseline" else self.s["profile_binary"]
        serve = [
            sys.executable,
            "-m",
            "mstar.cli.main",
            "serve",
            model,
            "--config",
            str(self.out / (model + ".yaml")),
            "--gpus",
            "0",
            "--port",
            str(self.s["port"]),
            "--host",
            "127.0.0.1",
            "--tensor-comm-protocol",
            "SHM",
            "--enable-metrics",
            "--rust-frontend-bin",
            binary,
        ]
        trace_mode = trace_mode or (mode if mode in ("graph", "node") else None)
        if trace_mode is not None:
            serve += ["--enable-nvtx"]
            serve = [
                self.s["nsys"],
                "profile",
                "--trace=cuda,nvtx,osrt",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                f"--capture-range-end=repeat:{capture_ranges}",
                f"--cuda-graph-trace={trace_mode}",
                "--wait=all",
                "--output",
                str(boot / "nsight"),
                *serve,
            ]
        log = boot / "server.log"
        monitor = None
        try:
            self.run(
                [helper, "start", name, self.s["port"], "--timeout",
                 str(self.s.get("startup_timeout", 1200)), "--log", log, "--", *serve],
                boot / "start.log",
                env=env,
                timeout=self.s.get("startup_timeout", 1200) + 100,
            )
            self.identities(boot, frontend=mode != "baseline")
            if mode == "phases":
                monitor = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=timestamp,uuid,memory.used,utilization.gpu",
                        "--format=csv",
                        "--loop-ms=250",
                        "--filename=" + str(boot / "device-memory.csv"),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            yield boot
        finally:
            if monitor is not None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
            if (Path(env["SERVER_STATE_DIR"]) / (name + ".pid")).exists():
                stop = boot / "stop.log"
                status = self.run([helper, "stop", name], stop, env=env, check=False, timeout=120)
                text = stop.read_text()
                clean = graceful_stop(status, text)
                self.state["shutdowns"].append({"label": label, "mode": mode, "graceful": clean, "path": str(boot)})
                self.save()
                if not clean:
                    raise RuntimeError(f"Unclean server shutdown: {stop}")

    @property
    def url(self):
        return f"http://127.0.0.1:{self.s['port']}"

    def measure(self, *args, **kwargs):
        return measure(*args, **kwargs)

    def warmup(self, cap):
        image = Path(self.s["image"]).read_bytes()
        for i in range(self.s["warmup_waves"]):
            result = self.measure(self.url, image, 20, cap, cap, 900, "warm-" + uuid.uuid4().hex[:8])
            if not valid_client(result):
                raise RuntimeError(f"Warmup failed at wave {i}")

    def cohort(self, boot, model, cap, count, token, cuda=False, horizon=20):
        from scripts.iris.server_checks import wait_idle

        wait_idle(self.url)
        identities = self.identities(boot)
        starts, stops = [], []
        client = None
        try:
            # Arm frontend first so the worker's CUDA profiler boundary brackets
            # all measured response body yields. No request is active yet.
            for identity in sorted(identities, key=lambda r: r["role"] == "worker"):
                starts.append(
                    command(
                        identity["socket"],
                        {"action": "start", "token": token, "cuda": cuda and identity["role"] == "worker"},
                    )
                )
            unix_start = time.time()
            client = self.measure(self.url, Path(self.s["image"]).read_bytes(), horizon, cap, count, 900, token)
            unix_end = time.time()
            write(boot / (token + "-client.json"), client)
        finally:
            for identity in sorted(identities, key=lambda r: r["role"] != "worker"):
                try:
                    stops.append(stop_recorder(identity))
                except Exception as error:
                    stops.append({"error": str(error), "role": identity["role"]})
        write(boot / (token + "-controls.json"), {"started": starts, "stopped": stops})
        if (
            client is None
            or not valid_client(client)
            or any("error" in stop or stop.get("dropped") or stop.get("errors") for stop in stops)
        ):
            raise RuntimeError("Incomplete cohort or collector errors; evidence retained")
        worker = next(read(stop["path"]) for stop in stops if "worker" in Path(stop["path"]).name)
        cpu_ms = (worker["ended"]["cpu_ns"] - worker["started"]["cpu_ns"]) / 1e6 / client["frames"]
        result = {
            "passed": True,
            "model": model,
            "concurrency": cap,
            "token": token,
            "path": str(boot),
            "client": client,
            "worker_cpu_ms_per_frame": cpu_ms,
            "worker_pid": worker["pid"],
            "device_memory": worker.get("device_memory"),
            "workload_unix": [unix_start, unix_end],
        }
        if worker["mode"] != "identity":
            frontend = next(read(stop["path"]) for stop in stops if "frontend" in Path(stop["path"]).name)
            bridge = next(read(stop["path"]) for stop in stops if "-bridge-" in Path(stop["path"]).name)
            analysis = analyze_events(worker, frontend, client, model, bindings=bridge)
            write(boot / (token + "-analysis.json"), analysis)
            result["events_analysis"] = str(boot / (token + "-analysis.json"))
            result["passed"] = analysis["passed"]
            result["event_issues"] = analysis["issues"]
        return result

    def performance(self, stage):
        rounds = self.s["baseline_rounds" if stage == "baseline" else "phase_rounds"]
        for repeat in range(rounds):
            for model in order(repeat):
                pending = [c for c in self.s["concurrency"] if not self.done(stage, (repeat, model, c))]
                if not pending:
                    continue
                try:
                    with self.server(model, f"{stage}-r{repeat}-{model}", stage) as boot:
                        for cap in pending[::-1] if repeat % 2 else pending:
                            self.warmup(cap)
                            token = f"{stage}-r{repeat}-{model}-c{cap}"
                            result = self.cohort(boot, model, cap, self.s["requests"], token)
                            if stage == "phases":
                                from benchmark.iris_profiling.phases import summarize

                                phases = summarize(boot / "server.log", *result["workload_unix"])
                                write(boot / (token + "-phases.json"), phases)
                                result["phase_summary"] = str(boot / (token + "-phases.json"))
                                result["passed"] &= phases["records"] >= self.s["minimum_phase_windows"]
                            if stage == "baseline":
                                self.warmup(cap)
                                short = self.cohort(boot, model, cap, 4 * cap, token + "-short")
                                result["short_control"] = short
                                result["passed"] &= short["passed"]
                            self.record(stage, (repeat, model, cap), **result)
                except Exception as error:
                    self.state["errors"][f"{stage}-{repeat}-{model}"] = str(error)
                    for cap in pending:
                        if not self.done(stage, (repeat, model, cap)):
                            self.record(stage, (repeat, model, cap), passed=False, error=str(error))

    def gpu(self, stage, pilot=False):
        if not self.s.get("nsys"):
            self.state["errors"]["nsys"] = "Nsight CLI unavailable; GPU profiling remains incomplete"
            self.save()
            return
        rounds = 1 if pilot else self.s["trace_rounds"]
        models = ("iris",) if pilot else MODELS
        caps = [1] if stage == "node" or pilot else self.s["concurrency"]
        for repeat in range(rounds):
            for model in models:
                if not pilot and all(self.done(stage, (repeat, model, c)) for c in caps):
                    continue
                rows = []
                label = f"{'pilot-' if pilot else ''}{stage}-r{repeat}-{model}"
                try:
                    with self.server(model, label, stage, capture_ranges=len(caps)) as boot:
                        for cap in caps:
                            self.warmup(cap)
                            token = label + f"-c{cap}"
                            rows.append(
                                self.cohort(
                                    boot,
                                    model,
                                    cap,
                                    1 if pilot else 4 * cap,
                                    token,
                                    cuda=True,
                                    horizon=1 if pilot else 20,
                                )
                            )
                    reports = list(boot.glob("nsight*.nsys-rep"))
                    traces = {}
                    for report in reports:
                        sql = report.with_suffix(".sqlite")
                        self.run(
                            [self.s["nsys"], "export", "--type", "sqlite", "--output", sql, report],
                            boot / "nsight-export.log",
                            timeout=900,
                        )
                        analysis = analyze_sqlite(sql, rows[0]["worker_pid"], stage)
                        write(report.with_suffix(".analysis.json"), analysis)
                        if analysis.get("token"):
                            traces[analysis["token"]] = (analysis, report)
                    for row in rows:
                        trace, report = traces.get(
                            row["token"], ({"passed": False, "issues": ["No correlated trace"]}, None)
                        )
                        cpu = read(row["events_analysis"])
                        required = {
                            frame[side + "_batch_id"]
                            for frame in cpu["timeline"]
                            for side in ("producer", "decoder")
                            if side + "_batch_id" in frame
                        }
                        missing = required - set(trace.get("gpu_by_batch", {}))
                        if missing:
                            trace = {
                                **trace,
                                "passed": False,
                                "issues": trace.get("issues", [])
                                + [f"Missing GPU correlation for {len(missing)} frame stages"],
                            }
                        row["passed"] &= trace["passed"]
                        row["gpu_issues"] = trace.get("issues", [])
                        row["nsight_report"] = str(report) if report else None
                        if not pilot:
                            self.record(stage, (repeat, model, row["concurrency"]), **row)
                    if pilot:
                        self.state["pilot_" + stage] = len(rows) == 1 and rows[0]["passed"]
                except Exception as error:
                    self.state["errors"][label] = str(error)
                    if pilot:
                        self.state["pilot_" + stage] = False
                    else:
                        for cap in caps:
                            self.record(stage, (repeat, model, cap), passed=False, error=str(error))
                self.save()
        if pilot:
            self.state["nsys_pilot"] = bool(self.state.get("pilot_graph") and self.state.get("pilot_node"))
            self.save()

    def reference_control(self):
        from scripts.iris.concurrent_outputs import capture_run

        if self.state.get("plain_correctness"):
            return
        self.state["plain_correctness"] = False
        references = {}
        with self.server("iris", "correctness-unprofiled", "baseline") as boot:
            for h in (1, 19, 20):
                for cap in self.s["concurrency"]:
                    output = self.out / "correctness" / f"unprofiled-h{h}-c{cap}-{boot.name}"
                    result = capture_run(
                        self.url, Path(self.s["image"]), output, [h], [cap], self.s["correctness_requests"], 900, "iris"
                    )
                    if not result["passed"]:
                        raise RuntimeError("Unprofiled numerical control failed")
                    references[f"h{h}-c{cap}"] = str(output)
        self.state["plain_references"] = references
        self.state["plain_correctness"] = True
        self.save()

    def correctness(self, phase):
        from scripts.iris.concurrent_outputs import capture_run, compare_runs

        if phase == "pre":
            self.reference_control()
        for model in MODELS:
            if self.done("correctness", (phase, model)):
                continue
            passed = True
            numerical_passed = True
            numeric_complete = False
            try:
                with self.server(model, f"correctness-{phase}-{model}", "phases") as boot:
                    for h in (1, 19, 20):
                        for cap in self.s["concurrency"]:
                            token = f"correctness-{phase}-{model}-h{h}-c{cap}"
                            identities = self.identities(boot, frontend=True)
                            for identity in identities:
                                command(identity["socket"], {"action": "start", "token": token})
                            output = self.out / "correctness" / f"{phase}-{model}-h{h}-c{cap}"
                            # Unique evidence directories make an interrupted retry reviewable.
                            if output.exists():
                                output = output.with_name(output.name + "-" + uuid.uuid4().hex[:6])
                            try:
                                result = capture_run(
                                    self.url,
                                    Path(self.s["image"]),
                                    output,
                                    [h],
                                    [cap],
                                    self.s["correctness_requests"],
                                    900,
                                    model,
                                )
                            finally:
                                statuses = [stop_recorder(i) for i in identities]
                            numerical_passed &= bool(result["passed"])
                            passed &= result["passed"] and all(
                                not x.get("dropped") and not x.get("errors") for x in statuses
                            )
                            # Keep controls/counts, not hundreds of MB of redundant correctness-only
                            # event streams. The NPZ arrays and comparison reports remain retained.
                            for status in statuses:
                                doc = read(status["path"])
                                doc["retained_event_count"] = len(doc["events"])
                                doc["events"] = []
                                doc["events_omitted_for_correctness_only"] = True
                                write(status["path"], doc)
                            reference_key = f"h{h}-c{cap}"
                            if phase == "pre" and model == "iris":
                                self.state.setdefault("array_reference", {})[reference_key] = str(output)
                                compared = compare_runs(
                                    output,
                                    Path(self.state["plain_references"][reference_key]),
                                    output / "comparison.json",
                                )
                                passed &= compared["passed"]
                                numerical_passed &= bool(compared["passed"])
                            else:
                                reference = Path(self.state["array_reference"][reference_key])
                                compared = compare_runs(output, reference, output / "comparison.json")
                                passed &= compared["passed"]
                                numerical_passed &= bool(compared["passed"])
                            self.save()
                    numeric_complete = True
                self.record(
                    "correctness",
                    (phase, model),
                    passed=bool(passed),
                    numerical_passed=bool(numerical_passed),
                    path=str(boot),
                )
            except Exception as error:
                self.record(
                    "correctness",
                    (phase, model),
                    passed=False,
                    numerical_passed=bool(numerical_passed) if numeric_complete else None,
                    error=str(error),
                )

    def configure(self):
        import yaml

        required = {
            "baseline_rounds": 5,
            "phase_rounds": 3,
            "trace_rounds": 2,
            "requests": 40,
            "warmup_waves": 5,
            "correctness_requests": 20,
            "phase_period": 50,
            "minimum_phase_windows": 5,
        }
        if any(self.s.get(k) != v for k, v in required.items()) or self.s["concurrency"] != [1, 4]:
            raise ValueError("The full protocol requires its declared matrix; do not silently shrink the study")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True).strip()
        if head != self.s["source_commit"]:
            raise ValueError("Source commit differs from notebook pin")
        previous = read(self.repo / "docs/design/iris-evaluation-t4-20261205.json")
        self.state["prior_evidence"] = previous.get("archive_crc_verified") and previous.get("stage_matrix_verified")
        write(self.out / "prior-evaluation.json", previous)
        write(
            self.out / "environment.json",
            {
                "settings": self.s,
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True).strip(),
                "source_diff": subprocess.check_output(["git", "diff"], cwd=self.repo, text=True),
            },
        )
        patch = subprocess.check_output(
            [
                "git",
                "diff",
                "7093b0d558734d35838ee57765398bbf2fec2d50",
                "HEAD",
                "--",
                "benchmark/iris_profiling",
                ".claude/skills/benchmarking/scripts/server.sh",
                "rust/server",
                "test/modular/test_iris_profiling.py",
                "test/modular/test_benchmark_server_shutdown.py",
            ],
            cwd=self.repo,
            text=True,
        )
        (self.out / "instrumentation.patch").write_text(patch)
        (self.out / "source-status.txt").write_text(
            subprocess.check_output(["git", "status", "--short"], cwd=self.repo, text=True)
        )
        hashes = {}
        for key in ("image", "checkpoint", "plain_binary", "profile_binary"):
            with Path(self.s[key]).open("rb") as file:
                hashes[key] = hashlib.file_digest(file, "sha256").hexdigest()
        write(self.out / "input-and-binary-sha256.json", hashes)
        signature = None
        for model in MODELS:
            config = yaml.safe_load((self.repo / "configs" / (model + ".yaml")).read_text())
            config["model_kwargs"]["checkpoint_path"] = self.s["checkpoint"]
            current = {k: v for k, v in config.items() if k not in ("model", "node_groups")}
            current["node_groups"] = [
                {k: v for k, v in group.items() if k != "node_names"} for group in config["node_groups"]
            ]
            signature = current if signature is None else signature
            if current != signature or not config["model_kwargs"]["enable_cuda_graphs"]:
                raise ValueError("Deployment settings do not match")
            (self.out / (model + ".yaml")).write_text(yaml.safe_dump(config, sort_keys=False))
        self.save()

    def smoke(self):
        self.state["collector_smoke"] = False
        self.save()
        with self.server("iris", "collector-shutdown-smoke", "smoke") as boot:
            result = self.cohort(boot, "iris", 1, 1, "collector-shutdown-smoke", horizon=1)
            self.state["smoke_result"] = result
        if not result["passed"]:
            raise RuntimeError(f"Collector smoke failed: {result.get('event_issues')}")
        self.state["collector_smoke"] = True
        self.save()

    def qualification(self):
        import xml.etree.ElementTree as ET

        targets = [
            "test/modular/test_iris_execution.py::test_official_weights_match_reference_tokenization_and_all_world_calls",
            "test/modular/test_iris_cuda_graphs.py",
            "test/modular/test_iris_split_cuda.py",
            "test/modular/test_iris_async_cuda.py",
            "test/modular/test_iris_frame_cuda.py",
        ]
        status = self.run(
            [
                sys.executable,
                "-c",
                "import triton,pytest,sys;sys.exit(pytest.main(sys.argv[1:]))",
                *targets,
                "-k",
                "cuda",
                "-q",
                "--timeout=1200",
                "--junitxml=" + str(self.out / "qualification.xml"),
            ],
            self.out / "qualification.log",
            check=False,
            timeout=7200,
        )
        if (self.out / "qualification.xml").exists():
            xml = ET.parse(self.out / "qualification.xml")
            tests = xml.findall(".//testcase")
            self.state["gpu_qualification"] = (
                status == 0
                and len(tests) == 10
                and not any(xml.findall(".//" + tag) for tag in ("failure", "error", "skipped"))
            )
        else:
            self.state["gpu_qualification"] = False
        self.save()

    def finalize(self):
        from benchmark.iris_profiling.report import generate

        generate(self.out, self.state)
        self.save()
        manifest = []
        for path in sorted(self.out.rglob("*")):
            if path.is_file() and path != self.out / "manifest.json" and path.suffix not in (".sqlite", ".tmp"):
                digest = hashlib.sha256()
                with path.open("rb") as file:
                    for chunk in iter(lambda: file.read(1024 * 1024), b""):
                        digest.update(chunk)
                manifest.append(
                    {
                        "path": str(path.relative_to(self.out)),
                        "bytes": path.stat().st_size,
                        "sha256": digest.hexdigest(),
                    }
                )
        write(self.out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "configure",
            "smoke",
            "qualification",
            "pre",
            "post",
            "baseline",
            "phases",
            "pilot",
            "graph",
            "node",
            "finalize",
        ],
    )
    args = parser.parse_args()
    study = Study(args.settings)
    try:
        if args.stage in ("configure", "smoke", "finalize"):
            getattr(study, args.stage)()
        elif args.stage == "qualification":
            if not study.state.get("collector_smoke"):
                raise RuntimeError("Collector/shutdown smoke did not pass; qualification has not run")
            study.qualification()
        elif args.stage in ("pre", "post"):
            if not study.state.get("gpu_qualification"):
                raise RuntimeError("GPU qualification did not pass")
            if args.stage == "post" and not all(study.done("correctness", ("pre", model)) for model in MODELS):
                raise RuntimeError("Pre-study numerical checks did not pass; post-study checks cannot proceed")
            study.correctness(args.stage)
        elif args.stage in ("baseline", "phases"):
            if not all(study.done("correctness", ("pre", model)) for model in MODELS):
                raise RuntimeError("Pre-study numerical checks did not pass")
            study.performance(args.stage)
        elif args.stage == "pilot":
            if not all(study.done("correctness", ("pre", model)) for model in MODELS):
                raise RuntimeError("Pre-study numerical checks did not pass")
            study.gpu("graph", pilot=True)
            study.gpu("node", pilot=True)
        else:
            if not study.state.get("nsys_pilot"):
                raise RuntimeError("GPU profiling pilot did not pass; other stages may still run")
            study.gpu(args.stage)
    except Exception as error:
        study.state["errors"][args.stage] = f"{type(error).__name__}: {error}"
        study.save()
        print(study.state["errors"][args.stage], flush=True)
        return 1
    study.save()
    print(json.dumps(study.state["checklist"], indent=2))
    if args.stage in ("pre", "post"):
        return int(not all(study.done("correctness", (args.stage, model)) for model in MODELS))
    stage_key = {
        "qualification": "gpu_qualification",
        "smoke": "collector_smoke",
        "configure": "prior_evidence",
        "pilot": "nsys_pilot",
        "baseline": "performance_controls",
        "phases": "worker_profiling",
        "graph": "gpu_graph_traces",
        "node": "gpu_node_traces",
    }.get(args.stage)
    return int(stage_key is not None and not study.state["checklist"].get(stage_key, study.state.get(stage_key, False)))


if __name__ == "__main__":
    raise SystemExit(main())
