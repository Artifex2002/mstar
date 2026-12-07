"""Bounded exploratory subset of the full IRIS protocol; never full qualification."""

import argparse
import contextlib
import hashlib
import signal
import subprocess
import sys
import time
from pathlib import Path

from benchmark.iris_profiling.nsight import analyze_sqlite
from benchmark.iris_profiling.phases import summarize
from benchmark.iris_profiling.runner import Study, read, write

MODELS = ("iris", "iris_frame", "iris_split", "iris_async")
QUALIFIED_COMMIT = "d94d9c3ba060692b10df0a4ea369bd843db5c2dd"
PROTOCOL = "one-hour-exploratory-v1"


class BudgetExpiredError(RuntimeError):
    pass


def expired(_signum, _frame):
    raise BudgetExpiredError("Collection budget reached; retaining partial evidence")


def completion(state):
    def has(stage, key):
        return any(row.get("passed") and row["key"] == list(key) for row in state.get(stage, []))

    return {
        "prior_runtime_unchanged": state.get("prior_runtime_unchanged") is True,
        "numerical_spotchecks": all(has("correctness", (m, arm)) for m in MODELS for arm in ("baseline", "phases")),
        "client_controls": all(has("baseline", (m, 4, r)) for m in MODELS for r in range(2)),
        "worker_profiles": all(has("phases", (m, c, r)) for m in MODELS for c in (1, 4) for r in range(2)),
        "graceful_stops": len(state.get("shutdowns", [])) >= 8
        and all(row["graceful"] for row in state.get("shutdowns", [])),
    }


class QuickStudy(Study):
    def save(self):
        self.state["protocol"] = PROTOCOL
        self.state["quick_checklist"] = completion(self.state)
        self.state["quick_core_complete"] = all(self.state["quick_checklist"].values())
        self.state["all_checks_passed"] = False  # The full protocol was deliberately not run.
        write(self.state_path, self.state)

    def measure(self, *args, **kwargs):
        return super().measure(*args, **kwargs, deadline=self.s["work_deadline_monotonic"])

    def remaining(self):
        return self.s["work_deadline_monotonic"] - time.monotonic()

    @contextlib.contextmanager
    def server(self, *args, **kwargs):
        if time.monotonic() >= self.s["last_boot_monotonic"] or self.remaining() < 120:
            raise BudgetExpiredError("No new server boots inside the export reserve")
        signal.setitimer(signal.ITIMER_REAL, max(0.001, self.remaining()))
        try:
            with super().server(*args, **kwargs) as boot:
                try:
                    yield boot
                finally:
                    # The helper must be allowed to perform its owned-process cleanup.
                    signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def run(self, args, log, **kwargs):
        if len(args) > 1 and str(args[1]) == "stop":
            signal.setitimer(signal.ITIMER_REAL, 0)
        return super().run(args, log, **kwargs)

    def configure(self):
        import yaml

        if self.s.get("protocol") != PROTOCOL or self.s["requests"] != 20 or self.s["warmup_waves"] != 5:
            raise ValueError("Unexpected quick-study settings")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True).strip()
        if head != self.s["source_commit"]:
            raise ValueError("Notebook/helper source pin mismatch")
        changed = subprocess.run(
            ["git", "diff", "--quiet", QUALIFIED_COMMIT, "HEAD", "--", "mstar", "rust", "configs"],
            cwd=self.repo,
            check=False,
        )
        if changed.returncode:
            raise ValueError("Runtime changed since the prior CUDA acceptance; rerun full qualification first")
        evidence = read(self.repo / "docs/design/iris-profiling-t4-20261206T233739Z-review.json")
        qualification = evidence["cuda_qualification"]
        if evidence["source_commit"] != QUALIFIED_COMMIT or any(
            int(qualification[k]) for k in ("errors", "failures", "skipped")
        ):
            raise ValueError("Prior CUDA acceptance evidence is not passing")
        write(self.out / "prior-qualification.json", evidence)
        self.state["prior_runtime_unchanged"] = True
        self.state["qualification_scope"] = "Historical CUDA acceptance reused; fresh H20/C4 spotchecks only"
        hashes = {}
        for key in ("image", "checkpoint", "plain_binary"):
            with Path(self.s[key]).open("rb") as file:
                hashes[key] = hashlib.file_digest(file, "sha256").hexdigest()
        write(self.out / "sha256-inputs.json", hashes)
        (self.out / "source-status.txt").write_text(
            subprocess.check_output(["git", "status", "--short"], cwd=self.repo, text=True)
        )
        (self.out / "instrumentation.patch").write_text(
            subprocess.check_output(
                [
                    "git",
                    "diff",
                    QUALIFIED_COMMIT,
                    "HEAD",
                    "--",
                    "benchmark/iris_profiling",
                    ".claude/skills/benchmarking/scripts/server.sh",
                ],
                cwd=self.repo,
                text=True,
            )
        )
        signature = None
        for model in MODELS:
            config = yaml.safe_load((self.repo / "configs" / (model + ".yaml")).read_text())
            config["model_kwargs"]["checkpoint_path"] = self.s["checkpoint"]
            current = {k: v for k, v in config.items() if k not in ("model", "node_groups")}
            current["node_groups"] = [{k: v for k, v in g.items() if k != "node_names"} for g in config["node_groups"]]
            signature = current if signature is None else signature
            if current != signature or not config["model_kwargs"]["enable_cuda_graphs"]:
                raise ValueError("Deployment settings do not match")
            (self.out / (model + ".yaml")).write_text(yaml.safe_dump(config, sort_keys=False))
        self.save()

    def spotcheck(self, model, arm, boot):
        from scripts.iris.concurrent_outputs import compare_runs

        target = self.out / "spotchecks" / boot.name
        self.run(
            [
                sys.executable,
                "-m",
                "scripts.iris.concurrent_outputs",
                "capture",
                "--url",
                self.url,
                "--image",
                self.s["image"],
                "--output",
                target,
                "--horizons",
                "20",
                "--concurrency",
                "4",
                "--requests",
                "4",
                "--seed",
                "900",
                "--label",
                model,
            ],
            boot / "spotcheck.log",
            timeout=max(1, self.remaining()),
        )
        result = read(target / "manifest.json")
        reference = self.state.get("array_reference")
        if reference:
            result = compare_runs(target, Path(reference), target / "comparison.json")
        elif model == "iris" and arm == "baseline" and result["passed"]:
            self.state["array_reference"] = str(target)
        else:
            raise RuntimeError("Serial unprofiled numerical reference is missing")
        self.record("correctness", (model, arm), passed=bool(result["passed"]), path=str(target))
        if not result["passed"]:
            raise RuntimeError("Numerical spotcheck failed; performance collection stopped")

    def collect(self):
        for index, model in enumerate(MODELS):
            arms = ("baseline", "phases") if index % 2 == 0 else ("phases", "baseline")
            for arm in arms:
                print(f"QUICK: {model} / {arm}; {self.remaining() / 60:.1f} collection minutes left", flush=True)
                with self.server(model, f"quick-{model}-{arm}", phase_period=20 if arm == "phases" else 0) as boot:
                    self.spotcheck(model, arm, boot)
                    caps = (1, 4) if arm == "phases" else (4,)
                    if index % 2 and arm == "phases":
                        caps = caps[::-1]
                    for cap in caps:
                        self.warmup(cap)
                        for repeat in range(2):
                            if repeat:
                                # Separate cohorts on the same boot; not independent restart trials.
                                self.warmup(cap)
                            token = f"quick-{model}-{arm}-c{cap}-r{repeat}"
                            row = self.cohort(boot, model, cap, 20, token)
                            if arm == "phases":
                                phases = summarize(boot / "server.log", *row["workload_unix"])
                                path = boot / (token + "-phases.json")
                                write(path, phases)
                                row["phase_summary"] = str(path)
                                row["passed"] &= phases["records"] >= 2
                            self.record(arm, (model, cap, repeat), **row)
                            if not row["passed"]:
                                raise RuntimeError("Cohort incomplete or insufficient interior phase windows")
                    if arm == "baseline" and model in ("iris", "iris_frame") and self.s.get("nsys"):
                        self.warmup(1)
                        row = self.cohort(boot, model, 1, 2, f"short-control-{model}")
                        self.state.setdefault("trace_controls", []).append(row)
                        self.save()

    def gpu(self):
        if not self.s.get("nsys"):
            self.state["gpu_status"] = "Skipped: Nsight CLI unavailable; it is not installed by the quick notebook"
            self.save()
            return
        for model in ("iris", "iris_frame"):
            with self.server(model, f"quick-node-{model}", trace_mode="node", capture_ranges=1) as boot:
                self.warmup(1)
                row = self.cohort(boot, model, 1, 2, f"quick-node-{model}", cuda=True)
            reports = list(boot.glob("nsight*.nsys-rep"))
            if len(reports) != 1:
                raise RuntimeError("GPU pilot did not produce exactly one worker collection report")
            report = reports[0]
            sql = report.with_suffix(".sqlite")
            self.run(
                [self.s["nsys"], "export", "--type", "sqlite", "--output", sql, report],
                boot / "export.log",
                timeout=max(1, min(120, int(self.remaining()))),
            )
            trace = analyze_sqlite(sql, row["worker_pid"], "node", require_batch_correlations=False)
            write(report.with_suffix(".analysis.json"), trace)
            row.update(passed=row["passed"] and trace["passed"], trace=trace, nsight_report=str(report))
            self.record("node", (model,), **row)
            if not row["passed"]:
                raise RuntimeError("GPU pilot missing worker capture evidence; optional tracing stopped")
        self.state["gpu_status"] = "Two aggregate worker kernel traces collected; no per-frame GPU attribution"
        self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, expired)
    signal.signal(signal.SIGTERM, expired)
    study = QuickStudy(args.settings)
    try:
        study.configure()
        study.collect()
        try:
            study.gpu()
        except Exception as error:
            study.state["gpu_status"] = f"Optional GPU stage incomplete: {error}"
    except Exception as error:
        study.state["errors"]["quick_collection"] = f"{type(error).__name__}: {error}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        study.save()
        from benchmark.iris_profiling.quick_report import render

        render(study.out)
        print("Quick core complete:", study.state["quick_core_complete"], flush=True)
        print("Reports:", study.out, flush=True)


if __name__ == "__main__":
    main()
