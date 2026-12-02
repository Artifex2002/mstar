# IRIS baseline Colab helpers

Open `notebooks/iris_baseline_colab.ipynb` on a Colab GPU runtime. It installs an
isolated Python environment, builds the Rust extension and frontend, checks the
pinned Breakout weights, runs reference/capture acceptance, exercises the real
server and records separate client and worker-phase measurements. Results are
exported as a ZIP without weights. It targets `iris`, not all graph variants.

`reference_trace.py` runs the original IRIS inference modules at revision
`24326aaaa283c527f42b89b44cfdecf2665a7a16`. It reads the original architecture YAML,
loads inference state strictly and produces two deterministic CPU input rows over
20 frames (342 Transformer calls per row). It does not import M* model arithmetic
or its schedule. GPU parity teacher-forces these inputs and compares logits; the
capture tests separately check greedy and seeded stochastic sampling.

Capture and forward helpers use `torch.no_grad()`, keeping attention plan buffers
as normal mutable tensors. Wrapping capture in `torch.inference_mode()` creates
inference tensors that cannot be updated by the next step's planning outside
that mode. A CPU regression exercises that buffer handoff before CUDA acceptance.
The production engine does not wrap capture in inference mode; this is a harness
correction, not a change to the IRIS network or engine lifecycle.

Only training dependencies are isolated: `dataset.Batch` is a type annotation,
the original initialization/loss helpers are extracted from `utils.py`, and an
LPIPS sentinel raises if used. The original tokenizer, Transformer, heads and KV
cache forwards execute unchanged; LPIPS and the actor-critic do not execute.

`server_checks.py` uses the native `/generate` client and the server's metrics.
It requires the API and conductor to drain, KV pages to return to the warm
baseline, an increment in the server's abort counter after closing a partial
stream, and a successful recovery request. Missing metrics, missing outputs or
an unobserved cancellation fail the check. These are bounded integration tests,
not a proof that every workload is leak-free.

Timing uses `benchmark.iris_graphs` and `benchmark.worker_phases`. Start/stop
servers through `.claude/skills/benchmarking/scripts/server.sh`. Throughput runs
disable phase instrumentation; a separate server run collects phase timing.
Report the hardware, package versions, commit, workloads and raw trials together.
Colab GPU tests and measurements remain unverified until the notebook is run.
