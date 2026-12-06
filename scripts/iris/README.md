# IRIS Colab qualification helpers

[`iris_profiling_colab.ipynb`](../../notebooks/iris_profiling_colab.ipynb) runs the
mechanism-focused four-graph study: fresh controls, worker phases, actual capture
batch geometry, bounded frame-delivery events, Nsight graph/kernel traces and
paired instrumentation-overhead checks. See the
[profiling protocol and interpretation limits](../../benchmark/iris_profiling/README.md).
A real-worker pilot and strict completion matrix keep missing GPU evidence visible.
The notebook and collectors are locally CPU-tested; their new GPU collection still
requires a Colab run.

[`iris_evaluation_colab.ipynb`](../../notebooks/iris_evaluation_colab.ipynb)
collects the remaining IRIS-only evaluation evidence. It omits initial
reconstruction consistently, retains concurrent output arrays for seeds 900–919
with fresh baseline controls, and checks pixel error against the existing
one-unit tolerance. A separate reference/greedy gate precedes three fresh-process
rounds of original-IRIS versus real M* Engine eager/captured B=1 timings. Each
standalone sample audits encoder/world/decoder calls and PyTorch peak memory;
timing includes reset/admission, inference, per-frame CPU outputs and teardown.
Loading, capture, warmup and diagnostic file writes are excluded. Original IRIS
inference modules are unmodified; its supplied-action adapter skips the unused
initial decode. Stochastic samplers have the same temperature-one categorical
policy but different algorithms; seeded trajectories are not claimed identical.

Paired HTTP eager/captured timings use the serial `iris` graph on the same GPU
allocation and require the concurrent pixel checks to pass. Separate four-graph
worker-phase runs and device-memory CSVs support scheduling/batching analysis.
Sampled device-wide memory includes startup and is distinct from PyTorch allocator
peaks. Configured cache/pool capacities are retained, not normalized to equal
allocator budgets. A failed numerical gate retains its arrays and cannot mark
the study complete. Disabled stages remain incomplete. Download the final ZIP
even after an earlier failure. Local CPU checks exercise the production Engine
and the pinned reference adapter; CUDA timing/capture acceptance still needs the
Colab run. Phase evidence may require additional queue/readiness tracing before
attributing a performance difference to a mechanism.

The [four-way T4 evidence record](../../docs/design/iris-fourway-t4-20261203.json)
preserves all 1,440 measured request records, comparison metrics, deployment
configs, environment, qualification summaries and weighted phase summaries from
`iris-fourway-results-20261203T204125Z-756011.zip`. It identifies the original ZIP
and every member by SHA256; large raw logs, phase windows and output arrays remain
in that archive. All measured requests completed, with 19,200 frames and zero
failures. `iris_frame` had the highest throughput across the nine tested workloads.
This is captured FP32 Breakout on one T4 allocation with two fresh-server rounds.
Concurrent RGB hash differences also occur between baseline restarts; hashes do
not establish pixel-error magnitude. Capturing concurrent arrays with same-code
controls is the next correctness check. Async first-frame delay and a paired
eager/captured comparison on one allocation remain investigation work.

[`iris_fourway_benchmark_colab.ipynb`](../../notebooks/iris_fourway_benchmark_colab.ipynb)
compares all four graphs from qualified revision `c02fa41b` in one GPU allocation.
It pins the existing CUDA environment, checks matched configs and untimed ordered
serving/cleanup controls, then runs horizons 1/19/20 at concurrency 1/2/4. Two
fresh-server rounds reverse graph order, with five warmup waves per workload.
Every measured request must have exactly H frames/rewards/endings. Failed cells
cannot count as a complete comparison. Separate instrumented servers collect
worker-phase windows inside the post-warmup workload interval. The ZIP includes
raw trials, configs, provenance, prior qualification archive hashes and per-arm
restart ranges; it excludes weights. Run the final cell even after setup failure.
The default is captured execution; eager is a separate whole-notebook experiment
selected by `CAPTURE_MODE = False`. Use a fresh runtime, separate from any running
qualification notebook. Local checks validate the notebook and its failure gates;
GPU measurements themselves must be collected in Colab.

The accepted baseline evidence is recorded in
[`iris-t4-baseline-20261203.json`](../../docs/design/iris-t4-baseline-20261203.json):
source/archive hashes, configuration, environment, passing qualification and
measurements from the supplied T4 run. Raw benchmark trials remain in the hashed
source ZIP; the committed record contains summaries and member hashes.

[`iris_variants_colab.ipynb`](../../notebooks/iris_variants_colab.ipynb) independently
qualifies `iris_split` and `iris_async`. Both arms have separate CPU/CUDA/serving
gates and use the same original-reference and baseline controls. Actual replay is
audited for all nodes, all three rows are compared with independent token rollouts,
and handles are recycled. The async cases retain a complete 20-frame backlog,
then validate every decoded frame in order and the empty terminal flush.

The notebook records ordered Rust HTTP output from a baseline server, including a
same-code repetition control. `serving_reference.py` compares each arm's ordered
frames within one uint8 unit and rewards/end flags exactly, with matching image,
actions and seeds. Actual arrays are retained even after comparison failure.
Each arm also runs concurrency, observed cancellation, cleanup and recovery checks.
Servers run sequentially on port 8200. Use a separate GPU runtime from another
running notebook, or wait for it to finish. The ZIP retains per-arm failures and
does not claim a performance comparison. Qualification requires each arm's own
passing GPU and serving results.

The async decoder must declare `decode_frames` for both `capture_graph_walk` and
`replay_graph_walks`. Changing only the capture walk leaves the inherited
`imagine` replay alias, creates extra bucket lookup entries and excludes the real
consumer walk from `can_use_accelerator_graphs`. CPU regressions check both
declarations and replay eligibility. They do not replace CUDA replay and serving
qualification; rerun the pinned notebook after a declaration change.

RGB output edges must leave `conductor_new_token` disabled: the worker counts
tensor elements, so one `[1, 64, 64, 3]` frame would contribute 12,288 tokens
against a horizon measured in frames. Async decoder reports arrive each frame;
this mismatch can end its partition before the terminal stream chunk. Serial
rollouts report their enclosing walk only after the frame loop ends, hiding the
same declaration error. Frame limits come from the rollout loop cap and stream
termination. Output chunk counts independently hold delivery open at the API.
The CPU runtime regression covers horizons 1/19/20, single and backlogged reports,
and completion arriving before the last three output messages.

Use [`iris_frame_colab.ipynb`](../../notebooks/iris_frame_colab.ipynb) to qualify
complete-frame scheduling. It retains the accepted baseline record, regenerates original IRIS
reference controls, requires both frame CUDA cases without skips, and then checks
the real `iris_frame` Rust server. The frame tests require 216 captured region
graphs, audit actual replay, refuse eager fallback, compare all three rows against
independent token rollouts, and exercise two slots, context refresh and handle
reuse. Serving includes output counts, seed repeatability, concurrency,
cancellation cleanup and recovery. Download the ZIP even after failure. This
notebook performs no graph-speed comparison; a new source or environment needs
its own qualification.

For a four-arm comparison (`iris`, `iris_split`, `iris_async`, `iris_frame`),
qualify the source revision that will be measured before timing it. After the
RGB accounting correction, rerun the variants and frame notebooks at their
updated source pins; async still requires complete ordered HTTP output,
concurrency, cancellation cleanup and recovery on a GPU server.

Then run `benchmark.iris_graphs` for all four arms in one GPU allocation, one
server at a time, using matched checkpoint/image/actions/seeds, FP32 precision,
attention backend, KV sizing, batch limit, capture mode, transport and rank
placement. Start with horizons 1/19/20 and concurrency 1/2/4. Warm each workload,
interleave the four arms across repeated server restarts, retain raw trials and
reject runs with failed or incomplete requests. Report first-frame latency,
frame gaps, request latency and completed frames per second. Collect
`benchmark.worker_phases` in separate instrumented runs so profiling overhead
does not enter throughput numbers. Compare eager and captured modes as separate
experiments. The historical T4 and A100 qualification runs are not matched
performance measurements.

Open `notebooks/iris_baseline_colab.ipynb` on a Colab GPU runtime. It installs an
isolated Python environment, builds the Rust extension and frontend, checks the
pinned Breakout weights, runs reference/capture acceptance, exercises the real
server and records separate client and worker-phase measurements. Results are
exported as a ZIP without weights. It targets `iris`, not all graph variants.

The `checkpoint_path=` constructor option selects the verified local `.pt` file
and is stored privately. It must not hide `Model.checkpoint_path()`, which the
engine calls at startup for directory-manifest prefix-cache identity. IRIS keeps
that inherited hook returning `None`: its current declarations have no keyed
prefix-cache labels and its weights are not a safetensors manifest directory.
Regression tests exercise this startup call and local-file forwarding for all
four variants, with and without an explicit checkpoint override.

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

The test fixture re-ingests its real requests after capture allocates sampler
buffers, matching production's warmup-before-ingestion order. Otherwise those
requests have no master sampler row and captured planning reads default scalars
(temperature 1, seed 0). CPU regressions check this mechanism and the corrected
configured temperatures/seeds for all three samplers in both slots. The corrected
baseline passed GPU parity, strict replay and the diagnostic matrix in the
accepted record above; new environments require their own qualification.

`test_iris_capture_diagnostics.py` separately compares four execution paths:

| Path | Neural execution | Padding and resource planning |
| --- | --- | --- |
| `eager_single` | One request at a time | Ordinary eager |
| `eager_batch` | Three requests together | Ordinary eager |
| `eager_padded` | Eager forward on four rows | Same leases and plans as capture, including one padding row |
| `captured` | Actual graph replay on four rows | Same leases and plans as the padded eager control |

Each path starts with fresh request state and the same seeds. The single-eager
trace supplies the input carry to every path on every call; a different sampled
ID therefore cannot change later inputs and obscure the first discrepancy.
Both greedy and seeded stochastic cases cover 20 frames, reordering and two
slots. The original free-running strict acceptance tests remain separate.

The baseline notebook runs this matrix even when strict acceptance fails. Its
ZIP includes `capture-diagnostics/**/diagnostics.json` with the first exact
difference, the first tolerance failure, maximum errors, frame/call/row/slot,
sampler seeds/offsets and KV page metadata. First-failure NPZ files retain
actual/expected token inputs, positions, logits, hidden states and emitted IDs. Floating
diagnostics use the reference test's `rtol=atol=2e-5`, IDs stay exact and decoded
uint8 frames allow one unit; these tolerances do not relax strict acceptance.
Inspection synchronizes tensors to the host, so diagnostic timings are not
performance measurements.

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
The accepted record establishes baseline results on its T4 allocation. Other
graphs and new environments need their own qualification and matched measurement.
