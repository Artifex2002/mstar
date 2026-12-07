# Four-graph IRIS profiling

Run [`notebooks/iris_profiling_colab.ipynb`](../../notebooks/iris_profiling_colab.ipynb)
on a fresh T4 allocation. The notebook pins its helper source, installs the accepted
PyTorch 2.10/CUDA 12.8 environment, builds the Rust runtime and two native frontends,
regenerates the original trace, and drives the collection. No GPU study has been
claimed from local CPU tests of these collectors.

The experiment keeps the network, FP32, checkpoint, image, supplied actions, seed
cohort, capture policy, batch cap, attention/KV settings, rank-zero placement, SHM
and Rust HTTP frontend fixed. Initial reconstruction and DreamZero are excluded.
It compares `iris`, `iris_split`, `iris_async` and `iris_frame`.

| Stage | Independent server boots per graph | Conditions |
|---|---:|---|
| Primary unprofiled controls | 5 | H=20, C=1/4, 40 requests |
| Matched short controls on those boots | 5 | H=20, C=1/4, 4*C requests |
| Phases/events | 3 | H=20, C=1/4, 40 requests |
| Nsight graph tracing | 2 | H=20, C=1/4, 4*C requests |
| Nsight node tracing | 2 | H=20, C=1, 4 requests |

Five warmup waves precede each condition. Fresh per-boot compiler caches avoid
cross-server compilation-cache carryover. Normal FlashInfer JIT warmup is untimed.
Graph order rotates and concurrency order alternates. Short controls match GPU
trace cohort sizes; the 40-request phase cohorts use the primary controls.

Numerical checks run before/after collection, H=1/19/20, C=1/4, seeds 900–919.
The instrumented serial graph is compared to an unprofiled control; other graphs
and the post-study checks compare to the serial baseline. The existing tolerance
is one uint8 pixel value, with exact reward/ending equality. Compression/writing
of these NPZ files is untimed. Ten CUDA parity/capture cases must execute without
skips. Failed checks cannot authorize performance collection or overall success.

The initial historical analysis is a compact, independently audited record of
`iris-evaluation-results-20261205T042705Z-fc4d45.zip`, including per-node/walk phase
means and row counters recovered from its raw logs. Those mixed-workload windows
are background evidence, not fresh controls.

## Observation boundaries

Ordinary serving never imports the observers. `runner.py` adds `bootstrap/` to
**server-only** PYTHONPATH. Its `sitecustomize.py` installs construction-only
identity recording for unprofiled controls, or opt-in method observers for
instrumented runs. No model, scheduler, engine/resource policy or tensor math
changes. Observers call the original once; observer errors are recorded and fail
the cohort rather than changing model results. A selected speculative step can
be declined during input preparation; only engine executions count as work.

- `probe.py` observes actual worker selection, Engine calls, replay slots/buckets,
  Piecewise region resolution, existing completion waits and output handling.
  It also observes stream ingestion and the original policy's readiness result;
  it does not issue additional readiness queries or inspect tensor values.
- `control.py` buffers at most 500,000 events per cohort. Private mode-0600 UNIX
  sockets arm/stop recording outside request execution. File I/O happens after
  the cohort. Any dropped events or observer errors invalidate the evidence.
- `rust/server/src/profiling.rs`, compiled only with `--features profiling`,
  records when serialized chunks are offered to the HTTP response body. The
  feature adds no HTTP endpoint, request/response fields, or payload changes.
  The ordinary build compiles this instrumentation out.
- CPU records share host `CLOCK_MONOTONIC` and wire request IDs. Local recycled
  worker handles are never written into event records. Per-step batch IDs are
  diagnostic identities, not request handles.
- Existing GPU waits are observed after they return. No per-step CUDA sync is
  added. GPU profiler start/stop and clock NVTX marks happen from the local
  control thread after warmup, outside the measured request path. Host observer
  callbacks drain before collection stops.

`MSTAR_PHASE_TIMING` uses the existing harness. Its row counts (`rows.<walk>#`)
are recovered separately from durations. Only windows whose preceding/current
flush boundaries both lie inside a timed workload are included. Means are
n-weighted; rounded log means make reconstructed sums estimates. Keyed/unkeyed,
parent/child and wait/work spans stay separate. Partial phase-window sums are
not divided by the entire cohort's frame count. The common CPU/frame measure is
the worker's process CPU counter difference across the complete cohort.

At H=20, each request encodes once and decodes 20 times. Serial/Async advance
342 world call rows; Split advances 342 backbone and 342 head rows; Frame advances
20 outer world rows and 342 inner Transformer region rows. Actual batch geometry
is measured from replay leases and Piecewise resolutions, not inferred from C.
There is no claim that a graph edge causes a physical memory copy.

## GPU tracing and Async interpretation

The pilot profiles the serving process tree, verifies the actual GPU worker PID,
CUDA graph launches/activity, non-synchronizing batch NVTX ranges and two clock
anchors, then requires launch-to-GPU activity correlations. A client-only trace,
missing captured kernels, unsupported export schema or poor correlation remains
incomplete. CPU sampling is disabled to reduce permission requirements. The
notebook can install NVIDIA's CLI-only package; it never installs a GPU driver.

Graph-level and node-level Nsight modes run separately. Node mode can be more
perturbing. `nsight.py` exports kernel duration sums, merged kernel-active
intervals, graph elapsed intervals, copy-kind counts/bytes, stream/context IDs
and per-batch GPU spans. Kernel-active fraction is not SM occupancy. Broad
batch spans can contain gaps. Producer/decoder overlap uses unions of actual
recorded activity intervals; inspect whether the activities are graph or kernel
records before interpreting that overlap. Raw reports retain IRIS_REGION ranges.

Async tracing follows observed producer completion/output storage, per-signal
stream arrival, first observed joint chunk readiness, selection, engine enqueue,
GPU activity, output registration, native body yield and client receipt.
Readiness is sampled by the real scheduler, not an exact transport-arrival time.
Output storage/registration do not prove an exact wire-publication timestamp;
HTTP body yield does not prove a kernel socket-write timestamp. Intervals that
need those unavailable observations must remain unresolved. GPU/CPU joins use
launch identities and calibrated clock anchors, not coincidental time overlap.

## Results and completion

`report.html` embeds the PNG figures. Separate PDF/PNG figures and CSV tables
include fresh-boot performance observations, CPU/frame, phase panels, batch
histograms, frame intervals, full execution timelines, GPU activity, top kernels
and paired profiler overhead. Per-run JSON files retain work-count audits, exact
real/padded geometries, queue observations and collection losses. Context refresh
can be examined at zero-based frames 18/19 (output frames 19/20).

A 5% perturbation target is reported alongside observed restart variation. It is
not a confidence interval or proof of causal validity. If ranking/batching/readiness
changes, traces are diagnostic; they cannot automatically explain the unprofiled
ranking. The evidence map lists where to look and what remains uncertain. No
script automatically declares a bottleneck or an Async-delay mechanism.

The strict checklist requires the complete matrices, unprofiled numerical control,
pre/post correctness, no skipped qualification cases, usable GPU pilot, audited
execution/replay counts, overhead assessment, figures and graceful shutdowns.
Missing stages remain false. Stage exceptions retain logs and do not prevent
independent remaining stages or the final download. An unclean shutdown blocks
further serving on that allocation. Resume only with identical settings/source
and the same live GPU allocation. Rerun a failed stage and the finalization cell.

The final ZIP retains logs, settings, diagnostic diff, input hashes, arrays,
original Nsight reports and their analysis, plots/tables and a SHA-256 manifest.
Reconstructible SQLite exports, weights, compiler caches and build artifacts are
excluded. Open `.nsys-rep` files in the Nsight Systems desktop GUI to inspect
kernels/regions beyond the automatic summary.

References: [Nsight installation](https://docs.nvidia.com/nsight-systems/InstallationGuide/),
[User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/),
[analysis/export](https://docs.nvidia.com/nsight-systems/AnalysisGuide/), and the
[worker phase interpretation guide](../worker_phases/README.md).

## First profiling attempt: December 6, 2026

The [audited attempt](../../docs/design/iris-profiling-t4-20261206-review.json)
passed all ten CUDA qualification cases without skips. The unprofiled serial
control completed 120 requests / 1,600 frames, independently checked from NPZ
arrays. Instrumented checks stopped before measurements: the diagnostic launch
hook appended its flag to the native binary's no-argument build probe, starting
an unintended server and leaving a second recorder registration after timeout.
The hook now changes only real serving argv; recorder identity checks stay strict.

Report generation also failed because Colab's inherited inline Matplotlib backend
was unavailable in the isolated interpreter. The report now chooses Agg before
importing Matplotlib. Evidence hashing excludes only the root manifest, retaining
nested correctness manifests. Correctness-stage failures return nonzero, and a
failed pre-study gate blocks redundant post-study serving attempts.

No timed profiling cohorts or Nsight pilot were collected in that attempt.
The installed Nsight CLI was not shown to fail: its CUDA tracing remains untested.
The corrected notebook needs a fresh run. The analysis also retains both opaque
graph spans and visible staging kernels in graph mode; node mode uses kernel
intervals so graph spans do not fill their gaps. Synthetic mixed-record tests
check that distinction; new GPU traces are still required.

## Second attempt: shutdown evidence and the quick smoke gate

The next [audited attempt](../../docs/design/iris-profiling-t4-20261206T233739Z-review.json)
passed ten CUDA qualification tests again. All 120 instrumented serial requests
(1,600 frames) matched the unprofiled control within the existing one-unit RGB
tolerance, with exact rewards/endings and no dropped events or observer errors.
Only two channel values differed by one. Report generation and full archive
checksum coverage worked. The helper then reported one leftover PID at shutdown;
its command/state was not retained, so the original PID's cause is unresolved.
No split/async/frame comparison or timed profiling cohort ran.

The lifecycle helper now checks process state: `kill -0` alone incorrectly treats
an exited, unreaped zombie as running. It also allows owned descendants a bounded
five-second drain after their parents exit. Real-process tests cover zombies,
normal delayed child exit and a stubborn live child. Anything still live after
the deadline is diagnosed and force-cleaned; the study continues to reject that
shutdown. This fixes a demonstrated liveness-check weakness, not proof that the
original leftover PID was a zombie. Future forced-cleanup logs include PID,
parent, session, state and executable.

A one-request H=1 serial collector/shutdown smoke now precedes the longer GPU
qualification. It checks real call/frame correlations and clean lifecycle before
launching the longer stages. Its first-call latency is not benchmark evidence.
Numerical outcomes are retained separately from the overall lifecycle verdict;
a passed numerical flag cannot make an unclean request cohort qualify.

## Third attempt: client IDs and engine submission keys

The [next uploaded smoke](../../docs/design/iris-profiling-t4-20261207T002117Z-review.json)
returned one frame/reward/ending and shut down cleanly. All expected worker
executions existed: one encoder, 18 world calls, one decoder, all captured.
The analyzer filtered them out because the client ID lacked the API server's
`#generation` suffix. No GPU qualification or timed study ran after that gate.
The saved trace passes the analyzer after explicitly joining its one observed
ID pair; that reconstructed pair is labelled as derived in the regression fixture.

Instrumented deployments now also create a bounded API bridge recorder. It
observes `RustFrontendBridge._submit`'s authoritative accepted-submission mapping,
joining the native/frontend client ID to the exact engine key. It does not parse
suffixes or change the API protocol. The controller arms worker, native frontend
and bridge recorders before requests. Analysis rejects missing/ambiguous bindings,
dropped mappings and unbound engine submissions. Raw keys are retained, while
correlated tables expose client IDs plus their submission-key map. Uninstrumented
controls install no bridge observer. CPU tests exercise the real bridge submission
method and replay the uploaded GPU events; a live GPU rerun is still required.

## Quick report subset (one-hour collection budget)

Use [`iris_quick_profiling_colab.ipynb`](../../notebooks/iris_quick_profiling_colab.ipynb)
for a shorter exploratory study. Select a fresh T4 and Run all. The timer starts
before setup, stops new boots at 45 minutes and workloads at 50, then reserves
10 minutes for owned-server cleanup, figures and ZIP export. Cold downloads,
compilation, Colab stalls and browser download time vary; **completion of the
matrix within an hour is not guaranteed**. Partial evidence remains downloadable.

The quick protocol is separate from the full protocol above:

| Priority | Conditions per graph | Replication |
|---|---|---|
| Client controls | H20, C4, 20 requests | Two cohorts, one plain server boot |
| Worker phases + CPU counters | H20, C1/C4, 20 requests each | Two cohorts per C, one phase-enabled boot |
| Optional kernel traces | Serial/Frame only, H20, C1, two requests | One trace each, existing Nsight only |

Five warmup waves precede every cohort. The core contains 480 timed requests and
9,600 delivered frames if all cells finish. Serial's plain arm runs first;
subsequent graph order is Frame, Split, Async, alternating arm order. This is a
single fixed ordering, not the rotated, independent-restart design of the full
study. The report plots individual observations, not confidence intervals.
Fresh per-boot compiler caches, FP32, checkpoint, image recipe, sampling cohort,
rank-zero placement, SHM, Rust frontend and deployment settings remain matched.

To save time this notebook reuses the archived ten-case CUDA acceptance at
`d94d9c3ba060692b10df0a4ea369bd843db5c2dd` only after checking there have been no
model/runtime/config changes. It records that source comparison and prior
qualification evidence. Fresh untimed H20/C4 four-request numerical spotchecks
run on every core boot, comparing RGB (tolerance one), reward and ending (exact)
to plain Serial. This is not a new full numerical qualification.

The quick core uses only constructor-time identity recording, the existing phase
harness and whole-cohort worker process CPU counters. It deliberately omits the
per-step/API event observers. Therefore it does **not** audit exact real/padded
batch histograms, per-request execution counts or Async's internal queue delays.
Raw window row counters are retained, with their limitations. Process CPU/frame
is a common CPU-consumption unit, not a critical-path latency decomposition.
Phase means remain per invocation; their work and capture granularity differ
across graphs. Keep waits separate and never add nested/keyed duplicate spans.

Optional node-level Nsight traces require the actual worker PID, two clock
anchors, graph launches and captured kernel activity. They report aggregate
kernel/copy counts, duration sums and activity unions, explicitly without
per-batch/frame correlation. The full study's strict correlation checks remain
the default. The first optional trace is the worker-activity pilot; failure stops
the optional stage without erasing core data. C1 two-request plain controls
provide a noisy short-cohort profiler-effect comparison; C4 matched plain/phase
cohorts provide the main perturbation observations.

`report.html`, PDF/PNG figures and CSV tables are exported in
`iris-quick-profile-results-*.zip` with raw logs, numerical arrays, optional Nsight
reports and SHA256 checksums. SQLite exports, caches and weights are excluded.
`quick_core_complete` reports only the quick matrix; `all_checks_passed` remains
false because the full protocol has not been run. A deadline, mismatch, missing
phase windows or unclean teardown cannot be reported as successful coverage.
