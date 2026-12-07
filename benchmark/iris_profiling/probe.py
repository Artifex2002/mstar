"""Diagnostic method observers, installed only by the benchmark bootstrap.

Each observer calls the original method exactly once. There is no alternate
scheduler, readiness query, resource access, device synchronization or capture.
The identity mode wraps construction only, leaving the step path untouched.
"""

import functools
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from benchmark.iris_profiling.control import Recorder

_recorder = None
_installed = False


@lru_cache(maxsize=64)
def calls(frame):
    from mstar.model.iris.schedule import frame_calls

    return frame_calls(frame)


def metadata(batch):
    """Host-known identities and loop snapshots, never input tensor values."""
    rows = {k: [] for k in ("request_ids", "frames", "ticks", "kinds", "epochs", "spans")}
    node = batch.node_name
    for rid in batch.request_ids:
        info = batch.per_request_info[rid]
        snap = batch.per_request_input_metadata.get(rid)
        loops = snap.dynamic_loop_iter_counts if snap else info.dynamic_loop_iter_counts
        frame, tick = loops.get("rollout_loop", 0), loops.get("token_loop", 0)
        chunks = snap.stream_chunks if snap else {}
        if node == "image_decoder" and "frame_codes" in chunks:
            frame = chunks["frame_codes"].start_offset
        kind, span = node, 1
        if node in ("world_model", "world_heads"):
            if os.environ.get("IRIS_PROFILE_MODEL") == "iris_frame":
                kind, tick = "frame", -1
            else:
                schedule = calls(frame)
                if 0 <= tick < len(schedule):
                    call = schedule[tick]
                    kind, span = call.kind, call.span
                else:
                    # A selected speculative step may be declined during input
                    # preparation. Selection is not evidence that it executed.
                    kind, span = "past_schedule", 0
        for key, value in zip(rows, (info.request_id, frame, tick, kind, frame // 19, span), strict=True):
            rows[key].append(value)
    walk = batch.step_context.graph_walk if batch.step_context else info.graph_walk
    return {"node": node, "walk": walk, **rows}


def arrival_offset(buffer, tensor_id):
    """Recover ordered stream position even when tensor arrivals are reordered.

    IRIS streams are unjoined: each tensor or inline scalar is one frame item.
    Reading the existing registration order does not update buffer readiness.
    """
    offset = buffer._num_buffer_writes
    for entry, _walk in buffer._tensor_ids_in_order:
        if not isinstance(entry, tuple) and entry == tensor_id:
            return offset
        offset += len(entry) if isinstance(entry, tuple) else 1
    raise ValueError("Stream arrival has no registered ordinal")


def _observe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as error:
        r = _recorder
        if r is not None and len(r.errors) < 20:
            r.errors.append(f"{fn.__name__}: {type(error).__name__}: {error}")
        return None


def _meta(batch, fresh=False):
    r = _recorder
    if not hasattr(batch, "_iris_profile_id"):
        r.next_batch += 1
        batch._iris_profile_id = f"{r.pid}-{r.next_batch}"
    if fresh or not hasattr(batch, "_iris_profile_snapshot"):
        batch._iris_profile_snapshot = {"batch_id": batch._iris_profile_id, **metadata(batch)}
    return batch._iris_profile_snapshot


def _wrap(cls, name, before=None, after=None, context=False):
    original = getattr(cls, name)

    @functools.wraps(original)
    def observed(self, *args, **kwargs):
        r = _recorder
        if r is None or not r.active:
            return original(self, *args, **kwargs)
        r.busy = getattr(r, "busy", 0) + 1
        previous = getattr(r.local, "meta", None)
        value = _observe(before, self, *args, **kwargs) if before else None
        if context:
            r.local.meta = value
        try:
            result = original(self, *args, **kwargs)
            if after:
                _observe(after, self, result, value, *args, **kwargs)
            return result
        finally:
            r.busy -= 1
            if context:
                r.local.meta = previous

    setattr(cls, name, observed)


def _event(event, **extra):
    r = _recorder
    r.record(event, **(getattr(r.local, "meta", None) or {}), **extra)


def profiled_frontend_launcher(popen, root, mode):
    """Instrument serving argv only; preserve the launcher's no-argument probe.

    find_server_binary runs [binary] to read its build fingerprint. Adding even
    one flag turns that into a model name, starting an unintended server.
    A real launch has binary, model, port, bridge directory and upload directory.
    """
    if mode == "identity":
        return popen

    def launch(args, *a, **kw):
        serving = (
            isinstance(args, (list, tuple))
            and len(args) >= 5
            and Path(str(args[0])).name.startswith("mstar-server")
            and not str(args[1]).startswith("-")
            and str(args[2]).isdigit()
        )
        if serving and "--profile-events-dir" not in args:
            args = [*args, "--profile-events-dir", root]
        return popen(args, *a, **kw)

    return launch


def instrument_bridge(cls, root, recorder_factory=Recorder):
    """Record the authoritative client-ID -> submission-key binding, not a suffix guess."""
    original_init, original_submit = cls.__init__, cls._submit

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._iris_profile_recorder = recorder_factory(root, role="bridge", mode="events")

    @functools.wraps(original_submit)
    def submit(self, msg):
        recorder = self._iris_profile_recorder
        if not recorder.active:
            return original_submit(self, msg)
        recorder.busy += 1
        try:
            result = original_submit(self, msg)
            try:
                # _submit binds this native submission before scheduling relay.
                # Refused submissions have no key and keep their normal error path.
                key = self._keys.get(msg.get("sub"))
                if key is not None:
                    recorder.record("submission_bound", request_id=msg["rid"], submission_key=key)
            except Exception as error:
                if len(recorder.errors) < 20:
                    recorder.errors.append(f"submission mapping: {type(error).__name__}: {error}")
            return result
        finally:
            recorder.busy -= 1

    cls.__init__, cls._submit = initialize, submit


def install():
    global _installed
    if _installed:
        return
    _installed = True
    root = os.environ["IRIS_PROFILE_BOOT"]
    mode = os.environ.get("IRIS_PROFILE_MODE", "identity")

    subprocess.Popen = profiled_frontend_launcher(subprocess.Popen, root, mode)

    from mstar.worker.step_executor import GpuStepBody, StepExecutor

    init = GpuStepBody.__init__

    @functools.wraps(init)
    def body_init(self, services, *a, **kw):
        global _recorder
        init(self, services, *a, **kw)
        if _recorder is None:
            _recorder = Recorder(root, mode=mode, cuda=services.device.type == "cuda")
            _recorder.request_state = services.request_state
            _recorder.graph_runtime = services.graph_runtime

    GpuStepBody.__init__ = body_init
    if mode == "identity":
        return

    from mstar.api_server.rust_frontend import RustFrontendBridge

    instrument_bridge(RustFrontendBridge, root)

    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner, PiecewiseAcceleratorGraphRunner
    from mstar.engine.engine import Engine
    from mstar.streaming.stream_buffer import StreamBuffer
    from mstar.worker.stream_buffers import StreamBufferManager

    def selected(_self, batch, node_batch, **_kw):
        m = _meta(node_batch)
        _recorder.record("selected", **m)
        if m["node"] == "image_decoder":
            for rid, frame in zip(m["request_ids"], m["frames"], strict=True):
                _recorder.ready.pop((rid, frame), None)
        return m

    _wrap(StepExecutor, "submit", before=selected)

    def engine_begin(_self, batch, *a, **kw):
        m = _meta(batch, fresh=True)
        if _recorder.cuda_started:
            import torch

            torch.cuda.nvtx.range_push("IRIS_BATCH:" + m["batch_id"])
        _recorder.record("engine_begin", **m)
        return m

    def engine_end(_self, _result, m, *a, **kw):
        _recorder.record("engine_end", **m)
        if _recorder.cuda_started:
            import torch

            torch.cuda.nvtx.range_pop()

    _wrap(Engine, "exec_and_postprocess", engine_begin, engine_end, context=True)

    def replay(_self, lease):
        _event("whole_replay", padded_rows=lease.bucket.bs, bucket_tokens=lease.bucket.num_tokens, slot=lease.slot)

    _wrap(AcceleratorGraphRunner, "_replay", before=replay)

    def region(_self, static_inputs, *a, **kw):
        if _recorder.cuda_started:
            import torch

            batch_id = (_recorder.local.meta or {}).get("batch_id", "")
            torch.cuda.nvtx.range_push("IRIS_REGION:" + batch_id + ":" + _self._label)
        _recorder.local.region = _self._label
        _event("region_begin", region=_self._label)

    def region_end(_self, _result, _old, *a, **kw):
        _recorder.local.region = None
        if _recorder.cuda_started:
            import torch

            torch.cuda.nvtx.range_pop()

    def resolved(_self, result, _old, batch_size, *a, **kw):
        if getattr(_recorder.local, "region", None) != _self._label:
            return
        _event(
            "region_resolved",
            region=_self._label,
            real_rows=batch_size,
            padded_rows=result.shape.bs if result is not None else None,
            captured=result is not None,
            slot=_self._current_slot,
        )

    _wrap(PiecewiseAcceleratorGraphRunner, "run", before=region, after=region_end)
    _wrap(PiecewiseAcceleratorGraphRunner, "_resolve", after=resolved)

    def complete(_self, _result, _old, batch_N):
        _recorder.record("gpu_done_observed", **_meta(batch_N.node_batch))

    _wrap(StepExecutor, "wait_for_step", after=complete)

    def pp_begin(_self, batch_N, *a, **kw):
        m = _meta(batch_N.node_batch)
        _recorder.record("postprocess_begin", **m)
        return m

    def pp_end(_self, _result, m, *a, **kw):
        _recorder.record("postprocess_end", **m)

    _wrap(StepExecutor, "postprocess", pp_begin, pp_end, context=True)

    def registered(_self, _result, _old, *a, **kw):
        _event("output_registered")

    _wrap(StepExecutor, "_register_outputs", after=registered)

    def stored(_self, _result, _old, batch_N, *a, **kw):
        m = _meta(batch_N.node_batch)
        if m["node"] == "world_model":
            withheld = batch_N.node_batch.withheld_outputs
            # Presence of a stream signal in the withheld map is host metadata.
            emit = [
                not any(n.startswith("frame_") for n in withheld.get(rid, ())) for rid in batch_N.node_batch.request_ids
            ]
            _recorder.record("producer_outputs_stored", **m, stream_allowed=emit)

    _wrap(StepExecutor, "_store_outputs", after=stored)

    def routed(_self, _result, _old, request_id, edge):
        _recorder.record("stream_ingested", request_id=_recorder.wire_id(request_id), signal=edge.name)

    _wrap(StreamBufferManager, "route_tensor", after=routed)

    def ready(self, result, _old, *a, **kw):
        if result and self.edge_name in ("frame_codes", "frame_reward_class", "frame_ending_class"):
            rid = _recorder.wire_id(self.request_id)
            _recorder.stream_ready(rid, self._delivered_end, self.edge_name, len(self._buffer))

    _wrap(StreamBuffer, "has_chunk_ready", after=ready)

    def arrived(self, _result, _old, tensor_id, item):
        if self.edge_name in ("frame_codes", "frame_reward_class", "frame_ending_class"):
            _recorder.stream_arrived(
                _recorder.wire_id(self.request_id), self.edge_name, arrival_offset(self, tensor_id), 1
            )

    _wrap(StreamBuffer, "put", after=arrived)

    def arrived_inline(self, _result, _old, values, *a, **kw):
        if self.edge_name in ("frame_codes", "frame_reward_class", "frame_ending_class"):
            _recorder.stream_arrived(
                _recorder.wire_id(self.request_id),
                self.edge_name,
                self._num_tensors_registered - len(values),
                len(values),
            )

    _wrap(StreamBuffer, "put_values", after=arrived_inline)
