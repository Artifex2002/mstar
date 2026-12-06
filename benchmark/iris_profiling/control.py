"""Bounded, local-only recording with explicit cohort boundaries.

The control thread writes files only after capture stops. Event recording never
does I/O, touches tensor values, or waits on a device. No request handles are
stored: records use wire request IDs, frame indices and batch identities.
"""

import json
import os
import socket
import threading
import time
from pathlib import Path


def command(path, message, timeout=30):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(str(path))
        sock.sendall(json.dumps(message).encode() + b"\n")
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                raise RuntimeError("Profiler control socket closed without a response")
            data += chunk
        result = json.loads(data)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Profiler control failed"))
        return result


class Recorder:
    def __init__(self, root, role="worker", mode="events", limit=500000, cuda=False):
        self.root, self.role, self.mode = Path(root), role, mode
        self.root.mkdir(parents=True, exist_ok=True)
        self.pid, self.limit, self.cuda = os.getpid(), limit, cuda
        self.active = False
        self.events, self.dropped, self.token = [], 0, None
        self.errors = []
        self.local = threading.local()
        self.ready = {}
        self.next_batch = 0
        self.started = None
        self.cuda_started = False
        self.busy = 0
        self.socket_path = Path(f"/tmp/iris-profile-{self.pid}.sock")
        self.listener = socket.socket(socket.AF_UNIX)
        self.socket_path.unlink(missing_ok=True)
        self.listener.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self.listener.listen()
        self.thread = threading.Thread(target=self._serve, name="iris-profile-control", daemon=True)
        self.thread.start()
        self.identity = {
            "pid": self.pid,
            "role": role,
            "mode": mode,
            "socket": str(self.socket_path),
            "clock": "CLOCK_MONOTONIC",
            "start_mono_ns": time.monotonic_ns(),
            "start_unix_ns": time.time_ns(),
            "limit": limit,
        }
        (self.root / f"{role}-{self.pid}.json").write_text(json.dumps(self.identity, indent=2))

    def record(self, event, **fields):
        if not self.active or self.mode == "identity":
            return
        # Python append and these scalar operations run under the GIL. Stop is
        # issued only after the measured requests drain; it never races a clear.
        if len(self.events) >= self.limit:
            self.dropped += 1
            return
        self.events.append(
            {"t_ns": time.monotonic_ns(), "event": event, "thread": threading.current_thread().name, **fields}
        )

    def boundary(self):
        return {"mono_ns": time.monotonic_ns(), "cpu_ns": time.process_time_ns(), "unix_ns": time.time_ns()}

    def _sync_marker(self):
        if self.cuda_started:
            import torch

            torch.cuda.nvtx.mark(f"IRIS_SYNC:{self.token}:{time.monotonic_ns()}")

    def handle(self, message):
        action = message["action"]
        if action == "status":
            return {
                "ok": True,
                "active": self.active,
                "busy": self.busy,
                "events": len(self.events),
                "dropped": self.dropped,
                "errors": self.errors,
                "pid": self.pid,
                **self.boundary(),
            }
        if action == "start":
            if self.active:
                raise ValueError("A profiling cohort is already active")
            token = message["token"]
            if not token or any(
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in token
            ):
                raise ValueError("Invalid profiling token")
            self.token, self.events, self.ready, self.dropped = token, [], {}, 0
            self.errors.clear()
            if message.get("cuda"):
                if not self.cuda:
                    raise ValueError("CUDA collection requested on a non-CUDA recorder")
                import torch

                torch.cuda.profiler.start()
                self.cuda_started = True
            if self.cuda:
                import torch

                torch.cuda.reset_peak_memory_stats()
            self.started = self.boundary()
            self.active = True
            self._sync_marker()
            return {"ok": True, "pid": self.pid, "started": self.started}
        if action == "stop":
            if not self.active:
                raise ValueError("No profiling cohort is active")
            if self.busy:
                raise ValueError("Observer callbacks are still in flight")
            self._sync_marker()
            self.active = False
            ended = self.boundary()
            if self.cuda_started:
                import torch

                torch.cuda.profiler.stop()
                self.cuda_started = False
            path = self.root / f"{self.token}-{self.role}-{self.pid}-events.json"
            result = {
                "schema": 1,
                "pid": self.pid,
                "role": self.role,
                "mode": self.mode,
                "token": self.token,
                "clock": "CLOCK_MONOTONIC",
                "started": self.started,
                "ended": ended,
                "device_memory": self.device_memory(),
                "dropped": self.dropped,
                "errors": self.errors,
                "events": self.events,
            }
            path.write_text(json.dumps(result))
            self.ready.clear()
            return {
                "ok": True,
                "path": str(path),
                "pid": self.pid,
                "events": len(self.events),
                "dropped": self.dropped,
                "errors": self.errors,
                "started": self.started,
                "ended": ended,
                "device_memory": self.device_memory(),
            }
        raise ValueError("Unknown profiler action")

    def device_memory(self):
        if not self.cuda:
            return None
        import torch

        return {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def _serve(self):
        while True:
            conn, _ = self.listener.accept()
            with conn:
                try:
                    data = conn.makefile("rb").readline(65536)
                    response = self.handle(json.loads(data))
                except Exception as error:
                    response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                conn.sendall(json.dumps(response).encode() + b"\n")

    def wire_id(self, handle):
        info = self.request_state.per_request_info.get(handle)
        if info is None:
            return None
        # The runtime owns conversion. An unknown local handle must not be
        # fabricated into a wire ID or attached to a later recycled request.
        return self.graph_runtime.get_rid_string(handle)

    def stream_ready(self, wire_id, frame, signal, depth):
        if wire_id is None:
            return
        key = (wire_id, frame)
        seen = self.ready.setdefault(key, set())
        if signal in seen:
            return
        seen.add(signal)
        self.record("stream_ready_observed", request_id=wire_id, frame=frame, signal=signal, buffered_items=depth)
        if len(seen) == 3:
            self.record(
                "decoder_ready_observed",
                request_id=wire_id,
                frame=frame,
                ready_frames=sum(len(v) == 3 for (rid, _), v in self.ready.items() if rid == wire_id),
            )

    def stream_arrived(self, wire_id, signal, first, count):
        if wire_id is None:
            return
        for frame in range(first, first + count):
            self.record("stream_arrival_observed", request_id=wire_id, frame=frame, signal=signal)
