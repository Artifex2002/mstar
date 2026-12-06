//! Bounded benchmark-only recorder. Compiled only with `--features profiling`.
//! The UNIX control socket is private to the local user; it is not an HTTP API.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde::Serialize;
use serde_json::{json, Value};

const LIMIT: usize = 500_000;
static RECORDER: OnceLock<Arc<Recorder>> = OnceLock::new();

#[derive(Serialize)]
struct Event {
    t_ns: u64,
    event: &'static str,
    request_id: String,
    modality: String,
    index: usize,
}

struct Recorder {
    active: AtomicBool,
    dropped: AtomicUsize,
    events: Mutex<Vec<Event>>,
    token: Mutex<String>,
    started: Mutex<Value>,
    root: PathBuf,
}

fn clock(id: libc::clockid_t) -> u64 {
    let mut stamp = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // POSIX monotonic/process clocks are shared with the Python collector.
    let status = unsafe { libc::clock_gettime(id, &mut stamp) };
    assert_eq!(status, 0, "profiling clock_gettime failed");
    stamp.tv_sec as u64 * 1_000_000_000 + stamp.tv_nsec as u64
}

fn boundary() -> Value {
    json!({"mono_ns": clock(libc::CLOCK_MONOTONIC),
           "cpu_ns": clock(libc::CLOCK_PROCESS_CPUTIME_ID),
           "unix_ns": clock(libc::CLOCK_REALTIME)})
}

impl Recorder {
    fn command(&self, request: Value) -> Result<Value, String> {
        match request["action"].as_str() {
            Some("status") => Ok(json!({"ok": true, "pid": std::process::id(),
                "active": self.active.load(Ordering::Relaxed),
                "events": self.events.lock().unwrap().len(), "dropped": self.dropped.load(Ordering::Relaxed)})),
            Some("start") => {
                let token = request["token"].as_str().ok_or("missing token")?;
                if token.is_empty() || !token.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_') {
                    return Err("invalid token".into());
                }
                if self.active.load(Ordering::Relaxed) { return Err("cohort already active".into()); }
                *self.token.lock().unwrap() = token.into();
                self.events.lock().unwrap().clear();
                self.dropped.store(0, Ordering::Relaxed);
                let started = boundary();
                *self.started.lock().unwrap() = started.clone();
                self.active.store(true, Ordering::Release);
                Ok(json!({"ok": true, "pid": std::process::id(), "started": started}))
            }
            Some("stop") => {
                if !self.active.swap(false, Ordering::AcqRel) { return Err("no cohort active".into()); }
                let ended = boundary();
                let events = self.events.lock().unwrap();
                let token = self.token.lock().unwrap();
                let path = self.root.join(format!("{}-frontend-{}-events.json", token, std::process::id()));
                let started = self.started.lock().unwrap().clone();
                let dropped = self.dropped.load(Ordering::Relaxed);
                let data = json!({"schema": 1, "role": "frontend", "pid": std::process::id(),
                    "clock": "CLOCK_MONOTONIC", "token": *token, "started": started,
                    "ended": ended, "dropped": dropped, "errors": [], "events": *events});
                fs::write(&path, serde_json::to_vec(&data).unwrap()).map_err(|e| e.to_string())?;
                Ok(json!({"ok": true, "pid": std::process::id(), "path": path,
                    "started": started, "ended": ended, "events": events.len(), "dropped": dropped, "errors": []}))
            }
            _ => Err("unknown action".into()),
        }
    }
}

pub fn init_from_args() {
    let args: Vec<_> = std::env::args().collect();
    let Some(index) = args.iter().position(|s| s == "--profile-events-dir") else { return; };
    let root = PathBuf::from(args.get(index + 1).expect("missing profile-events directory"));
    fs::create_dir_all(&root).expect("create profiler directory");
    let socket = std::env::temp_dir().join(format!("iris-profile-{}.sock", std::process::id()));
    let _ = fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket).expect("bind profiler control");
    fs::set_permissions(&socket, fs::Permissions::from_mode(0o600)).unwrap();
    let recorder = Arc::new(Recorder { active: AtomicBool::new(false), dropped: AtomicUsize::new(0),
        events: Mutex::new(Vec::new()), token: Mutex::new(String::new()),
        started: Mutex::new(Value::Null), root: root.clone() });
    RECORDER.set(recorder.clone()).ok().expect("profiler initialized twice");
    fs::write(root.join(format!("frontend-{}.json", std::process::id())),
        serde_json::to_vec(&json!({"pid": std::process::id(), "role": "frontend",
            "mode": "events", "socket": socket, "clock": "CLOCK_MONOTONIC"})).unwrap()).unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue; };
            let mut line = String::new();
            let response = match BufReader::new(&stream).take(65_536).read_line(&mut line) {
                Ok(_) => serde_json::from_str::<Value>(&line).map_err(|e| e.to_string()).and_then(|v| recorder.command(v)),
                Err(e) => Err(e.to_string()),
            };
            let data = response.unwrap_or_else(|e| json!({"ok": false, "error": e}));
            let _ = writeln!(stream, "{}", data);
        }
    });
}

pub fn event(request_id: &str, modality: &str, index: usize) {
    let Some(recorder) = RECORDER.get() else { return; };
    if !recorder.active.load(Ordering::Relaxed) { return; }
    let mut events = recorder.events.lock().unwrap();
    // Stop may have acquired the mutex after the fast active check above.
    if !recorder.active.load(Ordering::Acquire) { return; }
    if events.len() == LIMIT { recorder.dropped.fetch_add(1, Ordering::Relaxed); return; }
    events.push(Event { t_ns: clock(libc::CLOCK_MONOTONIC), event: "api_body_yield",
        request_id: request_id.into(), modality: modality.into(), index });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_control_sequences_and_has_a_monotonic_clock() {
        let recorder = Recorder { active: AtomicBool::new(false), dropped: AtomicUsize::new(0),
            events: Mutex::new(vec![]), token: Mutex::new(String::new()),
            started: Mutex::new(Value::Null), root: std::env::temp_dir() };
        assert!(recorder.command(json!({"action": "stop"})).is_err());
        assert!(recorder.command(json!({"action": "start", "token": "../escape"})).is_err());
        assert!(recorder.command(json!({"action": "start", "token": "test"})).is_ok());
        assert!(recorder.command(json!({"action": "start", "token": "test"})).is_err());
        assert!(clock(libc::CLOCK_MONOTONIC) <= clock(libc::CLOCK_MONOTONIC));
    }
}
