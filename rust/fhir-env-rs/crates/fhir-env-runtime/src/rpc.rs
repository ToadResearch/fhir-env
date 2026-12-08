use crate::episode::Episode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const MAX_RPC_REQUEST_BYTES: u64 = 256 * 1024; // 256 KiB cap on inbound RPC request line
const MAX_CONCURRENT_CONNS: usize = 16;

/// Exact UDS RPC wire request matching board #11 contract with `rust-sandbox-dev`.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum CliRpcRequest {
    Request {
        method: String,
        path: String,
    },
    DecodeNote {
        #[serde(rename = "ref")]
        reference: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_note_limit")]
        limit: usize,
    },
    Ping,
}

fn default_note_limit() -> usize {
    6000
}

/// Exact UDS RPC wire response matching board #11 contract with `rust-sandbox-dev`.
#[derive(Clone, Debug, Serialize)]
pub struct CliRpcResponse {
    pub ok: bool,
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Value,
}

/// Host-side per-episode Unix Domain Socket RPC server mounted into `/run/fhir/rpc.sock`
/// inside the Tier-2 `fhir-sandbox` jail.
pub struct EpisodeCliRpcServer {
    socket_path: PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EpisodeCliRpcServer {
    pub fn start(socket_path: PathBuf, episode: Arc<Mutex<Episode>>) -> Result<Self, String> {
        let _ = std::fs::remove_file(&socket_path);
        if let Some(parent) = socket_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating socket dir {}: {e}", parent.display()))?;
        }
        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| format!("Failed binding UDS {}: {e}", socket_path.display()))?;
        let _ = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600));
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("Failed setting UDS nonblocking: {e}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let active = Arc::new(AtomicUsize::new(0));
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                        let cur = active.fetch_add(1, Ordering::AcqRel);
                        if cur >= MAX_CONCURRENT_CONNS {
                            active.fetch_sub(1, Ordering::AcqRel);
                            let err = CliRpcResponse {
                                ok: false,
                                status: 429,
                                headers: BTreeMap::new(),
                                body: json!({
                                    "resourceType": "OperationOutcome",
                                    "issue": [{"severity": "error", "code": "throttled", "diagnostics": "Too many concurrent RPC connections"}]
                                }),
                            };
                            let _ = write_json_line(&mut stream, &err);
                            continue;
                        }
                        let ep = Arc::clone(&episode);
                        let act = Arc::clone(&active);
                        thread::spawn(move || {
                            handle_cli_connection(stream, ep);
                            act.fetch_sub(1, Ordering::AcqRel);
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            socket_path,
            stop,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

impl Drop for EpisodeCliRpcServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn handle_cli_connection(stream: UnixStream, episode: Arc<Mutex<Episode>>) {
    let Ok(write_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = write_stream;
    let mut raw = Vec::new();

    loop {
        raw.clear();
        let Ok(n) = (&mut reader)
            .take(MAX_RPC_REQUEST_BYTES + 1)
            .read_until(b'\n', &mut raw)
        else {
            break;
        };
        if n == 0 {
            break;
        }
        if (n as u64) > MAX_RPC_REQUEST_BYTES {
            let err = CliRpcResponse {
                ok: false,
                status: 413,
                headers: BTreeMap::new(),
                body: json!({
                    "resourceType": "OperationOutcome",
                    "issue": [{"severity": "error", "code": "too-long", "diagnostics": format!("RPC request exceeded {MAX_RPC_REQUEST_BYTES}-byte limit")}]
                }),
            };
            let _ = write_json_line(&mut writer, &err);
            break;
        }
        let Ok(line) = std::str::from_utf8(&raw) else {
            let err = CliRpcResponse {
                ok: false,
                status: 400,
                headers: BTreeMap::new(),
                body: json!({
                    "resourceType": "OperationOutcome",
                    "issue": [{"severity": "error", "code": "invalid", "diagnostics": "Invalid UTF-8 in RPC request"}]
                }),
            };
            let _ = write_json_line(&mut writer, &err);
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<CliRpcRequest>(trimmed) {
            Ok(CliRpcRequest::Ping) => CliRpcResponse {
                ok: true,
                status: 200,
                headers: BTreeMap::new(),
                body: json!({"pong": true}),
            },
            Ok(CliRpcRequest::Request { method, path }) => {
                if let Ok(mut ep) = episode.lock() {
                    let fr = ep.raw_rpc_fhir(&method, &path);
                    CliRpcResponse {
                        ok: fr.status < 300,
                        status: fr.status,
                        headers: fr.headers,
                        body: fr.body,
                    }
                } else {
                    CliRpcResponse {
                        ok: false,
                        status: 500,
                        headers: BTreeMap::new(),
                        body: json!({"resourceType": "OperationOutcome", "issue": [{"severity": "error", "code": "exception", "diagnostics": "Episode lock poisoned"}]}),
                    }
                }
            }
            Ok(CliRpcRequest::DecodeNote {
                reference,
                offset,
                limit,
            }) => {
                if let Ok(mut ep) = episode.lock() {
                    let fr = ep.raw_rpc_decode_note(&reference, offset, limit);
                    CliRpcResponse {
                        ok: fr.status < 300,
                        status: fr.status,
                        headers: fr.headers,
                        body: fr.body,
                    }
                } else {
                    CliRpcResponse {
                        ok: false,
                        status: 500,
                        headers: BTreeMap::new(),
                        body: json!({"resourceType": "OperationOutcome", "issue": [{"severity": "error", "code": "exception", "diagnostics": "Episode lock poisoned"}]}),
                    }
                }
            }
            Err(e) => CliRpcResponse {
                ok: false,
                status: 400,
                headers: BTreeMap::new(),
                body: json!({
                    "resourceType": "OperationOutcome",
                    "issue": [{"severity": "error", "code": "invalid", "diagnostics": format!("Invalid RPC JSON: {e}")}]
                }),
            },
        };
        if write_json_line(&mut writer, &resp).is_err() {
            break;
        }
    }
}

fn write_json_line(w: &mut UnixStream, resp: &CliRpcResponse) -> std::io::Result<()> {
    let mut bytes = serde_json::to_vec(resp).unwrap_or_else(|_| b"{}".to_vec());
    bytes.push(b'\n');
    w.write_all(&bytes)?;
    w.flush()
}
