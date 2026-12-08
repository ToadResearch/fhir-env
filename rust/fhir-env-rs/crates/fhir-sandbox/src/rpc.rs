use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Maximum wire line size (16 MiB) for responses over `/run/fhir/rpc.sock`.
pub const MAX_RPC_LINE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum single incoming RPC request line size (256 KiB) to prevent client OOM DoS.
pub const MAX_RPC_REQUEST_BYTES: u64 = 256 * 1024;
/// Maximum concurrent active client connections accepted per episode `UdsRpcServer`.
pub const MAX_CONCURRENT_CONNECTIONS: usize = 16;
/// Per-request read/write timeout on a client UDS connection (bounds slow-loris/half-open sockets).
const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Wire request sent from `fhir-cli` to the host `EpisodeSession` over `/run/fhir/rpc.sock`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RpcRequest {
    Request {
        method: String,
        path: String,
    },
    DecodeNote {
        #[serde(rename = "ref")]
        doc_ref: String,
        #[serde(default)]
        offset: usize,
        #[serde(default = "default_decode_limit")]
        limit: usize,
    },
    Ping,
}

fn default_decode_limit() -> usize {
    6000
}

/// Wire response sent from host `EpisodeSession` back to `fhir-cli`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    pub ok: bool,
    pub status: u16,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub body: Value,
}

impl RpcResponse {
    pub fn ok_json(status: u16, body: Value) -> Self {
        Self {
            ok: true,
            status,
            headers: BTreeMap::new(),
            body,
        }
    }

    pub fn err_outcome(status: u16, code: &str, diagnostics: impl Into<String>) -> Self {
        Self {
            ok: false,
            status,
            headers: BTreeMap::new(),
            body: serde_json::json!({
                "resourceType": "OperationOutcome",
                "issue": [{
                    "severity": "error",
                    "code": code,
                    "diagnostics": diagnostics.into(),
                }]
            }),
        }
    }
}

/// Host-side Unix Domain Socket RPC server for an episode.
///
/// Serves newline-delimited UTF-8 JSON requests (one or multiple requests per connection)
/// over a mode-`0600` socket bound on the host and bind-mounted into the sandbox at
/// `/run/fhir/rpc.sock`.
pub struct UdsRpcServer {
    socket_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl UdsRpcServer {
    pub fn start<F>(socket_path: PathBuf, handler: F) -> io::Result<Self>
    where
        F: Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
    {
        if let Some(parent) = socket_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::remove_file(&socket_path);

        let listener = UnixListener::bind(&socket_path)?;
        fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&shutdown);
        let active_conns = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(handler);

        let handle = thread::spawn(move || {
            let fd = listener.as_raw_fd();
            while !shutdown_flag.load(Ordering::Relaxed) {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd as *mut libc::pollfd, 1, 25) };
                if rc <= 0 {
                    continue;
                }
                loop {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            if shutdown_flag.load(Ordering::Relaxed) {
                                break;
                            }
                            // Enforce strict concurrent-connection cap so hostile clients cannot
                            // exhaust host threads or RAM.
                            let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                            if prev >= MAX_CONCURRENT_CONNECTIONS {
                                active_conns.fetch_sub(1, Ordering::AcqRel);
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                                let resp = RpcResponse::err_outcome(
                                    429,
                                    "throttled",
                                    format!(
                                        "too many concurrent RPC connections (limit {MAX_CONCURRENT_CONNECTIONS})"
                                    ),
                                );
                                let _ = write_response(&mut stream, &resp);
                                drop(stream);
                                continue;
                            }

                            let h = Arc::clone(&handler);
                            let conns = Arc::clone(&active_conns);
                            if thread::Builder::new()
                                .name("fhir-uds-conn".to_string())
                                .spawn(move || {
                                    struct ConnGuard(Arc<AtomicUsize>);
                                    impl Drop for ConnGuard {
                                        fn drop(&mut self) {
                                            self.0.fetch_sub(1, Ordering::AcqRel);
                                        }
                                    }
                                    let _guard = ConnGuard(conns);
                                    let _ = handle_connection(stream, &*h);
                                })
                                .is_err()
                            {
                                active_conns.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                        Err(_) => return,
                    }
                }
            }
        });

        Ok(Self {
            socket_path,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

impl Drop for UdsRpcServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        // Poke listener to wake up promptly if needed.
        let _ = UnixStream::connect(&self.socket_path);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.socket_path);
    }
}

fn handle_connection<F>(mut stream: UnixStream, handler: &F) -> io::Result<()>
where
    F: Fn(RpcRequest) -> RpcResponse,
{
    stream.set_nonblocking(false)?;
    let _ = stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));

    let reader_stream = stream.try_clone()?;
    let mut reader = BufReader::new(reader_stream);

    loop {
        let mut raw = Vec::new();
        let n = (&mut reader)
            .take(MAX_RPC_REQUEST_BYTES + 1)
            .read_until(b'\n', &mut raw)?;
        if n == 0 {
            break;
        }
        if (n as u64) > MAX_RPC_REQUEST_BYTES
            || (!raw.ends_with(b"\n") && (n as u64) >= MAX_RPC_REQUEST_BYTES)
        {
            let resp = RpcResponse::err_outcome(
                413,
                "too-long",
                format!("RPC request exceeded {MAX_RPC_REQUEST_BYTES}-byte limit"),
            );
            let _ = write_response(&mut stream, &resp);
            break;
        }

        let resp = match std::str::from_utf8(&raw) {
            Ok(s) => match serde_json::from_str::<RpcRequest>(s.trim_end()) {
                Ok(req) => match &req {
                    RpcRequest::Request { method, .. }
                        if !method.eq_ignore_ascii_case("GET") =>
                    {
                        RpcResponse::err_outcome(
                            405,
                            "not-supported",
                            format!("Method '{method}' is forbidden in read-only mode"),
                        )
                    }
                    _ => handler(req),
                },
                Err(e) => {
                    RpcResponse::err_outcome(400, "invalid", format!("Malformed RPC request: {e}"))
                }
            },
            Err(e) => RpcResponse::err_outcome(400, "invalid", format!("Invalid UTF-8: {e}")),
        };

        write_response(&mut stream, &resp)?;
    }

    Ok(())
}

fn write_response(stream: &mut UnixStream, resp: &RpcResponse) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(resp)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    bytes.push(b'\n');
    stream.write_all(&bytes)?;
    stream.flush()
}
