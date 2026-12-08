use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::Duration;

const DEFAULT_SOCK_PATH: &str = "/run/fhir/rpc.sock";
const MAX_LINE_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB wire cap
const DEFAULT_DECODE_LIMIT: usize = 6000;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

const USAGE: &str = "\
fhir - read-only FHIR R4 CLI over episode Unix socket ($FHIR_SOCK)

USAGE:
  fhir [--pretty] [--raw] [--sock PATH] GET <path>
  fhir [--pretty] [--raw] [--sock PATH] metadata
  fhir [--pretty] [--raw] [--sock PATH] decode-note <DocumentReference/id> [--offset N] [--limit N] [--text]
  fhir [--pretty] [--raw] [--sock PATH] ping

EXAMPLES:
  fhir GET 'Observation?patient=p1&category=laboratory&_count=50' | jq '.entry[].resource.id'
  fhir GET Patient/p1 --pretty
  fhir metadata
  fhir decode-note DocumentReference/doc-1 --offset 0 --limit 6000

NOTES:
  Read-only environment: POST, PUT, DELETE, and PATCH are forbidden.
  Quote paths containing ?, &, |, or spaces.
";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case")]
enum RpcRequest {
    Request {
        method: String,
        path: String,
    },
    DecodeNote {
        #[serde(rename = "ref")]
        doc_ref: String,
        offset: usize,
        limit: usize,
    },
    Ping,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RpcResponse {
    ok: bool,
    status: u16,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    body: Value,
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedArgs {
    request: RpcRequest,
    pretty: bool,
    raw: bool,
    text_only: bool,
    sock_override: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum ParseOutcome {
    Run(ParsedArgs),
    Help,
    Version,
    Error(String),
}

fn validate_fhir_target(raw: &str, label: &str) -> Result<(), String> {
    if raw.is_empty() {
        return Err(format!("{label} must be non-empty"));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!(
            "{label} contains forbidden ASCII control character(s)"
        ));
    }
    let path_only = raw.split(['?', '#']).next().unwrap_or(raw);
    if path_only.contains('\\') {
        return Err(format!("{label} contains forbidden backslash in path"));
    }
    for seg in path_only.split('/') {
        if seg == ".." || seg.eq_ignore_ascii_case("%2e%2e") || seg.eq_ignore_ascii_case("%2e.") || seg.eq_ignore_ascii_case(".%2e") {
            return Err(format!(
                "{label} contains forbidden path traversal segment ('..')"
            ));
        }
    }
    Ok(())
}

fn parse_args<I, S>(args: I) -> ParseOutcome
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let raw_args: Vec<String> = args.into_iter().map(Into::into).collect();
    if raw_args.is_empty() {
        return ParseOutcome::Error("missing command (expected GET <path>, metadata, decode-note <ref>, or ping); see --help".to_string());
    }

    let mut pretty = false;
    let mut raw = false;
    let mut text_only = false;
    let mut sock_override: Option<String> = None;
    let mut offset: usize = 0;
    let mut limit: usize = DEFAULT_DECODE_LIMIT;
    let mut saw_offset = false;
    let mut saw_limit = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        match arg.as_str() {
            "-h" | "--help" => return ParseOutcome::Help,
            "-V" | "--version" => return ParseOutcome::Version,
            "-p" | "--pretty" => {
                pretty = true;
                i += 1;
            }
            "--raw" | "--raw-response" => {
                raw = true;
                i += 1;
            }
            "--text" => {
                text_only = true;
                i += 1;
            }
            "--sock" => {
                if i + 1 >= raw_args.len() {
                    return ParseOutcome::Error("--sock requires a path argument".to_string());
                }
                sock_override = Some(raw_args[i + 1].clone());
                i += 2;
            }
            "--offset" => {
                if i + 1 >= raw_args.len() {
                    return ParseOutcome::Error("--offset requires a non-negative integer".to_string());
                }
                match raw_args[i + 1].parse::<usize>() {
                    Ok(v) => {
                        offset = v;
                        saw_offset = true;
                    }
                    Err(_) => {
                        return ParseOutcome::Error(format!(
                            "invalid --offset value '{}': expected non-negative integer",
                            raw_args[i + 1]
                        ));
                    }
                }
                i += 2;
            }
            "--limit" => {
                if i + 1 >= raw_args.len() {
                    return ParseOutcome::Error("--limit requires a positive integer".to_string());
                }
                match raw_args[i + 1].parse::<usize>() {
                    Ok(v) if v > 0 => {
                        limit = v;
                        saw_limit = true;
                    }
                    _ => {
                        return ParseOutcome::Error(format!(
                            "invalid --limit value '{}': expected integer >= 1",
                            raw_args[i + 1]
                        ));
                    }
                }
                i += 2;
            }
            "--" => {
                positional.extend(raw_args[i + 1..].iter().cloned());
                break;
            }
            s if s.starts_with("--sock=") => {
                sock_override = Some(s["--sock=".len()..].to_string());
                i += 1;
            }
            s if s.starts_with("--offset=") => {
                let val = &s["--offset=".len()..];
                match val.parse::<usize>() {
                    Ok(v) => {
                        offset = v;
                        saw_offset = true;
                    }
                    Err(_) => {
                        return ParseOutcome::Error(format!(
                            "invalid --offset value '{val}': expected non-negative integer"
                        ));
                    }
                }
                i += 1;
            }
            s if s.starts_with("--limit=") => {
                let val = &s["--limit=".len()..];
                match val.parse::<usize>() {
                    Ok(v) if v > 0 => {
                        limit = v;
                        saw_limit = true;
                    }
                    _ => {
                        return ParseOutcome::Error(format!(
                            "invalid --limit value '{val}': expected integer >= 1"
                        ));
                    }
                }
                i += 1;
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return ParseOutcome::Error(format!("unknown flag '{s}'; see --help"));
            }
            _ => {
                positional.push(arg.clone());
                i += 1;
            }
        }
    }

    if positional.is_empty() {
        return ParseOutcome::Error(
            "missing command (expected GET <path>, metadata, decode-note <ref>, or ping)".to_string(),
        );
    }

    let cmd = positional[0].as_str();
    let upper = cmd.to_ascii_uppercase();

    // Strict client-side read-only enforcement.
    if matches!(upper.as_str(), "POST" | "PUT" | "DELETE" | "PATCH") {
        return ParseOutcome::Error(format!(
            "write method '{upper}' is forbidden: this FHIR environment is strictly read-only (allowed: GET, metadata, decode-note, ping)"
        ));
    }

    let request = match upper.as_str() {
        "GET" => {
            if saw_offset || saw_limit || text_only {
                return ParseOutcome::Error(
                    "--offset/--limit/--text are only valid with 'decode-note'".to_string(),
                );
            }
            if positional.len() < 2 {
                return ParseOutcome::Error("GET requires a <path> argument (e.g. fhir GET 'Patient/123')".to_string());
            }
            if positional.len() > 2 {
                return ParseOutcome::Error(format!(
                    "expected 'GET <path>', got {} positional args; quote paths containing ?, &, |, or spaces",
                    positional.len()
                ));
            }
            let raw_path = positional[1].as_str();
            if let Err(msg) = validate_fhir_target(raw_path, "GET <path>") {
                return ParseOutcome::Error(msg);
            }
            let path = raw_path.trim_start_matches('/').to_string();
            if let Err(msg) = validate_fhir_target(&path, "GET <path>") {
                return ParseOutcome::Error(msg);
            }
            RpcRequest::Request {
                method: "GET".to_string(),
                path,
            }
        }
        "METADATA" => {
            if saw_offset || saw_limit || text_only {
                return ParseOutcome::Error(
                    "--offset/--limit/--text are only valid with 'decode-note'".to_string(),
                );
            }
            if positional.len() > 1 {
                return ParseOutcome::Error("metadata takes no positional arguments".to_string());
            }
            RpcRequest::Request {
                method: "GET".to_string(),
                path: "metadata".to_string(),
            }
        }
        "DECODE-NOTE" | "DECODE_NOTE" => {
            if positional.len() < 2 {
                return ParseOutcome::Error(
                    "decode-note requires a <DocumentReference/id> argument".to_string(),
                );
            }
            if positional.len() > 2 {
                return ParseOutcome::Error(format!(
                    "expected 'decode-note <ref>', got {} positional args",
                    positional.len()
                ));
            }
            let raw_ref = positional[1].as_str();
            if let Err(msg) = validate_fhir_target(raw_ref, "decode-note <ref>") {
                return ParseOutcome::Error(msg);
            }
            let doc_ref = raw_ref.trim_start_matches('/').to_string();
            if let Err(msg) = validate_fhir_target(&doc_ref, "decode-note <ref>") {
                return ParseOutcome::Error(msg);
            }
            RpcRequest::DecodeNote {
                doc_ref,
                offset,
                limit,
            }
        }
        "PING" => {
            if positional.len() > 1 {
                return ParseOutcome::Error("ping takes no positional arguments".to_string());
            }
            RpcRequest::Ping
        }
        _ => {
            return ParseOutcome::Error(format!(
                "unknown command '{cmd}' (expected GET, metadata, decode-note, or ping); see --help"
            ));
        }
    };

    ParseOutcome::Run(ParsedArgs {
        request,
        pretty,
        raw,
        text_only,
        sock_override,
    })
}

fn send_rpc(sock_path: &str, req: &RpcRequest) -> Result<RpcResponse, String> {
    let mut stream = UnixStream::connect(sock_path)
        .map_err(|e| format!("cannot connect to FHIR RPC socket '{sock_path}': {e}"))?;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let mut payload = serde_json::to_vec(req)
        .map_err(|e| format!("failed to serialize request: {e}"))?;
    payload.push(b'\n');
    stream
        .write_all(&payload)
        .map_err(|e| format!("failed to write request to '{sock_path}': {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("failed to flush request to '{sock_path}': {e}"))?;

    // Bounded single-line UTF-8 JSON response (max 16 MiB + 1 byte to detect overflow).
    let limited = stream.take(MAX_LINE_BYTES + 1);
    let mut reader = BufReader::new(limited);
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|e| format!("failed to read response from '{sock_path}': {e}"))?;
    if n == 0 {
        return Err("FHIR RPC server closed connection without a response".to_string());
    }
    if (n as u64) > MAX_LINE_BYTES || (!line.ends_with('\n') && (n as u64) >= MAX_LINE_BYTES) {
        return Err(format!("FHIR RPC response exceeded {MAX_LINE_BYTES}-byte limit"));
    }

    serde_json::from_str::<RpcResponse>(line.trim_end())
        .map_err(|e| format!("invalid JSON response from FHIR RPC server: {e}"))
}

fn write_stdout_safely(bytes: &[u8]) -> io::Result<()> {
    let mut out = io::stdout().lock();
    match out.write_all(bytes).and_then(|_| out.flush()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(e),
    }
}

fn format_output(resp: &RpcResponse, parsed: &ParsedArgs) -> Result<Vec<u8>, String> {
    if parsed.raw {
        let mut buf = if parsed.pretty {
            serde_json::to_vec_pretty(resp)
        } else {
            serde_json::to_vec(resp)
        }
        .map_err(|e| format!("failed to serialize response: {e}"))?;
        buf.push(b'\n');
        return Ok(buf);
    }

    if parsed.text_only && resp.ok {
        if let Some(text) = resp.body.get("text").and_then(Value::as_str) {
            let mut buf = text.as_bytes().to_vec();
            if !buf.ends_with(b"\n") {
                buf.push(b'\n');
            }
            return Ok(buf);
        }
    }

    let mut buf = if parsed.pretty {
        serde_json::to_vec_pretty(&resp.body)
    } else {
        serde_json::to_vec(&resp.body)
    }
    .map_err(|e| format!("failed to serialize response body: {e}"))?;
    buf.push(b'\n');
    Ok(buf)
}

fn main() -> ExitCode {
    match parse_args(env::args().skip(1)) {
        ParseOutcome::Help => {
            let _ = write_stdout_safely(USAGE.as_bytes());
            ExitCode::SUCCESS
        }
        ParseOutcome::Version => {
            let _ = write_stdout_safely(concat!("fhir ", env!("CARGO_PKG_VERSION"), "\n").as_bytes());
            ExitCode::SUCCESS
        }
        ParseOutcome::Error(msg) => {
            let _ = writeln!(io::stderr(), "fhir: {msg}");
            ExitCode::from(2)
        }
        ParseOutcome::Run(parsed) => {
            let sock_path = parsed
                .sock_override
                .clone()
                .or_else(|| env::var("FHIR_SOCK").ok().filter(|s| !s.is_empty()))
                .unwrap_or_else(|| DEFAULT_SOCK_PATH.to_string());

            let resp = match send_rpc(&sock_path, &parsed.request) {
                Ok(r) => r,
                Err(msg) => {
                    let _ = writeln!(io::stderr(), "fhir: {msg}");
                    return ExitCode::from(3);
                }
            };

            let out = match format_output(&resp, &parsed) {
                Ok(b) => b,
                Err(msg) => {
                    let _ = writeln!(io::stderr(), "fhir: {msg}");
                    return ExitCode::from(3);
                }
            };

            if let Err(e) = write_stdout_safely(&out) {
                let _ = writeln!(io::stderr(), "fhir: write failed: {e}");
                return ExitCode::from(3);
            }

            if resp.ok {
                ExitCode::SUCCESS
            } else {
                let _ = writeln!(io::stderr(), "fhir: HTTP {}", resp.status);
                ExitCode::from(1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::thread;

    #[test]
    fn parse_get_and_metadata_and_decode_note() {
        assert_eq!(
            parse_args(["GET", "Observation?patient=p1&_count=50"]),
            ParseOutcome::Run(ParsedArgs {
                request: RpcRequest::Request {
                    method: "GET".into(),
                    path: "Observation?patient=p1&_count=50".into(),
                },
                pretty: false,
                raw: false,
                text_only: false,
                sock_override: None,
            })
        );

        assert_eq!(
            parse_args(["--pretty", "metadata"]),
            ParseOutcome::Run(ParsedArgs {
                request: RpcRequest::Request {
                    method: "GET".into(),
                    path: "metadata".into(),
                },
                pretty: true,
                raw: false,
                text_only: false,
                sock_override: None,
            })
        );

        assert_eq!(
            parse_args([
                "decode-note",
                "DocumentReference/doc-7",
                "--offset",
                "100",
                "--limit=2000",
                "--text"
            ]),
            ParseOutcome::Run(ParsedArgs {
                request: RpcRequest::DecodeNote {
                    doc_ref: "DocumentReference/doc-7".into(),
                    offset: 100,
                    limit: 2000,
                },
                pretty: false,
                raw: false,
                text_only: true,
                sock_override: None,
            })
        );
    }

    #[test]
    fn rejects_all_write_methods_client_side() {
        for m in ["POST", "post", "PUT", "put", "DELETE", "delete", "PATCH", "patch"] {
            match parse_args([m, "Patient/1"]) {
                ParseOutcome::Error(msg) => {
                    assert!(
                        msg.contains("read-only") && msg.contains("forbidden"),
                        "unexpected message for {m}: {msg}"
                    );
                }
                other => panic!("expected error for {m}, got {other:?}"),
            }
        }
    }

    #[test]
    fn rejects_control_chars_and_path_traversal() {
        for bad in [
            "Patient?name=Jane\x07",
            "Patient/p1\n",
            "Patient/p1\r\n",
            "Patient/p1\x7f",
            "Patient/\t1",
            "../../etc/passwd",
            "/../etc/passwd",
            "Patient/../Observation",
            "Patient/%2e%2e/secret",
            "Patient\\p1",
        ] {
            match parse_args(["GET", bad]) {
                ParseOutcome::Error(msg) => {
                    assert!(
                        msg.contains("forbidden"),
                        "expected forbidden error for {bad:?}, got {msg}"
                    );
                }
                other => panic!("expected error for GET {bad:?}, got {other:?}"),
            }
            match parse_args(["decode-note", bad]) {
                ParseOutcome::Error(_) => {}
                other => panic!("expected error for decode-note {bad:?}, got {other:?}"),
            }
        }
        // Valid FHIR R4 B-09 query-string backslash escapes (\, \| \$ \\) MUST be accepted!
        match parse_args(["GET", r"Observation?code=http://loinc.org|a\,b\|c"]) {
            ParseOutcome::Run(p) => {
                assert_eq!(
                    p.request,
                    RpcRequest::Request {
                        method: "GET".into(),
                        path: r"Observation?code=http://loinc.org|a\,b\|c".into(),
                    }
                );
            }
            other => panic!("valid FHIR query backslash escape was falsely rejected: {other:?}"),
        }
    }

    #[test]
    fn wire_json_matches_contract() {
        let req = RpcRequest::Request {
            method: "GET".into(),
            path: "Observation?patient=123".into(),
        };
        let v: Value = serde_json::to_value(&req).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"op": "request", "method": "GET", "path": "Observation?patient=123"})
        );

        let note = RpcRequest::DecodeNote {
            doc_ref: "DocumentReference/99".into(),
            offset: 0,
            limit: 6000,
        };
        let v2: Value = serde_json::to_value(&note).unwrap();
        assert_eq!(
            v2,
            serde_json::json!({"op": "decode_note", "ref": "DocumentReference/99", "offset": 0, "limit": 6000})
        );

        let ping = RpcRequest::Ping;
        let v3: Value = serde_json::to_value(&ping).unwrap();
        assert_eq!(v3, serde_json::json!({"op": "ping"}));
    }

    #[test]
    fn uds_round_trip_mock_server() {
        let base = env::var("SLURM_TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
        let sock_path = format!(
            "{base}/fhir-cli-test-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let req: RpcRequest = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(
                req,
                RpcRequest::Request {
                    method: "GET".into(),
                    path: "Patient/p1".into()
                }
            );
            let resp = serde_json::json!({
                "ok": true,
                "status": 200,
                "headers": {"ETag": "W/\"3\""},
                "body": {"resourceType": "Patient", "id": "p1"}
            });
            writeln!(stream, "{resp}").unwrap();
        });

        let resp = send_rpc(
            &sock_path,
            &RpcRequest::Request {
                method: "GET".into(),
                path: "Patient/p1".into(),
            },
        )
        .unwrap();
        assert!(resp.ok);
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body["id"], "p1");
        server.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }
}
