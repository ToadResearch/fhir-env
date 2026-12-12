#!/usr/bin/env python3
"""Stdlib-only test server for the browser runtime (no installs): serves the web/ folder, one GGUF at /model.gguf
with HTTP Range support, and stores the page's JSON report.
usage: python3 serve.py <web-dir> <model.gguf> [port=8080] [out=result.json]
then open http://127.0.0.1:<port>/test/index.html in Chrome."""
import functools, http.server, json, os, re, sys
print = functools.partial(print, flush=True)

root, model = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8080
out = sys.argv[4] if len(sys.argv) > 4 else "result.json"
size = os.path.getsize(model)
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".json": "application/json"}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _hdr(self, code, ctype, n, extra=()):
        self.send_response(code)
        for k, v in [("Content-Type", ctype), ("Content-Length", str(n)), ("Access-Control-Allow-Origin", "*"),
                     ("Access-Control-Expose-Headers", "content-range, content-length, etag"), *extra]:
            self.send_header(k, v)
        self.end_headers()
    def do_HEAD(self):
        if self.path.startswith("/model.gguf"):
            return self._hdr(200, "application/octet-stream", size, [("Accept-Ranges", "bytes"), ("ETag", f'"{size}"')])
        p = self._static()
        if p: return self._hdr(200, TYPES.get(os.path.splitext(p)[1], "application/octet-stream"), os.path.getsize(p))
        self._hdr(404, "text/plain", 0)
    def _static(self):
        p = os.path.normpath(os.path.join(root, self.path.split("?")[0].lstrip("/") or "test/index.html"))
        return p if p.startswith(root) and os.path.isfile(p) else None
    def do_GET(self):
        if self.path.startswith("/model.gguf"):
            m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            a = int(m.group(1)) if m else 0
            b = int(m.group(2)) if m and m.group(2) else size - 1
            with open(model, "rb") as f:
                f.seek(a); data = f.read(b - a + 1)
            self._hdr(206 if m else 200, "application/octet-stream", len(data), [("Content-Range", f"bytes {a}-{b}/{size}"), ("ETag", f'"{size}"')])
            return self.wfile.write(data)
        p = self._static()
        if not p:
            return self._hdr(404, "text/plain", 0)
        data = open(p, "rb").read()
        self._hdr(200, TYPES.get(os.path.splitext(p)[1], "application/octet-stream"), len(data))
        self.wfile.write(data)
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        if self.path == "/result":
            open(out, "w").write(body)
            r = json.loads(body)
            print("RESULT saved to", out, "| error:" if "error" in r else "", r.get("error", ""))
            for t in r.get("turns", []):
                print(f"  turn: prompt {t['usage']['prompt_tokens']} cached {t['usage']['cached_tokens']} | ttft {t['timings']['ttft_ms']:.0f} ms | "
                      f"prefill {t['timings'].get('prefill_tokens_per_second', 0):.0f} tok/s | decode {t['timings']['tokens_per_second']:.1f} tok/s | {t['finish_reason']}")
            if r.get("reload"): print("  reload from cache:", r["reload"])
            if r.get("info"): print("  gpu buffers (engine):", round(r["info"]["vram_bytes"] / 1e6), "MB")
        else:
            print("page:", body)
        self._hdr(200, "text/plain", 2); self.wfile.write(b"ok")

print(f"serving {root} and {model} ({size / 1e6:.0f} MB) on http://127.0.0.1:{port}/test/index.html")
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
