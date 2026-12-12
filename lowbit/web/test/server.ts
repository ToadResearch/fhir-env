// Static server for the browser test: the page, the wasm package, and one GGUF at /model.gguf with HTTP Range
// support (as Hugging Face serves it). POST /result stores the page's JSON report and stops the server.
// usage: deno run -A server.ts <web-dir> <model.gguf> <port> <out.json>
const [root, model, portArg, out] = Deno.args;
const port = Number(portArg);
const types: Record<string, string> = { js: "text/javascript", mjs: "text/javascript", wasm: "application/wasm", html: "text/html", json: "application/json" };
const size = (await Deno.stat(model)).size;
const ac = new AbortController();
// FAULT=1: deterministic network faults on Range requests (by request count k) to test the loader's recovery:
// 200 full file ignoring Range, short body then close, reset mid-body, stall forever mid-body, a run of 503s.
const FAULT = Deno.env.get("FAULT") === "1";
let k = 0;
const faults: Record<string, number> = {};
Deno.serve({ port, hostname: "127.0.0.1", signal: ac.signal, onListen: () => console.log(`listening ${port}`) }, async (req) => {
  const url = new URL(req.url);
  if (req.method === "POST" && url.pathname === "/result") {
    await Deno.writeTextFile(out, await req.text());
    setTimeout(() => ac.abort(), 100);
    return new Response("ok");
  }
  if (url.pathname === "/log") { console.log("page:", await req.text()); return new Response("ok"); }
  const cors = { "access-control-allow-origin": "*", "access-control-expose-headers": "content-range, content-length, etag" };
  if (url.pathname === "/model.gguf") {
    const etag = `"${size}"`;
    if (req.method === "HEAD") return new Response(null, { headers: { ...cors, "content-length": String(size), "accept-ranges": "bytes", etag } });
    const m = /bytes=(\d+)-(\d*)/.exec(req.headers.get("range") || "");
    if (FAULT && m) {
      k++;
      const kind = k >= 20 && k <= 22 ? "503" : k % 29 === 3 ? "stall" : k % 7 === 1 ? "full200" : k % 7 === 5 ? "short" : k % 11 === 7 ? "reset" : null;
      if (kind) {
        faults[kind] = (faults[kind] || 0) + 1; console.log(`fault ${kind} k=${k} ${m[0]} ${JSON.stringify(faults)}`);
        if (kind === "503") return new Response("busy", { status: 503, headers: cors });
        const start = Number(m[1]), end = m[2] ? Number(m[2]) : size - 1;
        const from = kind === "full200" ? 0 : start, to = kind === "full200" ? size - 1 : end;
        const half = Math.floor((to - from + 1) / 2);
        const body = new ReadableStream({ async start(c) {
          const f = await Deno.open(model); await f.seek(from, Deno.SeekMode.Start);
          let sent = 0; const lim = kind === "full200" ? to - from + 1 : half;
          while (sent < lim) { const b = new Uint8Array(Math.min(1 << 20, lim - sent)); const r = await f.read(b); if (r === null) break; c.enqueue(b.subarray(0, r)); sent += r; }
          f.close();
          if (kind === "stall") return;                   // never close: the reader must time out
          if (kind === "reset") { c.error(new Error("reset")); return; }
          c.close();                                       // full200: whole file; short: half, no length header
        } });
        const h: Record<string, string> = { ...cors, etag: `"${size}"` };
        if (kind === "full200") h["content-length"] = String(size); else h["content-range"] = `bytes ${start}-${end}/${size}`;
        return new Response(body, { status: kind === "full200" ? 200 : 206, headers: h });
      }
    }
    const f = await Deno.open(model);
    const start = m ? Number(m[1]) : 0, end = m && m[2] ? Number(m[2]) : size - 1;
    const buf = new Uint8Array(end - start + 1);
    await f.seek(start, Deno.SeekMode.Start);
    let n = 0; while (n < buf.length) { const r = await f.read(buf.subarray(n)); if (r === null) break; n += r; }
    f.close();
    return new Response(buf, { status: m ? 206 : 200, headers: { ...cors, "content-length": String(buf.length), "content-range": `bytes ${start}-${end}/${size}`, etag } });
  }
  const path = `${root}${url.pathname === "/" ? "/test/index.html" : url.pathname}`;
  try {
    const body = await Deno.readFile(path);
    return new Response(body, { headers: { ...cors, "content-type": types[path.split(".").pop()!] || "application/octet-stream" } });
  } catch { return new Response("not found", { status: 404 }); }
}).finished.then(() => Deno.exit(0));
