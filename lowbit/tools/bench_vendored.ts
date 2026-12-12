// Decode benchmark of the demo's vendored WebGPU runtime (webml-community LFM3, Apache-2.0), headless in Deno
// (wgpu over Vulkan/Metal), for a same-GPU comparison with lfm3-webgpu.
// usage: deno run --unstable-webgpu -A bench_vendored.ts RUNTIME_DIR model.gguf [gen=128]
// Same file-backed fetch as fhir-agent-demo src/model/model.ts (local GGUF, byte ranges, no cache).
const [dir, path, genArg] = Deno.args;
const gen = Number(genArg ?? 128);
const mod = await import(`file://${dir}/Lfm3ForCausalLM.js`);
const Lfm3 = mod.default ?? mod.Lfm3ForCausalLM;
const file = new Blob([await Deno.readFile(path)]);
const tag = `"${file.size}"`;
const fetchFile = async (_input: string, init: RequestInit = {}): Promise<Response> => {
  if ((init.method ?? "GET").toUpperCase() === "HEAD") {
    return new Response(null, { status: 200, headers: { "content-length": String(file.size), "accept-ranges": "bytes", etag: tag } });
  }
  const m = /bytes=(\d+)-(\d*)/.exec(new Headers(init.headers).get("range") || "");
  if (m) {
    const start = Number(m[1]);
    const end = Math.min(m[2] ? Number(m[2]) : file.size - 1, file.size - 1);
    return new Response(file.slice(start, end + 1), {
      status: 206,
      headers: { "content-range": `bytes ${start}-${end}/${file.size}`, "content-length": String(end - start + 1), etag: tag },
    });
  }
  return new Response(file, { status: 200, headers: { "content-length": String(file.size), etag: tag } });
};
const t0 = performance.now();
const model = await Lfm3.from_pretrained(`https://local-file.invalid/${encodeURIComponent(path.split("/").pop()!)}`,
  { fetch: fetchFile, cache: false, maxLength: 4096, onProgress: () => {} });
const loadS = (performance.now() - t0) / 1000;
const session = model.create_session();
const runs = [];
for (let rep = 0; rep < 2; rep++) {
  session.reset();
  const turn = session.generate([{ role: "user", content: "Write a detailed, long story about a hospital night shift." }],
    { max_new_tokens: gen, min_tokens: gen, temperature: 0, enable_thinking: false });
  for await (const _ of turn) { /* drain */ }
  const r = await turn.result;
  runs.push({ timings: r.timings, usage: r.usage });
}
console.log(JSON.stringify({ model: path.split("/").pop(), runtime: "vendored lfm3-webgpu-pi", load_s: loadS, runs }));
await model.dispose();
