// The browser-runtime scenario, shared by the Deno run and the Chromium page: load the GGUF from the test
// server, run a two-turn FHIR tool-calling exchange (the second turn reuses the first turn's KV prefix), and
// report timings, memory and the raw ids for a parity check against the native runtime.
import { Lfm3ForCausalLM } from '../js/lfm3.js';

const TOOLS = [{ type: 'function', function: { name: 'fhir_search', description: 'Search the patient record (FHIR R4). Returns matching resources as JSON.',
  parameters: { type: 'object', properties: { resource_type: { type: 'string', description: 'e.g. Observation, Condition, MedicationRequest' },
    code: { type: 'string', description: 'LOINC / SNOMED / RxNorm code or text' }, date_from: { type: 'string' }, max_results: { type: 'integer' } },
    required: ['resource_type'] } } }];
const SYSTEM = 'You are a clinical assistant with read access to one patient record. Use fhir_search to look things up. Cite resource ids.';

export async function runScenario(base, opts = {}) {
  // count network requests through the demo's `fetch` option (the second load should come from IndexedDB)
  const net = { requests: 0, bytes: 0 };
  const countingFetch = async (url, init) => { const r = await fetch(url, init); net.requests++; net.bytes += Number(r.headers.get('content-length') || 0) * (init?.method === 'HEAD' ? 0 : 1); return r; };
  const t0 = performance.now();
  const progress = { bytes: 0, tensors: 0, other: 0, max_gap_ms: 0, last_bytes: 0 }; let lastEv = performance.now();
  const model = await Lfm3ForCausalLM.from_pretrained(`${base}/model.gguf`, { maxLength: opts.maxLength ?? 16384, cache: opts.cache ?? true,
    fetch: countingFetch, onProgress: (p) => {
      const now = performance.now(); progress.max_gap_ms = Math.max(progress.max_gap_ms, now - lastEv); lastEv = now;
      if (p.kind === 'bytes') { progress.bytes++; progress.last_bytes = p.loaded; if (progress.bytes % 25 === 0) opts.log?.(p.message); }
      else if (p.kind === 'tensors') progress.tensors++; else { progress.other++; opts.log?.(`${p.status} ${p.message ?? ''}`); } } });
  const firstLoad = { ...net };
  const load_ms = performance.now() - t0;
  // sanity first, as the demo's quick check does: a fresh session, thinking off, greedy, 40 tokens
  let sanity = null;
  {
    const sess = model.create_session();
    const t = sess.generate([{ role: 'system', content: 'You are a helpful assistant.' }, { role: 'user', content: 'What is 2+2?' }],
      { enable_thinking: false, max_new_tokens: 40, temperature: 0, repetition_penalty: 1.1 });
    for await (const _ of t) {}
    const r = await t.result;
    sanity = { text: r.message.content, finish_reason: r.finish_reason, turn: { finish_reason: r.finish_reason, usage: r.usage, timings: r.timings,
      events: {}, message: r.message, debug: r._debug, sanity: true } };
    await sess.dispose();
  }
  const session = model.create_session();
  const gen = { tools: TOOLS, enable_thinking: true, max_new_tokens: opts.maxNew ?? 256, temperature: 0, top_k: 50, seed: 42, repetition_penalty: 1.1 };
  const messages = [{ role: 'system', content: SYSTEM }, { role: 'user', content: 'What was my most recent hemoglobin A1c, and is it above the diabetes threshold?' }];
  const turns = [];
  const run = async (msgs) => {
    const ev = { reasoning: 0, text: 0, tool_call: 0, prefill: 0 };
    const turn = session.generate(msgs, gen);
    for await (const e of turn) ev[e.type] = (ev[e.type] || 0) + 1;
    const r = await turn.result;
    turns.push({ finish_reason: r.finish_reason, usage: r.usage, timings: r.timings, events: ev, message: r.message, debug: r._debug });
    return r;
  };
  turns.push(sanity.turn); delete sanity.turn;
  const r1 = await run(messages);
  const call = r1.message.tool_calls?.[0];
  messages.push(r1.message);
  messages.push({ role: 'tool', tool_call_id: call?.id ?? 'call_0', content: JSON.stringify({ resourceType: 'Bundle', total: 1, entry: [{ resource: {
    resourceType: 'Observation', id: 'obs-a1c-2026-09-14', status: 'final', code: { coding: [{ system: 'http://loinc.org', code: '4548-4', display: 'Hemoglobin A1c' }] },
    effectiveDateTime: '2026-09-14', valueQuantity: { value: 7.1, unit: '%' } } }] }) });
  await run(messages);
  const info = model.deviceInfo();
  // cancel: a fresh question, cancelled after a few streamed events; the result must resolve as 'cancelled'
  let cancel = null;
  {
    const turn = session.generate([{ role: 'user', content: 'List every medication I have ever been prescribed, with dates.' }], { ...gen, max_new_tokens: 512 });
    let n = 0;
    try {
      for await (const e of turn) { if (e.type === 'reasoning' || e.type === 'text') { if (++n === 5) turn.cancel(); } }
      const r = await turn.result;
      cancel = { finish_reason: r.finish_reason, completion_tokens: r.usage.completion_tokens, resolved: true };
    } catch (e) { cancel = { resolved: false, error: String(e) }; }
  }
  // the session still works after a cancel, and reuses its prefix
  const after = await (async () => { const t = session.generate(messages, gen); for await (const _ of t) {} const r = await t.result;
    return { finish_reason: r.finish_reason, cached_tokens: r.usage.cached_tokens, prompt_tokens: r.usage.prompt_tokens }; })();
  // long context: a ~10k-token tool-style payload (synthetic lab history) in one user turn -> TTFT at length
  let long = null;
  if ((opts.longObs ?? 110) > 0) {
    const entry = (i) => ({ resource: { resourceType: 'Observation', id: `obs-${1000 + i}`, status: 'final',
      code: { coding: [{ system: 'http://loinc.org', code: ['4548-4', '2345-7', '2160-0', '718-7', '6690-2'][i % 5],
        display: ['Hemoglobin A1c', 'Glucose', 'Creatinine', 'Hemoglobin', 'Leukocytes'][i % 5] }] },
      effectiveDateTime: `20${16 + (i % 10)}-${String(1 + (i % 12)).padStart(2, '0')}-${String(1 + (i * 7) % 28).padStart(2, '0')}`,
      valueQuantity: { value: Math.round((5 + ((i * 37) % 100) / 10) * 10) / 10, unit: ['%', 'mg/dL', 'mg/dL', 'g/dL', '10*3/uL'][i % 5] },
      referenceRange: [{ low: { value: [4, 70, 0.6, 12, 4][i % 5] }, high: { value: [5.6, 99, 1.3, 16, 11][i % 5] } }] } });
    const bundle = JSON.stringify({ resourceType: 'Bundle', total: opts.longObs ?? 110, entry: Array.from({ length: opts.longObs ?? 110 }, (_, i) => entry(i)) });
    const t = session.generate([{ role: 'system', content: SYSTEM }, { role: 'user', content: `Here is my full lab history:\n${bundle}\nWhich of these results were out of range most recently?` }],
      { ...gen, tools: undefined, max_new_tokens: 64 });
    const ev = { reasoning: 0, text: 0, tool_call: 0 };
    for await (const e of t) ev[e.type] = (ev[e.type] || 0) + 1;
    const r = await t.result;
    turns.push({ finish_reason: r.finish_reason, usage: r.usage, timings: r.timings, events: ev, message: r.message, debug: r._debug, long: true });
    long = { prompt_tokens: r.usage.prompt_tokens, cached_tokens: r.usage.cached_tokens, ttft_ms: r.timings.ttft_ms, prefill_tok_s: r.timings.prefill_tokens_per_second };
  }
  // per-kernel GPU time inside the browser (null if the adapter has no timestamp-query)
  let profile = null;
  try { profile = { decode: await model.profile(), prefill: await model.profile({ prefill: true }) }; } catch (e) { profile = { error: String(e) }; }
  await session.dispose(); await model.dispose();
  // second load: from the IndexedDB range cache
  let reload = null;
  if (opts.cache ?? true) {
    const before = { ...net }; const t1 = performance.now();
    const m2 = await Lfm3ForCausalLM.from_pretrained(`${base}/model.gguf`, { maxLength: opts.maxLength ?? 16384, cache: true, fetch: countingFetch });
    reload = { load_ms: performance.now() - t1, requests: net.requests - before.requests, bytes: net.bytes - before.bytes };
    await m2.dispose();
  }
  const storage = await navigator.storage?.estimate?.().catch(() => null);
  return { load_ms, progress, sanity, profile, info, turns, long, cancel, after_cancel: after, first_load: firstLoad, reload, storage_usage_mb: storage ? storage.usage / 1e6 : null,
           memory: globalThis.performance?.memory ? { js_heap_mb: performance.memory.usedJSHeapSize / 1e6 } : null };
}
