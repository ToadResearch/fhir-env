// Run the scenario in Deno (WebGPU via wgpu): deno run -A --unstable-webgpu deno-run.mjs http://127.0.0.1:PORT out.json
import { runScenario } from './scenario.mjs';
const [base, out] = Deno.args;
const r = await runScenario(base, { cache: false, log: (m) => console.log(m) });
r.runtime = 'deno'; r.deno = Deno.version;
await Deno.writeTextFile(out, JSON.stringify(r, null, 1));
console.log(JSON.stringify(r.turns.map((t) => ({ finish: t.finish_reason, usage: t.usage, timings: t.timings, events: t.events,
  tool_calls: t.message.tool_calls?.map((c) => c.function), content: (t.message.content || '').slice(0, 200) }))));
Deno.exit(0);
