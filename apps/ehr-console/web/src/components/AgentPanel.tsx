import { useEffect, useMemo, useRef, useState } from "react";
import { titleCase } from "../format";
import { api, closeTrace, get, openChart, openTrace, refreshTraceList, set, setLiveTrace, useStore } from "../store";
import type { Endpoint, TaskItem, TraceMeta } from "../types";
import { TraceDetail } from "./TraceDetail";

// ---- Trace browser -----------------------------------------------------------------------------

const ITEM_H = 50;

function TraceList({ rows }: { rows: TraceMeta[] }) {
  const el = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, h: 600 });
  useEffect(() => {
    if (!el.current) return;
    const ro = new ResizeObserver(() => el.current && setView((v) => ({ ...v, h: el.current!.clientHeight })));
    ro.observe(el.current);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    el.current?.scrollTo({ top: 0 });
  }, [rows]);
  const first = Math.max(0, Math.floor(view.top / ITEM_H) - 6);
  const last = Math.min(rows.length, Math.ceil((view.top + view.h) / ITEM_H) + 6);
  return (
    <div className="tl" ref={el} onScroll={(e) => setView((v) => ({ ...v, top: (e.target as HTMLDivElement).scrollTop }))}>
      {rows.length === 0 && <div className="empty">No traces match these filters.</div>}
      <div style={{ height: rows.length * ITEM_H, position: "relative" }}>
        {rows.slice(first, last).map((t, i) => (
          <div key={t.id} className="tl-item" style={{ transform: `translateY(${(first + i) * ITEM_H}px)` }} onClick={() => openTrace(t.id)}>
            <span className={`dot-outcome ${t.ungraded ? "na" : t.strict ? "pass" : "fail"}`} title={t.ungraded ? "Not graded" : t.strict ? "Strict pass" : "Fail"} />
            <div className="tl-main">
              <div className="tl-top">
                <b>{titleCase(t.subtype || t.family)}</b>
                <span className="grow" />
                {t.unopenedNext && <span className="tag bad" title="Stopped with an unopened next page">next ✗</span>}
                {(t.errors ?? 0) > 0 && <span className="tag warn" title="Tool errors">{t.errors} err</span>}
                <span className="dim">{t.calls ?? 0} calls</span>
              </div>
              <div className="tl-sub">
                <span className="tl-model">{t.model}</span>
                <span className="dim">
                  {t.profile} · {t.suiteLabel}
                  {t.harness === "pi_bash_v2" ? " · bash" : ""}
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function Select({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <label className="fsel">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All</option>
        {options.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </label>
  );
}

function TraceBrowser() {
  const all = useStore((s) => s.traceList);
  const patientId = useStore((s) => s.patientId);
  const patientName = useStore((s) => s.chart?.patient.name);
  const [f, setF] = useState({ suite: "", model: "", family: "", harness: "", outcome: "", q: "", mine: false });
  const facet = (key: "suiteLabel" | "model" | "family") => [...new Set(all.map((t) => t[key]))].filter(Boolean).sort();
  const rows = useMemo(() => {
    const q = f.q.trim().toLowerCase();
    return all.filter(
      (t) =>
        (!f.suite || t.suiteLabel === f.suite) &&
        (!f.model || t.model === f.model) &&
        (!f.family || t.family === f.family) &&
        (!f.harness || t.harness === f.harness) &&
        (!f.outcome || (f.outcome === "pass" ? t.strict === true : t.strict !== true && !t.ungraded)) &&
        (!f.mine || t.patientId === patientId) &&
        (!q || `${t.prompt} ${t.taskId} ${t.subtype} ${(t.failure ?? []).join(" ")}`.toLowerCase().includes(q)),
    );
  }, [all, f, patientId]);
  const graded = rows.filter((t) => !t.ungraded);
  const pass = graded.filter((t) => t.strict).length;
  return (
    <div className="browser">
      <div className="filters">
        <Select label="Suite" value={f.suite} options={facet("suiteLabel")} onChange={(v) => setF({ ...f, suite: v })} />
        <Select label="Model" value={f.model} options={facet("model")} onChange={(v) => setF({ ...f, model: v })} />
        <Select label="Task family" value={f.family} options={facet("family")} onChange={(v) => setF({ ...f, family: v })} />
        <label className="fsel">
          <span>Harness</span>
          <select value={f.harness} onChange={(e) => setF({ ...f, harness: e.target.value })}>
            <option value="">All</option>
            <option value="budget_fold_v3">Tool calls</option>
            <option value="pi_bash_v2">Bash CLI</option>
          </select>
        </label>
        <div className="seg wide">
          {[["", "All"], ["pass", "Pass"], ["fail", "Fail"]].map(([k, label]) => (
            <button key={k} className={f.outcome === k ? "on" : ""} onClick={() => setF({ ...f, outcome: k })}>
              {label}
            </button>
          ))}
        </div>
        <input className="filter" placeholder="Search question, task id, failure reason" value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} />
        <label className="check">
          <input type="checkbox" checked={f.mine} onChange={(e) => setF({ ...f, mine: e.target.checked })} /> Only {patientName ?? "this patient"}
        </label>
      </div>
      <div className="tally">
        <b>{rows.length.toLocaleString()}</b> traces
        {graded.length > 0 && (
          <>
            {" "}· strict pass <b>{((100 * pass) / graded.length).toFixed(1)}%</b> ({pass}/{graded.length})
            <span className="bar">
              <i style={{ width: `${(100 * pass) / graded.length}%` }} />
            </span>
          </>
        )}
      </div>
      <TraceList rows={rows} />
    </div>
  );
}

// ---- Live runs ---------------------------------------------------------------------------------

const REFERENCE = "__reference__";
const CUSTOM = "__custom__";

function LivePanel() {
  const dataset = useStore((s) => s.dataset);
  const patientId = useStore((s) => s.patientId);
  const chartKey = useStore((s) => s.chartKey);
  const patientName = useStore((s) => s.chart?.patient.name);
  const trace = useStore((s) => (s.liveActive ? s.trace : null));
  const profiles = useStore((s) => s.meta?.profiles ?? ["hapi-stock"]);
  const [endpoints, setEndpoints] = useState<Endpoint[] | null>(null);
  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [form, setForm] = useState({ endpoint: "", model: "", baseUrl: "http://127.0.0.1:8000/v1", apiKey: "", profile: "hapi-stock", source: "task", taskId: "", question: "" });
  const [status, setStatus] = useState<{ phase: string; note: string } | null>(null);
  const abort = useRef<AbortController | null>(null);
  const running = !!status && !["done", "failed", "error"].includes(status.phase);

  const probe = () =>
    api.get<Endpoint[]>("live/endpoints").then((eps) => {
      setEndpoints(eps);
      setForm((f) => (f.endpoint ? f : { ...f, endpoint: eps.find((e) => e.reachable)?.name ?? REFERENCE }));
    });
  useEffect(() => {
    probe();
  }, []);
  useEffect(() => {
    if (!patientId) return;
    api.get<TaskItem[]>("tasks", { dataset, patient: patientId }).then((t) => {
      setTasks(t);
      setForm((f) => ({ ...f, taskId: t.find((x) => x.id === f.taskId)?.id ?? t.find((x) => x.chartKey === get().chartKey)?.id ?? t[0]?.id ?? "" }));
    });
  }, [dataset, patientId]);

  const ep = endpoints?.find((e) => e.name === form.endpoint);
  const task = tasks.find((t) => t.id === form.taskId);
  const reference = form.endpoint === REFERENCE;
  const anyReachable = endpoints?.some((e) => e.reachable);

  async function start() {
    if (!patientId) return;
    const useTask = form.source === "task" || reference;
    const key = useTask && task ? task.chartKey : chartKey!;
    if (useTask && task && task.chartKey !== chartKey) await openChart(task.chartKey, patientId);
    closeTrace();
    setStatus({ phase: "starting", note: "Starting episode…" });
    const ctrl = new AbortController();
    abort.current = ctrl;
    const body = {
      dataset, patientId, chartKey: key, profile: form.profile,
      mode: reference ? "reference" : "llm",
      taskId: useTask ? form.taskId : "",
      question: useTask ? "" : form.question,
      endpoint: form.endpoint === CUSTOM ? "" : form.endpoint,
      baseUrl: form.endpoint === CUSTOM ? form.baseUrl : "",
      apiKey: form.endpoint === CUSTOM ? form.apiKey : "",
      model: form.model,
    };
    try {
      const res = await fetch("/api/live/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal });
      const reader = res.body!.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const chunk = buf.slice(0, cut);
          buf = buf.slice(cut + 2);
          const data = chunk.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n");
          if (!data) continue;
          const ev = JSON.parse(data);
          if (ev.trace) setLiveTrace(ev.trace, ev.exposure ?? []);
          setStatus({ phase: ev.phase, note: ev.note });
        }
      }
      refreshTraceList();
    } catch (e) {
      setStatus({ phase: "error", note: ctrl.signal.aborted ? "Stopped." : `Run failed: ${(e as Error).message}` });
    }
  }

  return (
    <div className="live">
      <div className="live-form">
        <div className="row2">
          <label className="fsel">
            <span>Model endpoint</span>
            <select value={form.endpoint} onChange={(e) => setForm({ ...form, endpoint: e.target.value, model: "" })}>
              {(endpoints ?? []).map((e) => (
                <option key={e.name} value={e.name}>
                  {e.reachable ? "● " : "○ "}
                  {e.name}
                  {e.reachable ? "" : " (not reachable)"}
                </option>
              ))}
              <option value={CUSTOM}>Custom OpenAI-compatible endpoint…</option>
              <option value={REFERENCE}>Scripted reference plan (no model)</option>
            </select>
          </label>
          <label className="fsel">
            <span>Server profile</span>
            <select value={form.profile} onChange={(e) => setForm({ ...form, profile: e.target.value })}>
              {profiles.map((p) => (
                <option key={p}>{p}</option>
              ))}
            </select>
          </label>
        </div>
        {form.endpoint === CUSTOM && (
          <div className="row2">
            <label className="fsel">
              <span>Base URL</span>
              <input value={form.baseUrl} onChange={(e) => setForm({ ...form, baseUrl: e.target.value })} placeholder="http://127.0.0.1:8000/v1" />
            </label>
            <label className="fsel">
              <span>API key (kept in memory for this run only)</span>
              <input type="password" autoComplete="off" value={form.apiKey} onChange={(e) => setForm({ ...form, apiKey: e.target.value })} placeholder="optional" />
            </label>
          </div>
        )}
        {!reference && (
          <label className="fsel">
            <span>Model</span>
            {ep?.models.length ? (
              <select value={form.model || ep.model || ep.models[0]} onChange={(e) => setForm({ ...form, model: e.target.value })}>
                {ep.models.map((m) => (
                  <option key={m} value={m}>{m.split("/").pop()}</option>
                ))}
              </select>
            ) : (
              <input value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })} placeholder={ep?.model || "served model name (blank = ask the endpoint)"} />
            )}
          </label>
        )}
        {endpoints && !anyReachable && form.endpoint !== CUSTOM && (
          <div className="info">
            <b>No model endpoint is reachable.</b> Start one, then <button className="link" onClick={probe}>check again</button>:
            <pre>{`vllm serve <model> --port 8000 --enable-auto-tool-choice --tool-call-parser <parser>\nllama-server -m <model.gguf> --jinja --port 8080`}</pre>
            Or set <span className="mono">EHRC_LLM_BASE_URL</span> / <span className="mono">EHRC_LLM_API_KEY</span> / <span className="mono">EHRC_LLM_MODEL</span>, or add an entry to <span className="mono">config.local.toml</span>. Until then the scripted reference plan drives the same environment without a model.
          </div>
        )}
        {!reference && (
          <div className="seg wide">
            <button className={form.source === "task" ? "on" : ""} onClick={() => setForm({ ...form, source: "task" })}>
              Benchmark task (graded)
            </button>
            <button className={form.source === "free" ? "on" : ""} onClick={() => setForm({ ...form, source: "free" })}>
              Free-form question
            </button>
          </div>
        )}
        {form.source === "task" || reference ? (
          <>
            <label className="fsel">
              <span>Task for {patientName ?? "this patient"}</span>
              <select value={form.taskId} onChange={(e) => setForm({ ...form, taskId: e.target.value })}>
                {tasks.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.suiteLabel} · {titleCase(t.subtype || t.family)}
                    {t.writeEnabled ? " · writes" : ""}
                  </option>
                ))}
              </select>
            </label>
            {task && <p className="task-prompt">{task.prompt}</p>}
          </>
        ) : (
          <textarea rows={3} placeholder={`Ask about ${patientName ?? "this patient"}'s chart, for example: what was the most recent potassium and when was it drawn?`} value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })} />
        )}
        <div className="run-row">
          {running ? (
            <button className="btn stop" onClick={() => abort.current?.abort()}>
              Stop
            </button>
          ) : (
            <button className="btn primary" onClick={start} disabled={!patientId || ((form.source === "task" || reference) ? !form.taskId : !form.question.trim())}>
              {reference ? "Run reference plan" : "Run query"}
            </button>
          )}
          <span className="dim small">The agent uses the benchmark's own tools against the fhir-env runtime. Finished runs are saved under Traces → Live runs.</span>
        </div>
      </div>
      {trace ? <TraceDetail trace={trace} status={status ?? undefined} /> : status ? <div className={`live-status ${status.phase}`}>{status.note}</div> : null}
    </div>
  );
}

// ---- Panel -------------------------------------------------------------------------------------

export function AgentPanel() {
  const tab = useStore((s) => s.panelTab);
  const trace = useStore((s) => s.trace);
  const count = useStore((s) => s.traceList.length);
  const liveActive = useStore((s) => s.liveActive);
  const stored = trace && !liveActive ? trace : null;
  return (
    <aside className="agent">
      <div className="agent-tabs">
        <span className="agent-title">Agent workspace</span>
        <button className={tab === "traces" ? "on" : ""} onClick={() => set({ panelTab: "traces" })}>
          Traces <span className="count">{count.toLocaleString()}</span>
        </button>
        <button className={tab === "live" ? "on" : ""} onClick={() => set({ panelTab: "live" })}>
          Live query
        </button>
      </div>
      {tab === "traces" ? (
        stored ? (
          <div className="agent-body">
            <div className="crumb">
              <button className="link" onClick={closeTrace}>
                ‹ All traces
              </button>
              <span className="mono dim">{stored.taskId}</span>
            </div>
            <TraceDetail trace={stored} />
          </div>
        ) : (
          <TraceBrowser />
        )
      ) : (
        <div className="agent-body">
          <LivePanel />
        </div>
      )}
    </aside>
  );
}
