import { useEffect, useMemo, useRef, useState } from "react";
import { AgentPanel } from "./components/AgentPanel";
import { ChartView } from "./components/ChartView";
import { linkClass, touchTitle } from "./components/link";
import { ageAt, fmtDate, latestDate, mrnOf, sex, typeCounts } from "./format";
import { ACTIVITIES, api, boot, focusRefs, focusStep, get, goto, homeOf, loadDataset, openChart, openPatient, selectRef, set, useStore } from "./store";
import type { Row } from "./types";

function TopBar() {
  const meta = useStore((s) => s.meta);
  const dataset = useStore((s) => s.dataset);
  const patients = useStore((s) => s.patients);
  const patientId = useStore((s) => s.patientId);
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const ds = meta?.datasets.find((d) => d.key === dataset);
  useEffect(() => {
    const close = (e: MouseEvent) => box.current && !box.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const shown = patients.filter((p) => `${p.name} ${p.id} ${p.mrn}`.toLowerCase().includes(q.toLowerCase()));
  return (
    <header className="topbar">
      <div className="brand">
        <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden>
          <rect width="16" height="16" rx="3.5" fill="#7fd1c7" />
          <path d="M11.4 5.1A4 4 0 1 0 11.4 10.9" fill="none" stroke="#12303f" strokeWidth="1.9" strokeLinecap="round" />
        </svg>
        <b>Calder</b>
        <span>Chart Console</span>
      </div>
      <div className="picker" ref={box}>
        <button className="picker-btn" onClick={() => setOpen(!open)}>
          Patient list <span className="caret">▾</span>
        </button>
        {open && (
          <div className="popover">
            <input autoFocus placeholder="Search name or ID" value={q} onChange={(e) => setQ(e.target.value)} />
            <div className="pop-list">
              {shown.map((p) => (
                <div key={p.id} className={`pop-row ${p.id === patientId ? "on" : ""}`} onClick={() => (openPatient(p.id), setOpen(false))}>
                  <b>{p.name}</b>
                  <span>{sex(p.gender)}</span>
                  <span className="mono">{p.birthDate}</span>
                  <span className="dim">{p.tasks} tasks</span>
                </div>
              ))}
              {!shown.length && <div className="none">No patients match.</div>}
            </div>
          </div>
        )}
      </div>
      {meta && meta.datasets.length > 1 && (
        <select className="ds" value={dataset} onChange={(e) => loadDataset(e.target.value)} title="Data source">
          {meta.datasets.map((d) => (
            <option key={d.key} value={d.key}>
              {d.label}
            </option>
          ))}
        </select>
      )}
      <span className="grow" />
      {ds && (
        <span className={`data-tag ${ds.restricted ? "restricted" : ""}`} title={ds.notice}>
          {ds.restricted ? "RESTRICTED DATA · LOCAL VIEWING ONLY" : "SYNTHETIC DATA · NOT REAL PATIENTS"}
        </span>
      )}
      <span className="env" title="FHIR search, exposure tracking and grading run in the fhir-env Rust runtime linked into this server">
        <i className={meta?.env.ok ? "led ok" : "led"} /> fhir-env runtime
      </span>
    </header>
  );
}

function Banner() {
  const chart = useStore((s) => s.chart);
  const trace = useStore((s) => s.trace);
  const patients = useStore((s) => s.patients);
  const chartKey = useStore((s) => s.chartKey);
  if (!chart) return <div className="banner empty-banner">No chart open</div>;
  const p = chart.patient;
  const asOf = trace?.asOf ?? latestDate(chart.rows);
  const allergies = chart.rows.filter((r) => r.section === "allergies" && r.status !== "inactive" && r.status !== "entered-in-error" && !r.foreign);
  const variants = patients.find((x) => x.id === p.id)?.charts ?? [];
  const Fact = ({ label, children }: { label: string; children: React.ReactNode }) => (
    <div className="fact">
      <label>{label}</label>
      <span>{children || "—"}</span>
    </div>
  );
  return (
    <div className="banner">
      <div className="who">
        <div className="avatar">{p.name.split(/[ ,]+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("")}</div>
        <div>
          <div className="name">{p.name}</div>
          <div className="sub">
            {sex(p.gender)} · {ageAt(p.birthDate, asOf)} · DOB {p.birthDate}
            {p.deceased && <span className="tag bad">Deceased</span>}
          </div>
        </div>
      </div>
      <Fact label="MRN">
        <span className="mono" title={p.mrn || p.id}>{mrnOf(p.mrn, p.id)}</span>
      </Fact>
      <div className={`fact allergies ${allergies.length ? "has" : ""}`}>
        <label>Allergies</label>
        <span title={allergies.map((a) => `${a.title} (${a.x?.reaction ?? "reaction not recorded"})`).join("\n")}>
          {allergies.length ? allergies.map((a) => a.title).join(", ") : "None recorded"}
        </span>
      </div>
      <Fact label="Location">{p.city}</Fact>
      <Fact label="Language">{p.language}</Fact>
      <Fact label="Chart as of">
        <span className="mono">{asOf}</span>
      </Fact>
      <span className="grow" />
      {variants.length > 1 ? (
        <div className="fact">
          <label>Chart variant</label>
          <select value={chartKey ?? ""} onChange={(e) => (trace ? null : void 0, openChart(e.target.value, p.id))} disabled={!!trace} title={trace ? "Pinned to the chart the open trace ran against" : "Charts the benchmark serves for this patient"}>
            {variants.map((v) => (
              <option key={v.key} value={v.key}>
                {v.label}
              </option>
            ))}
          </select>
        </div>
      ) : null}
      <Fact label="Records">{chart.rows.length.toLocaleString()}</Fact>
    </div>
  );
}

function Nav() {
  const chart = useStore((s) => s.chart);
  const activity = useStore((s) => s.activity);
  const overlay = useStore((s) => s.overlay);
  const hoverRefsSet = useStore((s) => s.hoverRefs);
  const hasTrace = useStore((s) => !!s.trace && s.overlayOn);
  const rowByRef = useStore((s) => s.rowByRef);
  const stats = useMemo(() => {
    const total: Record<string, number> = {};
    const seen: Record<string, number> = {};
    const gold: Record<string, "seen" | "missed"> = {};
    for (const r of chart?.rows ?? []) {
      const [a] = homeOf(r);
      total[a] = (total[a] ?? 0) + 1;
      const t = overlay.get(r.ref);
      if (!t) continue;
      if (t.seen.length) seen[a] = (seen[a] ?? 0) + 1;
      if (t.gold) gold[a] = t.seen.length && gold[a] !== "missed" ? "seen" : "missed";
    }
    return { total, seen, gold };
  }, [chart, overlay]);
  const hot = useMemo(() => {
    const h: Record<string, number> = {};
    hoverRefsSet?.forEach((ref) => {
      const [a] = homeOf(rowByRef.get(ref));
      if (rowByRef.has(ref)) h[a] = (h[a] ?? 0) + 1;
    });
    return h;
  }, [hoverRefsSet, rowByRef]);
  return (
    <nav className="nav">
      <div className="nav-title">Chart</div>
      {ACTIVITIES.map((a) => {
        const n = a.key === "all" ? chart?.rows.length : stats.total[a.key];
        const s = stats.seen[a.key];
        return (
          <button key={a.key} className={`nav-item ${activity === a.key ? "on" : ""} ${hot[a.key] ? "hot" : ""}`} onClick={() => goto(a.key)}>
            <span className="nav-label">{a.label}</span>
            {hot[a.key] ? <span className="nav-hot">{hot[a.key]}</span> : null}
            {hasTrace && stats.gold[a.key] && <i className={`glyph ${stats.gold[a.key] === "seen" ? "g-gold" : "g-missed"}`} title={stats.gold[a.key] === "seen" ? "Gold evidence here, seen" : "Gold evidence here the agent never opened"}>{stats.gold[a.key] === "seen" ? "★" : "☆"}</i>}
            {hasTrace && s ? <span className="nav-seen" title={`${s} records seen by the agent`}>{s}</span> : null}
            {a.key !== "summary" && <span className="nav-count">{n ?? 0}</span>}
          </button>
        );
      })}
    </nav>
  );
}

/** Legend, coverage and the "where did that step land" pills for the open trace. */
function OverlayBar() {
  const trace = useStore((s) => s.trace);
  const overlay = useStore((s) => s.overlay);
  const overlayOn = useStore((s) => s.overlayOn);
  const onlyTouched = useStore((s) => s.onlyTouched);
  const focus = useStore((s) => s.focus);
  const rowByRef = useStore((s) => s.rowByRef);
  const total = useStore((s) => s.chart?.rows.length ?? 0);
  const replay = useStore((s) => s.replay);
  const stats = useMemo(() => {
    let seen = 0;
    overlay.forEach((t, ref) => t.seen.length && rowByRef.has(ref) && seen++);
    return { seen };
  }, [overlay, rowByRef]);
  if (!trace) return null;
  const groups = focus
    ? Object.entries(
        focus.refs.reduce<Record<string, string[]>>((acc, ref) => {
          const row = rowByRef.get(ref);
          const key = row ? homeOf(row)[0] : "not in chart";
          (acc[key] ??= []).push(ref);
          return acc;
        }, {}),
      )
    : [];
  return (
    <div className="overlay-bar">
      <span className="ob-title">Trace overlay</span>
      <label className="check">
        <input type="checkbox" checked={overlayOn} onChange={(e) => set({ overlayOn: e.target.checked })} /> Show
      </label>
      <label className="check">
        <input type="checkbox" checked={onlyTouched} onChange={(e) => set({ onlyTouched: e.target.checked })} /> Only touched
      </label>
      <span className="legend">
        <i className="sw lk-seen" /> seen
        <i className="sw lk-cited" /> cited
        <i className="sw lk-gold" /> gold, seen
        <i className="sw lk-missed" /> gold, never opened
        <i className="sw lk-trap" /> trap cited
      </span>
      <span className="ob-cov" title={replay?.available ? "Exact: recovered by replaying the trace through the fhir-env runtime" : "From the recorded tool output"}>
        Agent saw <b>{stats.seen}</b> of {total.toLocaleString()} records{replay?.available ? " · exact" : ""}
      </span>
      {focus && (
        <span className="ob-focus">
          <b>{focus.label}</b>
          {groups.length === 0 && <span className="dim">touched no chart records</span>}
          {groups.map(([key, refs]) =>
            key === "not in chart" ? (
              <span key={key} className="pill off" title={refs.join("\n")}>{refs.length} not in this chart</span>
            ) : (
              <button key={key} className="pill" onClick={() => focusRefs(focus.refs, focus.label, refs[0])}>
                {ACTIVITIES.find((a) => a.key === key)?.label ?? key} {refs.length}
              </button>
            ),
          )}
        </span>
      )}
    </div>
  );
}

function Drawer() {
  const ref = useStore((s) => s.selectedRef);
  const chartKey = useStore((s) => s.chartKey);
  const row = useStore((s) => (ref ? s.rowByRef.get(ref) : undefined));
  const touch = useStore((s) => (ref ? s.overlay.get(ref) : undefined));
  const trace = useStore((s) => s.trace);
  const [detail, setDetail] = useState<{ json: string; text: string | null } | null>(null);
  useEffect(() => {
    setDetail(null);
    if (!ref || !chartKey) return;
    let live = true;
    api.get<{ json: string; text: string | null }>("resource", { key: chartKey, ref }).then((d) => live && setDetail(d)).catch(() => live && setDetail({ json: "Not available", text: null }));
    return () => {
      live = false;
    };
  }, [ref, chartKey]);
  if (!ref || !row) return null;
  const steps = touch ? [...new Set([...touch.requested, ...touch.seen, ...touch.mentioned])].sort((a, b) => a - b) : [];
  const jump = (target: string) => get().rowByRef.has(target) && (focusRefs([target], "Linked record", target), selectRef(target));
  return (
    <section className="drawer">
      <header>
        <span className={`sw ${trace ? linkClass(touch) : "lk-none"}`} />
        <b>{row.title}</b>
        <span className="mono dim">{row.ref}</span>
        <span className="grow" />
        <button className="x" onClick={() => selectRef(null)} aria-label="Close">
          ✕
        </button>
      </header>
      <div className="drawer-body">
        <div className="drawer-side">
          <dl>
            <dt>Resource</dt>
            <dd>{row.type}</dd>
            <dt>Date</dt>
            <dd className="mono">{fmtDate(row.date, true) || "—"}</dd>
            <dt>Status</dt>
            <dd>{row.status || "—"}</dd>
            {row.value && (
              <>
                <dt>Value</dt>
                <dd>
                  {row.value} {row.unit}
                </dd>
              </>
            )}
            {row.enc && (
              <>
                <dt>Encounter</dt>
                <dd>
                  <button className="link mono" onClick={() => jump(row.enc!)}>{row.enc.split("/")[1].slice(0, 18)}…</button>
                </dd>
              </>
            )}
            {row.foreign && (
              <>
                <dt>Subject</dt>
                <dd className="bad">{row.foreign} (not this patient)</dd>
              </>
            )}
          </dl>
          <h4>Trace steps that touched this record</h4>
          {!trace ? (
            <p className="dim">Open a trace or run a query to see which steps touched this record.</p>
          ) : !touch ? (
            <p className="dim">The agent never touched this record.</p>
          ) : (
            <>
              <p className="touch-note">{touchTitle(touch)}</p>
              <div className="step-links">
                {steps.map((n) => {
                  const step = trace.steps.find((s) => s.n === n);
                  const how = touch.requested.includes(n) ? "requested" : touch.seen.includes(n) ? "returned" : "referenced";
                  return (
                    <button key={n} className="step-link" onClick={() => focusStep(n)}>
                      <span className="chip-step">{n}</span>
                      <span className="how">{how}</span>
                      <span className="mono">{step?.tool}</span>
                      <span className="mono dim ell">{step?.label}</span>
                    </button>
                  );
                })}
              </div>
            </>
          )}
        </div>
        <pre className="json">{detail ? (detail.text ? `${detail.json}\n\n— decoded text —\n${detail.text}` : detail.json) : "Loading…"}</pre>
      </div>
    </section>
  );
}

export function App() {
  const error = useStore((s) => s.error);
  const width = useStore((s) => s.panelWidth);
  const activity = useStore((s) => s.activity);
  const count = useStore((s) => s.chart?.rows.length);
  useEffect(() => {
    boot();
  }, []);
  const drag = (e: React.MouseEvent) => {
    e.preventDefault();
    const move = (ev: MouseEvent) => set({ panelWidth: Math.min(Math.max(window.innerWidth - ev.clientX, 360), Math.max(360, window.innerWidth - 620)) });
    const up = () => (document.removeEventListener("mousemove", move), document.removeEventListener("mouseup", up));
    document.addEventListener("mousemove", move);
    document.addEventListener("mouseup", up);
  };
  return (
    <div className="app" style={{ gridTemplateColumns: `172px minmax(0,1fr) 5px ${width}px` }}>
      <TopBar />
      <Banner />
      <Nav />
      <main className="chart">
        <div className="chart-head">
          <h2>{ACTIVITIES.find((a) => a.key === activity)?.label}</h2>
          {error && <span className="error">{error}</span>}
          <span className="grow" />
          {count ? <span className="dim">{typeCounts(get().chart!.rows.map((r: Row) => r.ref)).length} resource types</span> : null}
        </div>
        <OverlayBar />
        <div className="chart-body">
          <ChartView />
        </div>
        <Drawer />
      </main>
      <div className="splitter" onMouseDown={drag} />
      <AgentPanel />
    </div>
  );
}
