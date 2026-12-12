import { useEffect, useMemo, useState } from "react";
import { fmtDate, flagTone, shortId, statusTone } from "../format";
import { api, goto, selectRef, set, useStore } from "../store";
import type { Created, Row } from "../types";
import { Linked, Marks, useFocusScroll, useLink } from "./link";
import { Col, ResourceTable } from "./ResourceTable";

const Status = ({ row }: { row: Row }) =>
  row.status ? (
    <span className={`status ${statusTone(row.status)}`}>
      {row.status}
      {row.vstatus && row.vstatus !== "confirmed" ? ` · ${row.vstatus}` : ""}
    </span>
  ) : null;

const Title = ({ row }: { row: Row }) => (
  <span className="title" title={`${row.title}\n${row.ref}`}>
    {row.title}
    {row.foreign && <span className="tag bad">other patient</span>}
    {row.ver && <span className="tag" title="Record has been revised">v{row.ver}</span>}
  </span>
);

const code = (r: Row) => (r.code ? <span className="mono dim" title={r.csys}>{r.code}</span> : null);
const x = (key: string) => (r: Row) => <span title={r.x?.[key] ?? ""}>{r.x?.[key] ?? ""}</span>;

const C = {
  title: (label: string, width = "minmax(220px,3fr)"): Col => ({ key: "title", label, width, render: (r) => <Title row={r} />, sort: (r) => r.title.toLowerCase() }),
  status: { key: "status", label: "Status", width: "132px", render: (r: Row) => <Status row={r} />, sort: (r: Row) => r.status } as Col,
  date: (label: string, time = false, width = time ? "118px" : "92px"): Col => ({ key: "date", label, width, render: (r) => <span className="mono">{fmtDate(r.date, time)}</span>, sort: (r) => r.date }),
  end: (label: string): Col => ({ key: "end", label, width: "92px", render: (r) => <span className="mono">{fmtDate(r.end)}</span>, sort: (r) => r.end ?? "" }),
  code: { key: "code", label: "Code", width: "96px", render: code, sort: (r: Row) => r.code ?? "" } as Col,
  x: (key: string, label: string, width = "minmax(110px,1.4fr)"): Col => ({ key, label, width, render: x(key), sort: (r) => String(r.x?.[key] ?? "") }),
  type: { key: "type", label: "Resource", width: "150px", render: (r: Row) => r.type, sort: (r: Row) => r.type } as Col,
  id: { key: "id", label: "ID", width: "120px", render: (r: Row) => <span className="mono dim" title={r.id}>{shortId(r.id, 12)}</span> } as Col,
};

const COLS: Record<string, Col[]> = {
  problems: [C.title("Problem"), C.status, C.date("Onset"), C.end("Resolved"), { key: "cat", label: "Category", width: "140px", render: (r) => r.cat ?? "" }, C.code],
  meds: [C.title("Medication"), C.x("dose", "Sig / dose", "minmax(140px,2fr)"), C.status, C.date("Ordered"), C.x("requester", "Prescriber"), C.x("reason", "Reason"), C.code],
  mar: [C.date("Given", true), C.title("Medication"), C.x("dose", "Dose", "120px"), C.x("route", "Route", "110px"), C.status, { key: "type", label: "Event", width: "110px", render: (r) => (r.type === "MedicationDispense" ? "Dispense" : "Administration") }],
  labs: [
    C.date("Collected", true),
    C.title("Test", "minmax(200px,2.4fr)"),
    { key: "value", label: "Result", width: "minmax(90px,1fr)", align: "right", render: (r) => <span className={`val ${flagTone(r.flag)}`} title={r.value}>{r.value}</span>, sort: (r) => r.num ?? r.value ?? "" },
    { key: "unit", label: "Units", width: "78px", render: (r) => <span className="dim">{r.unit}</span> },
    { key: "range", label: "Ref range", width: "118px", render: (r) => <span className="dim">{r.range}</span> },
    { key: "flag", label: "Flag", width: "46px", render: (r) => (r.flag && r.flag !== "N" ? <span className={`flag ${flagTone(r.flag)}`}>{r.flag}</span> : null), sort: (r) => r.flag ?? "" },
    C.status,
    C.code,
  ],
  reports: [C.date("Date", true), C.title("Report"), C.x("conclusion", "Conclusion", "minmax(200px,3fr)"), { key: "cat", label: "Category", width: "96px", render: (r) => r.cat ?? "" }, C.status],
  encounters: [C.date("Start", true), C.end("End"), C.title("Visit type"), C.x("class", "Class", "70px"), C.x("location", "Location", "minmax(140px,2fr)"), C.x("provider", "Provider"), C.x("reason", "Reason"), C.status],
  orders: [C.date("Ordered", true), C.title("Order"), C.x("intent", "Intent", "90px"), C.x("priority", "Priority", "86px"), C.x("requester", "Ordered by"), C.status, C.type],
  procedures: [C.date("Performed"), C.title("Procedure"), C.x("reason", "Reason"), C.x("location", "Location"), C.status, C.code],
  immunizations: [C.date("Given"), C.title("Vaccine"), C.status, C.code],
  allergies: [C.title("Allergen"), C.x("kind", "Type", "110px"), C.x("criticality", "Criticality", "100px"), C.x("reaction", "Reaction", "minmax(160px,2fr)"), C.x("severity", "Severity", "90px"), C.status, C.date("Recorded")],
  careplans: [C.date("Start"), C.end("End"), C.title("Plan / team"), C.x("activities", "Activities", "minmax(180px,3fr)"), C.x("members", "Members", "minmax(140px,2fr)"), C.status, C.type],
  social: [C.date("Date"), C.title("Item"), { key: "value", label: "Value", width: "minmax(160px,2fr)", render: (r) => <span title={r.value}>{r.value} {r.unit}</span> }, { key: "cat", label: "Category", width: "130px", render: (r) => r.cat ?? "" }, C.status],
  all: [C.type, C.date("Date", true), C.title("Record"), { key: "value", label: "Value", width: "minmax(80px,1fr)", render: (r) => <span title={r.value}>{r.value} {r.unit}</span> }, C.status, C.id],
};

function Seg({ value, options, onChange }: { value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <div className="seg">
      {options.map(([k, label]) => (
        <button key={k} className={k === value ? "on" : ""} onClick={() => onChange(k)}>
          {label}
        </button>
      ))}
    </div>
  );
}

// ---- Summary -----------------------------------------------------------------------------------

function Card({ title, to, count, children }: { title: string; to: string; count?: number; children: React.ReactNode }) {
  return (
    <section className="card">
      <header onClick={() => goto(to)}>
        <h3>{title}</h3>
        {count !== undefined && <span className="count">{count}</span>}
        <span className="more">Open ›</span>
      </header>
      <div className="card-body">{children}</div>
    </section>
  );
}

function Line({ row, left, right }: { row: Row; left?: React.ReactNode; right?: React.ReactNode }) {
  return (
    <Linked refId={row.ref} className="line">
      <span className="line-main" title={row.title}>
        {left ?? row.title}
      </span>
      <span className="line-right">{right}</span>
    </Linked>
  );
}

function Summary({ rows }: { rows: Row[] }) {
  const by = useMemo(() => {
    const g: Record<string, Row[]> = {};
    for (const r of rows) (g[r.section] ??= []).push(r);
    return g;
  }, [rows]);
  const active = (by.problems ?? []).filter((r) => r.status === "active" && !/\((finding|situation|social concept)\)/i.test(r.title));
  const meds = (by.meds ?? []).filter((r) => r.status === "active");
  const labs = by.labs ?? [];
  const latestVitals = useMemo(() => {
    const seen = new Map<string, Row>();
    for (const r of by.vitals ?? []) if (!seen.has(r.title)) seen.set(r.title, r);
    return [...seen.values()].slice(0, 9);
  }, [by.vitals]);
  const none = <div className="none">None on file</div>;
  return (
    <div className="summary">
      <Card title="Active problems" to="problems" count={active.length}>
        {active.length ? active.slice(0, 10).map((r) => <Line key={r.ref} row={r} right={<span className="mono dim">{fmtDate(r.date)}</span>} />) : none}
      </Card>
      <Card title="Active medications" to="meds" count={meds.length}>
        {meds.length ? meds.slice(0, 10).map((r) => <Line key={r.ref} row={r} right={<span className="dim">{r.x?.dose ?? fmtDate(r.date)}</span>} />) : none}
      </Card>
      <Card title="Allergies" to="allergies" count={(by.allergies ?? []).length}>
        {(by.allergies ?? []).length
          ? by.allergies.map((r) => <Line key={r.ref} row={r} left={<><b className="allergy">{r.title}</b> <span className="dim">{r.x?.reaction}</span></>} right={<Status row={r} />} />)
          : <div className="none">No allergies recorded</div>}
      </Card>
      <Card title="Recent results" to="labs" count={labs.length}>
        {labs.length ? labs.slice(0, 10).map((r) => (
          <Line key={r.ref} row={r} right={<><span className={`val ${flagTone(r.flag)}`}>{r.value}</span> <span className="dim">{r.unit}</span> <span className="mono dim">{fmtDate(r.date)}</span></>} />
        )) : none}
      </Card>
      <Card title="Latest vitals" to="vitals" count={(by.vitals ?? []).length}>
        {latestVitals.length ? latestVitals.map((r) => (
          <Line key={r.ref} row={r} right={<><span className="val">{r.value}</span> <span className="dim">{r.unit}</span> <span className="mono dim">{fmtDate(r.date)}</span></>} />
        )) : none}
      </Card>
      <Card title="Recent encounters" to="encounters" count={(by.encounters ?? []).length}>
        {(by.encounters ?? []).slice(0, 8).map((r) => <Line key={r.ref} row={r} right={<><span className="dim">{r.x?.class}</span> <span className="mono dim">{fmtDate(r.date)}</span></>} />)}
      </Card>
      <Card title="Recent notes" to="notes" count={(by.notes ?? []).length}>
        {(by.notes ?? []).length ? by.notes.slice(0, 8).map((r) => <Line key={r.ref} row={r} right={<><span className="dim">{r.x?.author}</span> <span className="mono dim">{fmtDate(r.date)}</span></>} />) : none}
      </Card>
      <Card title="Open orders" to="orders" count={(by.orders ?? []).length}>
        {(by.orders ?? []).length ? by.orders.slice(0, 8).map((r) => <Line key={r.ref} row={r} right={<><Status row={r} /> <span className="mono dim">{fmtDate(r.date)}</span></>} />) : none}
      </Card>
      <Card title="Immunizations" to="immunizations" count={(by.immunizations ?? []).length}>
        {(by.immunizations ?? []).slice(0, 8).map((r) => <Line key={r.ref} row={r} right={<span className="mono dim">{fmtDate(r.date)}</span>} />)}
      </Card>
    </div>
  );
}

// ---- Vitals flowsheet --------------------------------------------------------------------------

function Cell({ row }: { row: Row }) {
  const { touch, cls, handlers, primary, flashNonce } = useLink(row.ref);
  const el = useFocusScroll(!!primary, flashNonce);
  return (
    <div ref={el} className={`fs-cell ${cls}`} data-ref={row.ref} title={`${row.title} ${row.value} ${row.unit ?? ""}\n${fmtDate(row.date, true)}`} {...handlers}>
      {touch && (touch.gold || touch.cited || touch.seen.length > 0) && <i className="dot" />}
      {row.value}
    </div>
  );
}

function Flowsheet({ rows }: { rows: Row[] }) {
  const { times, names, grid } = useMemo(() => {
    const times = [...new Set(rows.map((r) => r.date.slice(0, 16)))].sort().reverse().slice(0, 40);
    const keep = new Set(times);
    const names: string[] = [];
    const grid = new Map<string, Row>();
    for (const r of rows) {
      const t = r.date.slice(0, 16);
      if (!keep.has(t)) continue;
      if (!names.includes(r.title)) names.push(r.title);
      grid.set(`${r.title}|${t}`, r);
    }
    return { times, names: names.sort(), grid };
  }, [rows]);
  if (!rows.length) return <div className="empty">No vitals recorded.</div>;
  return (
    <div className="flowsheet">
      <div className="fs-grid" style={{ gridTemplateColumns: `minmax(210px, 260px) repeat(${times.length}, 76px)` }}>
        <div className="fs-head fs-name">Vital sign</div>
        {times.map((t) => (
          <div key={t} className="fs-head mono">
            {t.slice(0, 10)}
            <br />
            <span className="dim">{t.slice(11)}</span>
          </div>
        ))}
        {names.map((name) => [
          <div key={name} className="fs-name" title={name}>
            {name}
            <span className="dim"> {rows.find((r) => r.title === name)?.unit}</span>
          </div>,
          ...times.map((t) => {
            const row = grid.get(`${name}|${t}`);
            return row ? <Cell key={name + t} row={row} /> : <div key={name + t} className="fs-cell blank" />;
          }),
        ])}
      </div>
    </div>
  );
}

// ---- Notes -------------------------------------------------------------------------------------

function NoteItem({ row, active, onOpen }: { row: Row; active: boolean; onOpen: () => void }) {
  const { touch, cls, handlers, primary, flashNonce } = useLink(row.ref);
  const el = useFocusScroll(!!primary, flashNonce);
  useEffect(() => {
    if (primary) onOpen();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [primary, flashNonce]);
  return (
    <div ref={el} className={`note-item ${cls} ${active ? "active" : ""}`} data-ref={row.ref} onMouseEnter={handlers.onMouseEnter} onMouseLeave={handlers.onMouseLeave} onClick={onOpen}>
      <div className="note-top">
        <Marks touch={touch} />
        <b title={row.title}>{row.title}</b>
        <span className="mono dim">{fmtDate(row.date)}</span>
      </div>
      <div className="note-sub dim">
        {row.x?.author ?? "Unknown author"} · <Status row={row} /> {row.x?.chars ? `· ${row.x.chars.toLocaleString()} chars` : ""}
      </div>
    </div>
  );
}

function Notes({ rows }: { rows: Row[] }) {
  const chartKey = useStore((s) => s.chartKey);
  const trace = useStore((s) => s.trace);
  const [open, setOpen] = useState<string | null>(null);
  const [text, setText] = useState<string | null>(null);
  const current = rows.find((r) => r.ref === open) ?? rows[0];
  useEffect(() => {
    setText(null);
    if (!current || !chartKey) return;
    let live = true;
    api.get<{ text: string | null }>("resource", { key: chartKey, ref: current.ref }).then((d) => live && setText(d.text ?? "(This document has no inline text.)"));
    return () => {
      live = false;
    };
  }, [current?.ref, chartKey]);
  // Character ranges the agent actually read with read_document.
  const reads = useMemo(() => {
    if (!trace || !current) return [];
    return trace.steps
      .filter((s) => s.tool === "read_document" && s.requested?.[0] === current.ref && !s.error)
      .map((s) => ({ n: s.n, from: Number(s.args?.offset ?? 0), to: Number(s.args?.offset ?? 0) + Number(s.args?.limit ?? 4000) }));
  }, [trace, current?.ref]);
  if (!rows.length) return <div className="empty">No notes on file.</div>;
  const readTo = reads.length ? Math.max(...reads.map((r) => r.to)) : 0;
  return (
    <div className="notes">
      <div className="note-list">
        {rows.map((r) => (
          <NoteItem key={r.ref} row={r} active={r.ref === current?.ref} onOpen={() => (setOpen(r.ref), set({ selectedRef: null }))} />
        ))}
      </div>
      <article className="note-reader">
        {current && (
          <>
            <header>
              <h3>{current.title}</h3>
              <span className="dim">
                {current.x?.author} · {fmtDate(current.date, true)} · <span className="mono">{current.ref}</span>
              </span>
              <button className="link" onClick={() => selectRef(current.ref)}>
                FHIR resource
              </button>
            </header>
            {reads.length > 0 && (
              <div className="read-note">
                Read by the agent in step {reads.map((r) => r.n).join(", ")}
                {text && readTo < text.length ? `: first ${readTo.toLocaleString()} of ${text.length.toLocaleString()} characters (the rest is shaded).` : ": full text."}
              </div>
            )}
            {text === null ? (
              <div className="empty">Loading…</div>
            ) : reads.length && readTo < text.length ? (
              <pre>
                <span className="was-read">{text.slice(0, readTo)}</span>
                <span className="not-read">{text.slice(readTo)}</span>
              </pre>
            ) : (
              <pre>{text}</pre>
            )}
          </>
        )}
      </article>
    </div>
  );
}

// ---- Orders: chart orders plus anything the agent wrote during the episode ----------------------

function EpisodeWrites({ created }: { created: Created[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="writes">
      <div className="writes-head">
        <b>Written by the agent in this episode</b>
        <span className="dim">Held in the episode's write overlay. The stored chart is unchanged.</span>
      </div>
      {created.map((c) => (
        <div key={c.ref} className="write">
          <div className="write-row" onClick={() => setOpen(open === c.ref ? null : c.ref)}>
            <span className={`tag ${c.method === "POST" ? "ok" : "warn"}`}>{c.method === "POST" ? "created" : "updated"}</span>
            <span className="mono">{c.ref}</span>
            <span className="title">{c.title}</span>
            <span className="status">{c.status}</span>
            <button className="chip-step" onClick={(e) => (e.stopPropagation(), set({ focusStep: { n: c.step, nonce: Date.now() } }))}>{c.step}</button>
          </div>
          {open === c.ref && <pre className="json">{c.json}</pre>}
        </div>
      ))}
    </div>
  );
}

// ---- Activity switch ---------------------------------------------------------------------------

export function ChartView() {
  const chart = useStore((s) => s.chart);
  const activity = useStore((s) => s.activity);
  const sub = useStore((s) => s.sub);
  const loading = useStore((s) => s.chartLoading);
  const created = useStore((s) => s.trace?.created);
  const bySection = useMemo(() => {
    const g: Record<string, Row[]> = {};
    for (const r of chart?.rows ?? []) (g[r.section] ??= []).push(r);
    return g;
  }, [chart]);
  if (!chart) return <div className="empty big">{loading ? "Opening chart…" : "Select a patient to open a chart."}</div>;
  const rows = (s: string) => bySection[s] ?? [];
  const setSub = (v: string) => set({ sub: { ...sub, [activity]: v } });
  switch (activity) {
    case "summary":
      return <Summary rows={chart.rows} />;
    case "meds": {
      const v = sub.meds ?? "orders";
      return (
        <ResourceTable
          key={v}
          rows={rows(v === "orders" ? "meds" : "mar")}
          cols={COLS[v === "orders" ? "meds" : "mar"]}
          toolbar={<Seg value={v} onChange={setSub} options={[["orders", `Prescriptions (${rows("meds").length})`], ["mar", `Administrations (${rows("mar").length})`]]} />}
        />
      );
    }
    case "labs": {
      const v = sub.labs ?? "results";
      return (
        <ResourceTable
          key={v}
          rows={rows(v === "results" ? "labs" : "reports")}
          cols={COLS[v === "results" ? "labs" : "reports"]}
          toolbar={<Seg value={v} onChange={setSub} options={[["results", `Results (${rows("labs").length})`], ["reports", `Reports (${rows("reports").length})`]]} />}
        />
      );
    }
    case "vitals": {
      const v = sub.vitals ?? (rows("vitals").length > 600 ? "list" : "flowsheet");
      const bar = <Seg value={v} onChange={setSub} options={[["flowsheet", "Flowsheet"], ["list", "List"]]} />;
      return v === "list" ? (
        <ResourceTable rows={rows("vitals")} cols={COLS.labs} toolbar={bar} />
      ) : (
        <div className="rt">
          <div className="rt-bar">
            {bar}
            <span className="grow" />
            <span className="count">{rows("vitals").length} records · latest 40 times shown</span>
          </div>
          <Flowsheet rows={rows("vitals")} />
        </div>
      );
    }
    case "notes":
      return <Notes rows={rows("notes")} />;
    case "orders":
      return (
        <div className="stack">
          {created && created.length > 0 && <EpisodeWrites created={created} />}
          <ResourceTable rows={rows("orders")} cols={COLS.orders} empty="No orders on file." />
        </div>
      );
    case "all":
      return <ResourceTable rows={chart.rows} cols={COLS.all} />;
    default:
      return <ResourceTable rows={rows(activity)} cols={COLS[activity] ?? COLS.all} />;
  }
}
