import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../store";
import type { Row } from "../types";
import { Marks, useLink } from "./link";

export interface Col {
  key: string;
  label: string;
  width: string;
  render: (row: Row) => React.ReactNode;
  sort?: (row: Row) => string | number;
  align?: "right";
}

const ROW_H = 26;

const TableRow = memo(function TableRow({ row, cols, template, top }: { row: Row; cols: Col[]; template: string; top: number }) {
  const { touch, cls, handlers } = useLink(row.ref);
  return (
    <div
      className={`tr ${cls} ${row.status === "entered-in-error" ? "struck" : ""} ${row.foreign ? "foreign" : ""}`}
      style={{ gridTemplateColumns: template, transform: `translateY(${top}px)` }}
      data-ref={row.ref}
      {...handlers}
    >
      <div className="td gutter">
        <Marks touch={touch} />
      </div>
      {cols.map((c) => (
        <div key={c.key} className={`td ${c.align === "right" ? "num" : ""}`}>
          {c.render(row)}
        </div>
      ))}
    </div>
  );
});

/** Dense, virtualised record table. Every row is a FHIR resource and a link target. */
export function ResourceTable({ rows, cols, empty = "No records.", filterable = true, toolbar }: { rows: Row[]; cols: Col[]; empty?: string; filterable?: boolean; toolbar?: React.ReactNode }) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 } | null>(null);
  const [query, setQuery] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, height: 600 });
  const focus = useStore((s) => s.focus);
  const onlyTouched = useStore((s) => s.onlyTouched && !!s.trace);
  const overlay = useStore((s) => s.overlay);

  const shown = useMemo(() => {
    let out = rows;
    if (onlyTouched) out = out.filter((r) => overlay.has(r.ref));
    const q = query.trim().toLowerCase();
    if (q) out = out.filter((r) => `${r.title} ${r.code ?? ""} ${r.status} ${r.value ?? ""} ${r.id} ${r.date}`.toLowerCase().includes(q));
    if (sort) {
      const col = cols.find((c) => c.key === sort.key);
      if (col?.sort) {
        const f = col.sort;
        out = [...out].sort((a, b) => {
          const [x, y] = [f(a), f(b)];
          return (x < y ? -1 : x > y ? 1 : 0) * sort.dir;
        });
      }
    }
    return out;
  }, [rows, query, sort, cols, onlyTouched, overlay]);

  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setView((v) => ({ ...v, height: el.clientHeight })));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Trace -> chart: bring the focused record to the middle of the table.
  useEffect(() => {
    if (!focus || !scroller.current) return;
    const targets = focus.primary ? [focus.primary, ...focus.refs] : focus.refs;
    let idx = -1;
    for (const ref of targets) {
      idx = shown.findIndex((r) => r.ref === ref);
      if (idx >= 0) break;
    }
    if (idx < 0) return;
    const el = scroller.current;
    const top = Math.max(0, idx * ROW_H - el.clientHeight / 2 + ROW_H);
    el.scrollTo({ top, behavior: Math.abs(el.scrollTop - top) > 4000 ? "auto" : "smooth" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus?.nonce, shown]);

  const template = `74px ${cols.map((c) => c.width).join(" ")}`;
  const first = Math.max(0, Math.floor(view.top / ROW_H) - 10);
  const last = Math.min(shown.length, Math.ceil((view.top + view.height) / ROW_H) + 10);

  return (
    <div className="rt">
      {(filterable || toolbar) && (
        <div className="rt-bar">
          {toolbar}
          <span className="grow" />
          {filterable && <input className="filter" placeholder="Filter records" value={query} onChange={(e) => setQuery(e.target.value)} />}
          <span className="count">
            {shown.length === rows.length ? `${rows.length}` : `${shown.length} of ${rows.length}`} records
          </span>
        </div>
      )}
      <div className="thead" style={{ gridTemplateColumns: template }}>
        <div className="th gutter" title="How the open trace touched each record">
          Trace
        </div>
        {cols.map((c) => (
          <div
            key={c.key}
            className={`th ${c.sort ? "sortable" : ""} ${c.align === "right" ? "num" : ""}`}
            onClick={() => c.sort && setSort((s) => (s?.key === c.key ? (s.dir === 1 ? { key: c.key, dir: -1 } : null) : { key: c.key, dir: 1 }))}
          >
            {c.label}
            {sort?.key === c.key && <span className="arrow">{sort.dir === 1 ? "▲" : "▼"}</span>}
          </div>
        ))}
      </div>
      <div className="tbody" ref={scroller} onScroll={(e) => setView((v) => ({ ...v, top: (e.target as HTMLDivElement).scrollTop }))}>
        {shown.length === 0 ? (
          <div className="empty">{onlyTouched && rows.length ? "No records in this view were touched by the trace." : empty}</div>
        ) : (
          <div style={{ height: shown.length * ROW_H, position: "relative" }}>
            {shown.slice(first, last).map((row, i) => (
              <TableRow key={row.ref} row={row} cols={cols} template={template} top={(first + i) * ROW_H} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
