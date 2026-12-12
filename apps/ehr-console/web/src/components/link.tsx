import { useEffect, useRef } from "react";
import { focusStep, hoverRow, selectRef, useStore } from "../store";
import type { Touch } from "../types";

/** Everything a chart element needs to take part in trace <-> chart linking. */
export function useLink(ref: string) {
  const touch = useStore((s) => (s.overlayOn ? s.overlay.get(ref) : undefined));
  const hovered = useStore((s) => s.hoverRefs?.has(ref) ?? false);
  const flashNonce = useStore((s) => (s.focus && s.focus.refs.includes(ref) ? s.focus.nonce : 0));
  const primary = useStore((s) => s.focus?.primary === ref);
  const selected = useStore((s) => s.selectedRef === ref);
  const hasTrace = useStore((s) => !!s.trace && s.overlayOn);
  const cls = [
    hasTrace ? linkClass(touch) : "",
    hovered ? "lk-hover" : "",
    flashNonce ? `lk-flash lk-flash-${flashNonce % 2}` : "",
    selected ? "lk-selected" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const handlers = {
    onMouseEnter: () => hoverRow(ref),
    onMouseLeave: () => hoverRow(null),
    onClick: () => selectRef(ref),
  };
  return { touch, cls, handlers, primary, flashNonce, hasTrace };
}

export function linkClass(t: Touch | undefined): string {
  if (!t) return "lk-none";
  const seen = t.seen.length > 0;
  if (t.excluded && t.cited) return "lk-trap";
  if (t.gold && !seen) return "lk-missed";
  if (t.gold) return "lk-gold";
  if (t.cited) return "lk-cited";
  if (seen) return "lk-seen";
  if (t.excluded) return "lk-excluded";
  if (t.mentioned.length || t.requested.length) return "lk-mentioned";
  return "lk-none";
}

export function touchTitle(t: Touch | undefined): string {
  if (!t) return "Not touched by this trace";
  const parts: string[] = [];
  if (t.gold) parts.push(t.seen.length ? "Gold evidence, seen by the agent" : "Gold evidence the agent never opened");
  if (t.optional) parts.push("Optional supporting evidence");
  if (t.excluded) parts.push(t.cited ? "Excluded record that the agent cited" : "Excluded record (must not be cited)");
  if (t.cited) parts.push("Cited in the final answer");
  if (t.seen.length) parts.push(`Returned in step ${t.seen.join(", ")}`);
  if (t.requested.length) parts.push(`Requested by id in step ${t.requested.join(", ")}`);
  if (t.mentioned.length) parts.push(`Referenced in step ${t.mentioned.join(", ")}`);
  if (t.fields.length) parts.push(`Fields exposed: ${t.fields.join(", ")}`);
  return parts.join("\n");
}

/** Gutter marks: gold/cited/trap glyphs and the steps that touched the record. */
export function Marks({ touch, max = 2 }: { touch: Touch | undefined; max?: number }) {
  if (!touch) return <span className="marks" />;
  const steps = touch.seen.length ? touch.seen : [];
  const soft = !steps.length ? [...touch.requested, ...touch.mentioned].slice(0, 1) : [];
  return (
    <span className="marks" title={touchTitle(touch)}>
      {touch.gold && <i className={`glyph ${touch.seen.length ? "g-gold" : "g-missed"}`}>{touch.seen.length ? "★" : "☆"}</i>}
      {touch.excluded && <i className="glyph g-trap">⊘</i>}
      {touch.cited && <i className="glyph g-cited">❝</i>}
      {steps.slice(0, max).map((n) => (
        <button key={n} className="chip-step" onClick={(e) => (e.stopPropagation(), focusStep(n))}>
          {n}
        </button>
      ))}
      {steps.length > max && <span className="chip-more">+{steps.length - max}</span>}
      {soft.map((n) => (
        <button key={`m${n}`} className="chip-step soft" onClick={(e) => (e.stopPropagation(), focusStep(n))}>
          {n}
        </button>
      ))}
    </span>
  );
}

/** Scrolls the element into view when it becomes the primary focus target. */
export function useFocusScroll(primary: boolean, nonce: number) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (primary && el.current) el.current.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [primary, nonce]);
  return el;
}

/** A linkable item for non-table layouts (summary cards, note list, flowsheet cells). */
export function Linked({ refId, className = "", children, marks = true }: { refId: string; className?: string; children: React.ReactNode; marks?: boolean }) {
  const { touch, cls, handlers, primary, flashNonce } = useLink(refId);
  const el = useFocusScroll(!!primary, flashNonce);
  return (
    <div ref={el} className={`linked ${className} ${cls}`} data-ref={refId} {...handlers}>
      {marks && <Marks touch={touch} max={1} />}
      {children}
    </div>
  );
}
