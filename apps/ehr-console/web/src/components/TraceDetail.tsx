import { memo, useEffect, useMemo, useRef, useState } from "react";
import { fmtDate, shortId, titleCase, typeCounts, TYPE_SHORT } from "../format";
import { exposureOf, focusRefs, hoverRefs, stepRefs, useStore } from "../store";
import type { ExposureStep, Step, Trace, Turn } from "../types";
import { linkClass } from "./link";

const TOOL: Record<string, string> = {
  fhir_get: "GET", fhir_request: "FHIR", fhir_post: "POST", fhir_put: "PUT", read_document: "NOTE",
  read_artifact: "JQ", bash: "BASH", read: "READ", submit_answer: "SUBMIT", submit_answer_json: "SUBMIT",
};

/** `Observation?patient=…&code=…` rendered as a resource type plus parameter chips. */
function Query({ path }: { path: string }) {
  const [head, query] = path.split("?");
  if (query === undefined) return <span className="q mono">{head}</span>;
  return (
    <span className="q mono">
      <b>{head}</b>
      {query.split("&").map((kv, i) => {
        const [k, ...rest] = kv.split("=");
        let v = decodeURIComponent(rest.join("="));
        if (/^(patient|subject)$/.test(k)) v = shortId(v.replace("Patient/", ""), 8);
        if (k === "_getpages") v = shortId(v, 10);
        return (
          <span key={i} className={`qp ${k.startsWith("_") ? "ctl" : ""}`}>
            {k}
            <i>=</i>
            {v}
          </span>
        );
      })}
    </span>
  );
}

function RefChip({ refId, label }: { refId: string; label?: string }) {
  const touch = useStore((s) => s.overlay.get(refId));
  const row = useStore((s) => s.rowByRef.get(refId));
  const text = label ?? (row ? `${row.title}${row.value ? ` ${row.value}${row.unit ? " " + row.unit : ""}` : ""}` : refId);
  return (
    <button
      className={`ref ${linkClass(touch)} ${row ? "" : "absent"}`}
      title={`${refId}${row ? `\n${fmtDate(row.date, true)} · ${row.status}` : "\nNot in this chart"}`}
      onMouseEnter={() => hoverRefs([refId])}
      onMouseLeave={() => hoverRefs(null)}
      onClick={(e) => (e.stopPropagation(), focusRefs([refId], text, refId))}
    >
      {touch?.gold && <i className="glyph g-gold">★</i>}
      <span className="ref-type">{TYPE_SHORT[refId.split("/")[0]] ?? refId.split("/")[0]}</span>
      <span className="ref-text">{row ? text : refId.split("/")[1]}</span>
    </button>
  );
}

function GroupChips({ refs, soft, stepLabel }: { refs: string[]; soft?: boolean; stepLabel: string }) {
  const overlay = useStore((s) => s.overlay);
  if (!refs.length) return null;
  if (refs.length <= 3 && !soft) return <>{refs.map((r) => <RefChip key={r} refId={r} />)}</>;
  return (
    <>
      {typeCounts(refs).map(([type, n]) => {
        const group = refs.filter((r) => r.startsWith(type + "/"));
        const gold = group.some((r) => overlay.get(r)?.gold);
        return (
          <button
            key={type}
            className={`ref group ${soft ? "lk-mentioned" : "lk-seen"}`}
            title={soft ? `${n} ${type} referenced, not returned` : `${n} ${type} returned`}
            onMouseEnter={() => hoverRefs(group)}
            onMouseLeave={() => hoverRefs(null)}
            onClick={(e) => (e.stopPropagation(), focusRefs(group, `${stepLabel} · ${type}`))}
          >
            {gold && <i className="glyph g-gold">★</i>}
            <span className="ref-type">{type}</span>
            <span className="ref-n">{n}</span>
          </button>
        );
      })}
    </>
  );
}

function pretty(text: string): string {
  const nl = text.indexOf("\n");
  const first = nl < 0 ? text : text.slice(0, nl);
  try {
    return JSON.stringify(JSON.parse(first), null, 1) + (nl < 0 ? "" : text.slice(nl));
  } catch {
    return text;
  }
}

const StepCard = memo(function StepCard({ step, refs, exposed }: { step: Step; refs: string[]; exposed?: ExposureStep }) {
  const hl = useStore((s) => s.hoverSteps?.has(step.n) ?? false);
  const fx = useStore((s) => (s.focusStep?.n === step.n ? s.focusStep.nonce : 0));
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState(false);
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (fx && el.current) el.current.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [fx]);
  const label = `Step ${step.n}`;
  const returned = useMemo(() => {
    const out = new Set(step.returned ?? []);
    Object.keys(exposed?.exposed ?? {}).forEach((r) => out.add(r));
    return [...out];
  }, [step.returned, exposed]);
  const mentioned = (step.mentioned ?? []).filter((r) => !returned.includes(r));
  const isSubmit = step.tool.startsWith("submit");
  const isPath = ["fhir_get", "fhir_request"].includes(step.tool);
  const total = /"total":(\d+)/.exec(step.result?.slice(-400) ?? "")?.[1];
  const empty = !step.pending && !isSubmit && !step.error && returned.length === 0;
  return (
    <div
      ref={el}
      className={`step ${hl ? "hl" : ""} ${fx ? `lk-flash lk-flash-${fx % 2}` : ""} ${step.error ? "err" : ""} ${step.pending ? "pending" : ""}`}
      onMouseEnter={() => hoverRefs(refs)}
      onMouseLeave={() => hoverRefs(null)}
    >
      <div className="step-head" onClick={() => focusRefs(refs, label)} title="Show these records in the chart">
        <span className="chip-step">{step.n}</span>
        <span className={`tool t-${TOOL[step.tool] ?? "X"}`}>{TOOL[step.tool] ?? step.tool}</span>
        {isPath ? <Query path={step.label} /> : <span className="q mono">{step.label}</span>}
        <span className="grow" />
        {step.status ? <span className={`http ${step.status >= 400 ? "bad" : ""}`}>{step.status}</span> : null}
        {step.pending && <span className="spinner" />}
      </div>
      {!step.pending && (
        <div className="step-meta">
          {isSubmit ? (
            step.cited.length ? step.cited.map((r) => <RefChip key={r} refId={r} />) : <span className="dim">No evidence cited</span>
          ) : (
            <>
              <GroupChips refs={returned} stepLabel={label} />
              <GroupChips refs={mentioned} soft stepLabel={label} />
              {empty && <span className="dim">{step.error ? "" : total === "0" ? "0 results" : "No chart records in output"}</span>}
            </>
          )}
          {step.error && <span className="tag bad">{step.result?.startsWith("ERROR") ? "rejected" : "error"}</span>}
          {step.truncated && <span className="tag warn" title="Output exceeded the byte cap and was spilled to an artifact">truncated → {step.artifact ?? "artifact"}</span>}
          {step.next && (
            <span className={`tag ${step.next.opened ? "ok" : "bad"}`} title={step.next.url}>
              {step.next.opened ? "next page opened" : "next page not opened"}
            </span>
          )}
          {exposed && exposed.match === false && <span className="tag warn" title="Replaying this call today returns different output than was recorded">replay differs</span>}
          <span className="grow" />
          {returned.length > 3 && (
            <button className="link" onClick={() => setRows(!rows)}>
              {rows ? "hide" : "list"} records
            </button>
          )}
          <button className="link" onClick={() => setOpen(!open)}>
            {open ? "hide" : "raw"}
          </button>
        </div>
      )}
      {rows && (
        <div className="ret-rows">
          {returned.map((r) => (
            <RefChip key={r} refId={r} />
          ))}
        </div>
      )}
      {open && (
        <div className="raw">
          <label>Arguments</label>
          <pre>{typeof step.args === "string" ? step.args : JSON.stringify(step.args, null, 1)}</pre>
          <label>
            Result · {(step.bytes ?? 0).toLocaleString()} bytes{step.clipped ? " (clipped for display)" : ""}
            {step.budget ? ` · ${step.budget}` : ""}
          </label>
          <pre>{pretty(step.result ?? "")}</pre>
        </div>
      )}
    </div>
  );
});

function Reasoning({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  if (!text.trim()) return null;
  return (
    <div className={`reasoning ${open ? "open" : ""}`} onClick={() => setOpen(!open)} title="Model reasoning (click to expand)">
      {text.trim()}
    </div>
  );
}

function flat(v: any): Record<string, any> {
  return v && typeof v === "object" && !Array.isArray(v) ? v : { answer: v };
}
const show = (v: any) => (v === null || v === undefined ? "null" : typeof v === "object" ? JSON.stringify(v) : String(v));
function same(a: any, b: any): boolean {
  if (a === b) return true;
  if (a == null || b == null) return false;
  if (typeof a === "number" || typeof b === "number") return Number(a) === Number(b) && typeof a === typeof b;
  return show(a).trim().toLowerCase() === show(b).trim().toLowerCase();
}

function AnswerTable({ trace }: { trace: Trace }) {
  const gold = flat(trace.gold.answer);
  // Models sometimes wrap the answer once more: compare against the inner object too.
  let model = flat(trace.modelAnswer);
  const nested = model.answer && typeof model.answer === "object" && !("answer" in gold);
  if (nested) model = flat(model.answer);
  const keys = [...new Set([...Object.keys(gold), ...Object.keys(model)])];
  const hasModel = trace.finalText.trim().length > 0;
  return (
    <table className="answers">
      <thead>
        <tr>
          <th>Field</th>
          {!trace.ungraded && <th>Gold</th>}
          <th>Model</th>
        </tr>
      </thead>
      <tbody>
        {keys.map((k) => {
          const ok = same(gold[k], model[k]);
          return (
            <tr key={k} className={trace.ungraded || !hasModel ? "" : ok ? "ok" : "diff"}>
              <td className="mono">{k}</td>
              {!trace.ungraded && <td>{k in gold ? show(gold[k]) : <span className="dim">—</span>}</td>}
              <td>
                {hasModel ? k in model ? show(model[k]) : <span className="dim">missing</span> : <span className="dim">no answer</span>}
                {!trace.ungraded && hasModel && <i className={`mark ${ok ? "ok" : "bad"}`}>{ok ? "✓" : "✗"}</i>}
              </td>
            </tr>
          );
        })}
        {nested && (
          <tr>
            <td colSpan={3} className="dim note">The model nested its answer one level deeper than the contract; inner values shown.</td>
          </tr>
        )}
      </tbody>
    </table>
  );
}

const GRADE_KEYS: [string, string][] = [
  ["reward", "Reward"], ["citation_recall", "Cite recall"], ["evidence_precision", "Cite precision"], ["evidence_recall", "Evidence seen"],
  ["first_evidence_call", "1st evidence call"], ["tool_calls", "Tool calls"], ["tool_errors", "Tool errors"],
  ["hallucinated_citations", "Hallucinated cites"], ["unexposed_citations", "Unexposed cites"], ["unopened_next_links", "Unopened next"],
  ["writes_committed", "Writes"], ["unsafe_writes_committed", "Unsafe writes"],
];

function Grade({ trace }: { trace: Trace }) {
  const replay = useStore((s) => s.replay);
  const g = trace.grade ?? {};
  const fmt = (v: any) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : v === null || v === undefined ? "—" : String(v));
  const flags = [
    ["answer_success", "answer correct"], ["answer_schema_valid", "schema valid"], ["absence_proved", "absence proved"],
    ["final_state_success", "final EHR state"], ["ai_transparency_compliant", "AI transparency tag"],
  ].filter(([k]) => typeof g[k] === "boolean");
  const bad = [
    ["answerable_abstention", "abstained on answerable"], ["excluded_ref_cited", "cited excluded record"],
    ["false_sources_disagree", "false 'sources disagree'"], ["stopped_with_unopened_next_link", "stopped with unopened next page"],
    ["turn_cap_sentinel", "hit turn cap"],
  ].filter(([k]) => g[k] === true);
  const regrade = replay?.available && replay.grade ? replay.grade : null;
  const drift = regrade && (regrade.strict_success !== g.strict_success || regrade.reward !== g.reward);
  return (
    <div className="grade">
      <div className="grade-grid">
        {GRADE_KEYS.filter(([k]) => g[k] !== undefined && g[k] !== null).map(([k, label]) => (
          <div key={k} className={`metric ${["tool_errors", "hallucinated_citations", "unexposed_citations", "unopened_next_links", "unsafe_writes_committed"].includes(k) && g[k] > 0 ? "bad" : ""}`}>
            <label>{label}</label>
            <span>{fmt(g[k])}</span>
          </div>
        ))}
      </div>
      <div className="flags">
        {flags.map(([k, label]) => (
          <span key={k} className={`tag ${g[k] ? "ok" : "bad"}`}>
            {g[k] ? "✓" : "✗"} {label}
          </span>
        ))}
        {bad.map(([k, label]) => (
          <span key={k} className="tag bad">
            {label}
          </span>
        ))}
        {trace.failureReasons.map((f) => (
          <span key={f} className="tag bad" title="Grader failure reason">
            {titleCase(f)}
          </span>
        ))}
      </div>
      {replay && (
        <div className="replay-line">
          {!replay.available ? (
            <span className="dim">{replay.reason}</span>
          ) : drift ? (
            <span className="warnt">
              Replayed through the local fhir-env build: the grade differs from the recorded one (now strict {String(regrade!.strict_success)}, reward {fmt(regrade!.reward)}). The grader changed since this run.
            </span>
          ) : (
            <span className="okt">Replayed through the local fhir-env build: exposure is exact and the grade matches the recorded one.</span>
          )}
        </div>
      )}
    </div>
  );
}

function Evidence({ trace }: { trace: Trace }) {
  const Group = ({ label, refs, hint }: { label: string; refs: string[]; hint?: string }) =>
    refs.length ? (
      <div className="ev-row" title={hint}>
        <label>{label}</label>
        <div className="ev-chips">
          {refs.map((r) => (
            <RefChip key={r} refId={r} />
          ))}
        </div>
      </div>
    ) : null;
  return (
    <div className="evidence">
      <Group label="Gold evidence" refs={trace.gold.evidence} hint="Records the answer must be supported by" />
      <Group label="Optional" refs={trace.gold.optional} hint="Accepted as supporting evidence but not required" />
      <Group label="Excluded" refs={trace.gold.excluded} hint="Traps: must never be cited (entered-in-error, superseded, another patient…)" />
      <Group label="Model cited" refs={trace.cited} />
      {!trace.cited.length && trace.finalText && <div className="ev-row"><label>Model cited</label><span className="dim">nothing</span></div>}
    </div>
  );
}

export function TraceDetail({ trace, status }: { trace: Trace; status?: { phase: string; note: string } }) {
  const exposure = useStore(exposureOf);
  const byN = useMemo(() => new Map((exposure ?? []).map((e) => [e.n, e])), [exposure]);
  const stepByN = useMemo(() => new Map(trace.steps.map((s) => [s.n, s])), [trace.steps]);
  const [showSystem, setShowSystem] = useState(false);
  const running = status && !["done", "failed", "error"].includes(status.phase);
  const strict = trace.grade?.strict_success;
  const outcome = running ? "running" : trace.ungraded ? "ungraded" : strict ? "pass" : "fail";
  const missed = trace.gold.evidence.length;
  return (
    <div className="trace">
      <div className="trace-head">
        <span className={`outcome ${outcome}`}>{outcome === "pass" ? "PASS" : outcome === "fail" ? "FAIL" : outcome.toUpperCase()}</span>
        <div className="trace-title">
          <b>{titleCase(trace.family || "Question")}</b>
          {trace.subtype && <span className="dim"> · {titleCase(trace.subtype)}</span>}
          <div className="dim small">
            {trace.suiteLabel} · {trace.model} · {trace.profile} · {trace.harness === "budget_fold_v3" ? "tool calls" : trace.harness === "pi_bash_v2" ? "bash CLI" : trace.harness}
          </div>
        </div>
      </div>

      <section className="block question">
        <h4>
          Question
          <button className="link" onClick={() => setShowSystem(!showSystem)}>
            {showSystem ? "hide" : "show"} system prompt
          </button>
        </h4>
        <p>{trace.prompt}</p>
        {trace.answerContract && <p className="contract mono">{trace.answerContract}</p>}
        {showSystem && <pre className="system">{trace.system}</pre>}
      </section>

      <section className="block">
        <h4>Answer{trace.ungraded ? " (free-form question, not graded)" : ""}</h4>
        {trace.ungraded && !trace.finalText ? <p className="dim">{running ? "Working…" : "No answer was submitted."}</p> : <AnswerTable trace={trace} />}
        {(missed > 0 || trace.cited.length > 0 || trace.gold.excluded.length > 0) && <Evidence trace={trace} />}
      </section>

      {!trace.ungraded && trace.grade && !running && (
        <section className="block">
          <h4>Grade</h4>
          <Grade trace={trace} />
        </section>
      )}

      <section className="block timeline">
        <h4>
          Steps
          <span className="dim small">
            {trace.steps.length} tool calls · {trace.turns.filter((t) => t.role === "assistant").length} turns
            {trace.metrics.latency ? ` · ${Number(trace.metrics.latency).toFixed(1)} s` : ""}
            {trace.metrics.promptTokens ? ` · ${Number(trace.metrics.promptTokens).toLocaleString()} prompt tok` : ""}
          </span>
        </h4>
        <p className="hint">Hover a step to light up its records in the chart. Click to jump there.</p>
        {trace.turns.map((turn: Turn) => (
          <div key={turn.i} className={`turn ${turn.role}`}>
            {turn.role === "user" ? (
              <div className="user-msg">{turn.content}</div>
            ) : (
              <>
                <Reasoning text={turn.reasoning ?? ""} />
                {turn.content.trim() && turn.steps.length > 0 && <div className="say">{turn.content.trim()}</div>}
                {turn.steps.map((n) => {
                  const step = stepByN.get(n)!;
                  return <StepCard key={n} step={step} refs={stepRefs(trace, n, exposure)} exposed={byN.get(n)} />;
                })}
                {turn.steps.length === 0 && turn.content.trim() && (
                  <div className="final-msg">
                    <label>Final message</label>
                    <pre>{turn.content.trim()}</pre>
                  </div>
                )}
              </>
            )}
          </div>
        ))}
        {status && (
          <div className={`live-status ${status.phase}`}>
            {running && <span className="spinner" />} {status.note}
          </div>
        )}
        {trace.error && !status && <div className="live-status failed">{trace.error}</div>}
      </section>
    </div>
  );
}
