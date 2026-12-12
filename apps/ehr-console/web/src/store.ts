import { useSyncExternalStore } from "react";
import type { Chart, ExposureStep, Meta, PatientListItem, Replay, Row, Touch, Trace, TraceMeta } from "./types";

export const api = {
  async get<T>(path: string, params: Record<string, string> = {}): Promise<T> {
    const qs = new URLSearchParams(params).toString();
    const res = await fetch(`/api/${path}${qs ? `?${qs}` : ""}`);
    if (!res.ok) throw new Error((await res.text()) || res.statusText);
    return res.json();
  },
};

export interface Focus {
  refs: string[];
  primary: string | null;
  nonce: number;
  label: string;
}

export interface State {
  meta: Meta | null;
  dataset: string;
  patients: PatientListItem[];
  patientId: string | null;
  chartKey: string | null;
  chart: Chart | null;
  rowByRef: Map<string, Row>;
  chartLoading: boolean;
  error: string | null;
  activity: string;
  sub: Record<string, string>;
  selectedRef: string | null;
  traceList: TraceMeta[];
  trace: Trace | null;
  replay: Replay | null;
  liveExposure: ExposureStep[] | null;
  /** True while the open trace is the one streaming in (or just finished) on the Live tab. */
  liveActive: boolean;
  overlay: Map<string, Touch>;
  overlayOn: boolean;
  onlyTouched: boolean;
  hoverRefs: Set<string> | null;
  hoverSteps: Set<number> | null;
  focus: Focus | null;
  focusStep: { n: number; nonce: number } | null;
  panelTab: "traces" | "live";
  panelWidth: number;
}

const EMPTY_OVERLAY = new Map<string, Touch>();

let state: State = {
  meta: null,
  dataset: "synthea",
  patients: [],
  patientId: null,
  chartKey: null,
  chart: null,
  rowByRef: new Map(),
  chartLoading: false,
  error: null,
  activity: "summary",
  sub: {},
  selectedRef: null,
  traceList: [],
  trace: null,
  replay: null,
  liveExposure: null,
  liveActive: false,
  overlay: EMPTY_OVERLAY,
  overlayOn: true,
  onlyTouched: false,
  hoverRefs: null,
  hoverSteps: null,
  focus: null,
  focusStep: null,
  panelTab: "traces",
  panelWidth: 480,
};

const listeners = new Set<() => void>();
export function set(patch: Partial<State>) {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
}
export const get = () => state;
export function useStore<T>(selector: (s: State) => T): T {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => selector(state),
  );
}

// ---- chart sections ------------------------------------------------------------------------

export const ACTIVITIES: { key: string; label: string; sections: string[] }[] = [
  { key: "summary", label: "Summary", sections: [] },
  { key: "problems", label: "Problems", sections: ["problems"] },
  { key: "meds", label: "Medications", sections: ["meds", "mar"] },
  { key: "labs", label: "Labs & Results", sections: ["labs", "reports"] },
  { key: "vitals", label: "Vitals", sections: ["vitals"] },
  { key: "notes", label: "Notes", sections: ["notes"] },
  { key: "encounters", label: "Encounters", sections: ["encounters"] },
  { key: "orders", label: "Orders", sections: ["orders"] },
  { key: "procedures", label: "Procedures", sections: ["procedures"] },
  { key: "immunizations", label: "Immunizations", sections: ["immunizations"] },
  { key: "allergies", label: "Allergies", sections: ["allergies"] },
  { key: "careplans", label: "Care Plans", sections: ["careplans"] },
  { key: "social", label: "Social & Other", sections: ["social"] },
  { key: "all", label: "All Records", sections: [] },
];

const SECTION_HOME: Record<string, [string, string?]> = {
  problems: ["problems"],
  meds: ["meds", "orders"],
  mar: ["meds", "mar"],
  labs: ["labs", "results"],
  reports: ["labs", "reports"],
  vitals: ["vitals"],
  notes: ["notes"],
  encounters: ["encounters"],
  orders: ["orders"],
  procedures: ["procedures"],
  immunizations: ["immunizations"],
  allergies: ["allergies"],
  careplans: ["careplans"],
  social: ["social"],
};

export function homeOf(row: Row | undefined): [string, string?] {
  return (row && SECTION_HOME[row.section]) || ["all"];
}

// ---- loading ---------------------------------------------------------------------------------

export async function boot() {
  try {
    const meta = await api.get<Meta>("meta");
    set({ meta });
    await loadDataset(meta.datasets[0]?.key ?? "synthea");
  } catch (e) {
    set({ error: `Backend not reachable: ${(e as Error).message}` });
  }
}

export async function loadDataset(dataset: string) {
  set({ dataset, patients: [], traceList: [], trace: null, replay: null, overlay: EMPTY_OVERLAY, chart: null, patientId: null, chartKey: null });
  const [patients, traceList] = await Promise.all([
    api.get<PatientListItem[]>("patients", { dataset }),
    api.get<TraceMeta[]>("traces", { dataset }),
  ]);
  set({ patients, traceList });
  if (patients.length) await openPatient(patients[0].id);
}

export async function refreshTraceList() {
  set({ traceList: await api.get<TraceMeta[]>("traces", { dataset: state.dataset }) });
}

export async function openChart(chartKey: string, patientId: string) {
  if (state.chartKey === chartKey && state.chart) return;
  set({ chartLoading: true, chartKey, patientId, selectedRef: null });
  try {
    const chart = await api.get<Chart>("chart", { key: chartKey, patient: patientId });
    if (state.chartKey !== chartKey) return;
    set({ chart, rowByRef: new Map(chart.rows.map((r) => [r.ref, r])), chartLoading: false });
  } catch (e) {
    set({ chartLoading: false, error: (e as Error).message });
  }
}

/** Open a patient from the list. Leaves any trace that belongs to another patient. */
export async function openPatient(patientId: string, chartKey?: string) {
  const patient = state.patients.find((p) => p.id === patientId);
  if (!patient) return;
  if (state.trace && state.trace.patientId !== patientId) closeTrace();
  await openChart(chartKey ?? patient.charts[0].key, patientId);
}

// ---- trace <-> chart linking ----------------------------------------------------------------

function touchFor(map: Map<string, Touch>, ref: string): Touch {
  let t = map.get(ref);
  if (!t) {
    t = { seen: [], mentioned: [], requested: [], cited: false, gold: false, optional: false, excluded: false, fields: [] };
    map.set(ref, t);
  }
  return t;
}

export function buildOverlay(trace: Trace, exposure: ExposureStep[] | null | undefined): Map<string, Touch> {
  const map = new Map<string, Touch>();
  const exposed = new Map((exposure ?? []).map((e) => [e.n, e.exposed ?? {}]));
  for (const step of trace.steps) {
    const seen = new Set(step.returned ?? []);
    for (const [ref, fields] of Object.entries(exposed.get(step.n) ?? {})) {
      seen.add(ref);
      const t = touchFor(map, ref);
      for (const f of fields) if (!t.fields.includes(f)) t.fields.push(f);
    }
    for (const ref of seen) touchFor(map, ref).seen.push(step.n);
    for (const ref of step.mentioned ?? []) if (!seen.has(ref)) touchFor(map, ref).mentioned.push(step.n);
    for (const ref of step.requested ?? []) touchFor(map, ref).requested.push(step.n);
  }
  for (const ref of trace.cited) touchFor(map, ref).cited = true;
  for (const ref of trace.gold.evidence) touchFor(map, ref).gold = true;
  for (const ref of trace.gold.optional) touchFor(map, ref).optional = true;
  for (const ref of trace.gold.excluded) touchFor(map, ref).excluded = true;
  return map;
}

/** Refs a step touched, strongest first. */
export function stepRefs(trace: Trace, n: number, exposure: ExposureStep[] | null | undefined): string[] {
  const step = trace.steps.find((s) => s.n === n);
  if (!step) return [];
  const out = new Set<string>([...(step.requested ?? []), ...(step.returned ?? [])]);
  const exp = exposure?.find((e) => e.n === n)?.exposed;
  if (exp) Object.keys(exp).forEach((r) => out.add(r));
  step.cited.forEach((r) => out.add(r));
  if (!out.size) (step.mentioned ?? []).forEach((r) => out.add(r));
  return [...out];
}

export const exposureOf = (s: State) => (s.liveActive ? s.liveExposure : s.replay?.steps) ?? null;

export async function openTrace(id: string) {
  const trace = await api.get<Trace>("trace", { id });
  set({ trace, replay: null, liveExposure: null, liveActive: false, overlay: buildOverlay(trace, null), panelTab: "traces", hoverRefs: null, hoverSteps: null, focus: null });
  await openChart(trace.chartKey, trace.patientId);
  try {
    const replay = await api.get<Replay>("trace/replay", { id });
    if (get().trace?.id !== id) return;
    set({ replay, overlay: buildOverlay(trace, replay.steps) });
  } catch {
    /* linking still works from the recorded tool output */
  }
}

export function setLiveTrace(trace: Trace, exposure: ExposureStep[]) {
  set({ trace, liveExposure: exposure, liveActive: true, replay: null, overlay: buildOverlay(trace, exposure) });
}

export function closeTrace() {
  set({ trace: null, replay: null, liveExposure: null, liveActive: false, overlay: EMPTY_OVERLAY, hoverRefs: null, hoverSteps: null, focus: null, onlyTouched: false });
}

let nonce = 0;

/** Trace -> chart: jump to the resources, scroll the first into view and flash them all. */
export function focusRefs(refs: string[], label: string, primary?: string) {
  const inChart = refs.filter((r) => state.rowByRef.has(r));
  const first = primary && state.rowByRef.has(primary) ? primary : inChart[0] ?? null;
  const patch: Partial<State> = { focus: { refs, primary: first, nonce: ++nonce, label } };
  if (first) {
    const [activity, sub] = homeOf(state.rowByRef.get(first));
    // Stay put when the current view already shows the record.
    const here = state.activity === "all";
    if (!here) {
      patch.activity = activity;
      if (sub) patch.sub = { ...state.sub, [activity]: sub };
    }
    if (state.onlyTouched && !state.overlay.get(first)?.seen.length) patch.onlyTouched = false;
  }
  set(patch);
}

/** Chart -> trace: select a record, show every step that touched it. */
export function selectRef(ref: string | null) {
  const patch: Partial<State> = { selectedRef: ref };
  if (ref && state.trace) {
    const t = state.overlay.get(ref);
    const first = t ? [...t.requested, ...t.seen, ...t.mentioned].sort((a, b) => a - b)[0] : undefined;
    if (first !== undefined) patch.focusStep = { n: first, nonce: ++nonce };
  }
  set(patch);
}

export function focusStep(n: number) {
  set({ focusStep: { n, nonce: ++nonce }, panelTab: state.liveActive ? "live" : "traces" });
}

export function hoverRefs(refs: string[] | null) {
  if (!refs && !state.hoverRefs) return;
  set({ hoverRefs: refs ? new Set(refs) : null });
}

export function hoverRow(ref: string | null) {
  if (!state.trace) return;
  if (!ref) {
    if (state.hoverSteps) set({ hoverSteps: null });
    return;
  }
  const t = state.overlay.get(ref);
  const steps = t ? new Set([...t.seen, ...t.mentioned, ...t.requested]) : null;
  set({ hoverSteps: steps && steps.size ? steps : null });
}

export function goto(activity: string, sub?: string) {
  set({ activity, sub: sub ? { ...state.sub, [activity]: sub } : state.sub });
}
