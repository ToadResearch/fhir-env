export interface Row {
  ref: string;
  type: string;
  id: string;
  section: string;
  date: string;
  end?: string;
  status: string;
  vstatus?: string;
  title: string;
  code?: string;
  csys?: string;
  cat?: string;
  enc?: string;
  foreign?: string;
  value?: string;
  num?: number;
  unit?: string;
  flag?: string;
  range?: string;
  ver?: string;
  hasText?: boolean;
  x?: Record<string, any>;
}

export interface PatientHeader {
  id: string;
  name: string;
  gender: string;
  birthDate: string;
  deceased: boolean;
  mrn: string;
  city: string;
  phone: string;
  language: string;
  race: string;
  ethnicity: string;
  marital: string;
}

export interface Chart {
  key: string;
  patient: PatientHeader;
  rows: Row[];
}

export interface PatientListItem {
  id: string;
  name: string;
  gender: string;
  birthDate: string;
  mrn: string;
  tasks: number;
  suites: string[];
  charts: { key: string; label: string }[];
}

export interface Meta {
  product: string;
  datasets: { key: string; label: string; restricted: boolean; notice: string; traces: number }[];
  suites: { dataset: string; key: string; label: string; tasks: number }[];
  env: { ok: boolean };
  profiles: string[];
}

export interface TraceMeta {
  id: string;
  run: string;
  suite: string;
  suiteLabel: string;
  model: string;
  live: boolean;
  harness: string;
  profile: string;
  taskId: string;
  family: string;
  subtype: string;
  patientId: string;
  strict: boolean | null;
  answer: boolean | null;
  reward: number | null;
  turns: number | null;
  calls: number | null;
  errors: number | null;
  failure: string[] | null;
  ungraded: boolean | null;
  unopenedNext: boolean | null;
  latency: number | null;
  prompt: string | null;
}

export interface Step {
  n: number;
  turn: number;
  tool: string;
  label: string;
  args: any;
  pending?: boolean;
  result?: string;
  bytes?: number;
  clipped?: boolean;
  status?: number | null;
  error?: boolean;
  truncated?: boolean;
  artifact?: string | null;
  budget?: string | null;
  next?: { url: string; opened: boolean };
  requested: string[];
  cited: string[];
  returned?: string[];
  mentioned?: string[];
}

export interface Turn {
  i: number;
  role: "assistant" | "user";
  reasoning?: string;
  content: string;
  steps: number[];
}

export interface Created {
  ref: string;
  step: number;
  method: string;
  title: string;
  status: string;
  inChart: boolean;
  json: string;
}

export interface Trace {
  id: string;
  run: string;
  dataset: string;
  suite: string;
  suiteLabel: string;
  model: string;
  chartKey: string;
  live: boolean;
  harness: string;
  profile: string;
  taskId: string;
  family: string;
  subtype: string;
  patientId: string;
  system: string;
  prompt: string;
  answerContract: string | null;
  asOf: string | null;
  referenceSteps: { method: string; path: string }[];
  writeEnabled: boolean;
  gold: { answer: any; evidence: string[]; optional: string[]; excluded: string[]; fields: Record<string, string[]> };
  finalText: string;
  modelAnswer: any;
  cited: string[];
  grade: Record<string, any> | null;
  ungraded: boolean;
  failureReasons: string[];
  error: string | null;
  metrics: Record<string, number | boolean | null>;
  turns: Turn[];
  steps: Step[];
  created: Created[];
}

export interface ExposureStep {
  n: number;
  exposed: Record<string, string[]>;
  match?: boolean;
  skipped?: boolean;
  status?: number;
}

export interface Replay {
  available: boolean;
  reason?: string;
  steps?: ExposureStep[];
  grade?: Record<string, any> | null;
}

export interface Endpoint {
  name: string;
  baseUrl: string;
  model: string;
  hasKey: boolean;
  note: string;
  reachable: boolean;
  models: string[];
}

export interface TaskItem {
  id: string;
  suite: string;
  suiteLabel: string;
  family: string;
  subtype: string;
  prompt: string;
  chartKey: string;
  writeEnabled: boolean;
  asOf: string | null;
}

/** How one chart resource relates to the active trace. */
export interface Touch {
  /** Steps whose output contained the resource (or, with replay, exposed it). */
  seen: number[];
  /** Steps that only referred to it (a reference inside another resource or a note). */
  mentioned: number[];
  /** Steps that asked for it by id. */
  requested: number[];
  cited: boolean;
  gold: boolean;
  optional: boolean;
  excluded: boolean;
  fields: string[];
}
