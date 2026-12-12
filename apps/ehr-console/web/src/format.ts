import type { Row } from "./types";

export function fmtDate(iso: string | undefined | null, time = false): string {
  if (!iso) return "";
  const date = iso.slice(0, 10);
  if (!time || iso.length < 16) return date;
  return `${date} ${iso.slice(11, 16)}`;
}

export function ageAt(birthDate: string, asOf: string): string {
  if (!birthDate || !asOf) return "";
  const [by, bm, bd] = birthDate.slice(0, 10).split("-").map(Number);
  const [y, m, d] = asOf.slice(0, 10).split("-").map(Number);
  let age = y - by;
  if (m < bm || (m === bm && d < bd)) age -= 1;
  return age >= 0 && age < 130 ? `${age} y` : "";
}

export function shortId(id: string, n = 8): string {
  return id.length > n + 4 ? `${id.slice(0, n)}…` : id;
}

export function mrnOf(mrn: string, id: string): string {
  const v = mrn || id;
  return v.length > 14 ? v.slice(0, 8).toUpperCase() : v;
}

const GOOD = new Set(["active", "final", "finished", "completed", "current", "confirmed", "in-progress", "requested"]);
const WARN = new Set(["preliminary", "amended", "corrected", "on-hold", "planned", "draft", "unknown", "registered", "provisional"]);
const BAD = new Set(["entered-in-error", "cancelled", "stopped", "revoked", "refuted", "not-done", "superseded", "inactive", "rejected"]);

export function statusTone(status: string): string {
  if (BAD.has(status)) return status === "entered-in-error" ? "bad strong" : "bad";
  if (WARN.has(status)) return "warn";
  if (GOOD.has(status)) return "ok";
  return "";
}

export function flagTone(flag: string | undefined): string {
  if (!flag) return "";
  if (["H", "HH", "L", "LL", "A", "AA", "abnormal"].includes(flag)) return flag.length === 2 ? "bad strong" : "bad";
  return "";
}

export function sex(g: string): string {
  return g ? g[0].toUpperCase() + g.slice(1) : "";
}

export const titleCase = (s: string) => s.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export function latestDate(rows: Row[]): string {
  let max = "";
  for (const r of rows) if (r.date > max && r.section !== "careplans") max = r.date;
  return max.slice(0, 10);
}

export function typeCounts(refs: string[]): [string, number][] {
  const m = new Map<string, number>();
  for (const r of refs) {
    const t = r.split("/")[0];
    m.set(t, (m.get(t) ?? 0) + 1);
  }
  return [...m.entries()].sort((a, b) => b[1] - a[1]);
}

export const TYPE_SHORT: Record<string, string> = {
  Observation: "Obs", Condition: "Cond", MedicationRequest: "MedReq", MedicationAdministration: "MedAdmin",
  MedicationStatement: "MedStmt", MedicationDispense: "MedDisp", DiagnosticReport: "Report", DocumentReference: "Note",
  Encounter: "Enc", AllergyIntolerance: "Allergy", ServiceRequest: "Order", Immunization: "Imm", Procedure: "Proc",
  Patient: "Patient", CarePlan: "CarePlan", CareTeam: "CareTeam", Provenance: "Prov", Organization: "Org",
};
