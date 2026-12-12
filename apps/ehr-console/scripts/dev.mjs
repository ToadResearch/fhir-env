// Runs the Rust backend and the Vite dev server together (one command, one preview port).
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const procs = [];
function run(cmd, args, name) {
  const p = spawn(cmd, args, { cwd: root, stdio: "inherit", env: process.env });
  p.on("exit", (code) => {
    console.log(`[dev] ${name} exited (${code})`);
    shutdown(code ?? 0);
  });
  procs.push(p);
}
function shutdown(code) {
  for (const p of procs) if (!p.killed) p.kill("SIGTERM");
  process.exit(code);
}
process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

run("cargo", ["run", "--release", "-q", "-p", "ehrc-server"], "ehrc-server");
run(path.join(root, "node_modules", ".bin", "vite"), ["web"], "vite");
