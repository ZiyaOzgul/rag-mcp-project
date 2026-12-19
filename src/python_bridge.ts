import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PROJECT_ROOT = path.resolve(__dirname, "..");

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

export function resolvePythonBinary(): string {
  const candidates = [
    path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe"), // Windows venv
    path.join(PROJECT_ROOT, ".venv", "bin", "python"), // POSIX venv
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return process.platform === "win32" ? "python" : "python3";
}

/**
 * Persistent UTF-8 JSON-RPC bridge to the Python Hybrid RAG daemon.
 * Routes all diagnostic logs to stderr so MCP stdio JSON-RPC frames remain pure.
 */
export class PythonRagBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();
  private rl: readline.Interface | null = null;
  private startingPromise: Promise<void> | null = null;

  async ensureStarted(): Promise<void> {
    if (this.proc && !this.proc.killed) return;
    if (this.startingPromise) return this.startingPromise;

    this.startingPromise = new Promise<void>((resolve, reject) => {
      const pyBin = resolvePythonBinary();
      const pythonPath = path.join(PROJECT_ROOT, "python");
      const env = {
        ...process.env,
        PYTHONUTF8: "1",
        PYTHONIOENCODING: "utf-8",
        PYTHONPATH: process.env.PYTHONPATH
          ? `${pythonPath}${path.delimiter}${process.env.PYTHONPATH}`
          : pythonPath,
      };

      const proc = spawn(pyBin, ["-m", "rag_engine.bridge_daemon"], {
        cwd: PROJECT_ROOT,
        env,
        stdio: ["pipe", "pipe", "pipe"],
      });

      this.proc = proc;
      proc.stderr.on("data", (chunk: Buffer) => {
        // Strictly stderr — never write diagnostics to stdout on MCP stdio servers
        process.stderr.write(chunk);
      });

      this.rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
      this.rl.on("line", (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        try {
          const msg = JSON.parse(trimmed) as {
            id?: number;
            ok?: boolean;
            result?: unknown;
            error?: string;
          };
          if (typeof msg.id !== "number") return;
          const entry = this.pending.get(msg.id);
          if (!entry) return;
          this.pending.delete(msg.id);
          clearTimeout(entry.timer);
          if (msg.ok) {
            entry.resolve(msg.result);
          } else {
            entry.reject(new Error(msg.error || "Unknown Python bridge error"));
          }
        } catch (err) {
          process.stderr.write(`[python-bridge] failed to parse stdout JSON: ${String(err)}\n`);
        }
      });

      proc.on("exit", (code, signal) => {
        const err = new Error(`Python bridge exited (code=${code}, signal=${signal})`);
        for (const [, p] of this.pending) {
          clearTimeout(p.timer);
          p.reject(err);
        }
        this.pending.clear();
        this.proc = null;
        this.startingPromise = null;
      });

      proc.on("error", (err) => {
        this.proc = null;
        this.startingPromise = null;
        reject(err);
      });

      // Verify readiness via ping (models preload silently inside daemon)
      this.call("ping", {}, 45000)
        .then(() => resolve())
        .catch((err) => {
          this.startingPromise = null;
          reject(err);
        });
    });

    return this.startingPromise;
  }

  async call<T>(method: string, params: Record<string, unknown>, timeoutMs = 45000): Promise<T> {
    if (!this.proc) {
      await this.ensureStarted();
    }
    const proc = this.proc;
    if (!proc) {
      throw new Error("Python bridge failed to start");
    }

    const id = this.nextId++;
    const payload = JSON.stringify({ id, method, params }) + "\n";

    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Python bridge timeout after ${timeoutMs}ms on method '${method}'`));
      }, timeoutMs);

      this.pending.set(id, {
        resolve: (v) => resolve(v as T),
        reject,
        timer,
      });

      proc.stdin.write(payload, "utf-8", (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }

  dispose(): void {
    if (this.rl) {
      this.rl.close();
      this.rl = null;
    }
    if (this.proc && !this.proc.killed) {
      this.proc.kill();
    }
    this.proc = null;
  }
}
