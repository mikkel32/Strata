import * as cp from "child_process";
import * as fs from "fs";
import * as http from "http";
import * as https from "https";
import * as path from "path";
import * as vscode from "vscode";

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

interface HttpJsonResult {
  status: number;
  data: Record<string, unknown>;
}

/**
 * Zero-dependency HTTP/HTTPS JSON request helper for talking to local `strata-serve`.
 */
function httpJsonRequest(
  baseUrl: string,
  method: "GET" | "POST",
  reqPath: string,
  payload?: Record<string, unknown>,
  timeoutMs = 5000
): Promise<HttpJsonResult> {
  return new Promise((resolve, reject) => {
    let parsed: URL;
    try {
      parsed = new URL(reqPath, baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`);
    } catch (err) {
      reject(err instanceof Error ? err : new Error(String(err)));
      return;
    }
    const isHttps = parsed.protocol === "https:";
    const mod = isHttps ? https : http;
    const bodyStr = payload !== undefined ? JSON.stringify(payload) : undefined;
    const headers: Record<string, string | number> = {
      Accept: "application/json",
    };
    if (bodyStr !== undefined) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = Buffer.byteLength(bodyStr, "utf8");
    }
    const req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (isHttps ? 443 : 80),
        path: `${parsed.pathname}${parsed.search}`,
        method,
        headers,
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          try {
            const data = text.trim().length > 0 ? (JSON.parse(text) as Record<string, unknown>) : {};
            resolve({ status: res.statusCode ?? 0, data });
          } catch (err) {
            reject(new Error(`invalid JSON from strata-serve: ${String(err)}`));
          }
        });
      }
    );
    req.on("timeout", () => {
      req.destroy(new Error("strata-serve request timed out"));
    });
    req.on("error", (err: Error) => reject(err));
    if (bodyStr !== undefined) {
      req.write(bodyStr, "utf8");
    }
    req.end();
  });
}

/**
 * Self-contained, zero-external-npm-dependency JSON-RPC 2.0 stdio LSP client for `strata-lsp`.
 * Works immediately when installed from `strata-lang-3.0.0.vsix` without requiring `node_modules`.
 */
class StrataStdioLspClient {
  private proc: cp.ChildProcessWithoutNullStreams | undefined;
  private rxBuf: Buffer = Buffer.alloc(0);
  private nextId = 1;
  private readonly pending = new Map<number, PendingRequest>();
  private readonly diagnostics: vscode.DiagnosticCollection;
  private readonly output: vscode.OutputChannel;
  private initialized = false;

  constructor(diagnostics: vscode.DiagnosticCollection, output: vscode.OutputChannel) {
    this.diagnostics = diagnostics;
    this.output = output;
  }

  private traceEnabled(): boolean {
    const mode = vscode.workspace.getConfiguration("strata").get<string>("trace.server", "off");
    return mode === "messages" || mode === "verbose";
  }

  public async start(serverPath: string): Promise<void> {
    this.stop();
    this.output.appendLine(`[strata-lsp] starting: ${serverPath}`);
    const child = cp.spawn(serverPath, [], { stdio: ["pipe", "pipe", "pipe"] });
    this.proc = child;
    this.rxBuf = Buffer.alloc(0);

    child.stdout.on("data", (chunk: Buffer) => this.onStdout(chunk));
    child.stderr.on("data", (chunk: Buffer) => {
      this.output.appendLine(`[strata-lsp stderr] ${chunk.toString("utf8").trimEnd()}`);
    });
    child.on("error", (err: Error) => {
      this.output.appendLine(`[strata-lsp error] ${err.message}`);
    });
    child.on("exit", (code: number | null) => {
      this.output.appendLine(`[strata-lsp] exited with code ${code ?? -1}`);
      this.initialized = false;
      for (const [, p] of this.pending) {
        p.reject(new Error("strata-lsp exited"));
      }
      this.pending.clear();
    });

    const folders = vscode.workspace.workspaceFolders;
    const rootUri = folders && folders.length > 0 ? folders[0].uri.toString() : null;
    await this.sendRequest("initialize", {
      processId: process.pid,
      rootUri,
      capabilities: {
        textDocument: {
          synchronization: { didSave: true },
          hover: { contentFormat: ["markdown", "plaintext"] },
          definition: {},
          publishDiagnostics: {},
        },
      },
    });
    this.sendNotification("initialized", {});
    this.initialized = true;

    for (const doc of vscode.workspace.textDocuments) {
      if (doc.languageId === "strata") {
        this.didOpen(doc);
      }
    }
  }

  public stop(): void {
    if (!this.proc) {
      return;
    }
    try {
      if (this.initialized) {
        this.sendNotification("exit", null);
      }
      this.proc.kill();
    } catch {
      // ignore teardown errors
    }
    this.proc = undefined;
    this.initialized = false;
    this.diagnostics.clear();
  }

  private writeMessage(payload: Record<string, unknown>): void {
    if (!this.proc || !this.proc.stdin.writable) {
      return;
    }
    const body = Buffer.from(JSON.stringify(payload), "utf8");
    const header = Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, "ascii");
    if (this.traceEnabled()) {
      this.output.appendLine(`[client -> server] ${body.toString("utf8")}`);
    }
    this.proc.stdin.write(Buffer.concat([header, body]));
  }

  public sendNotification(method: string, params: unknown): void {
    this.writeMessage({ jsonrpc: "2.0", method, params });
  }

  public sendRequest(method: string, params: unknown): Promise<unknown> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.writeMessage({ jsonrpc: "2.0", id, method, params });
    });
  }

  private onStdout(chunk: Buffer): void {
    this.rxBuf = Buffer.concat([this.rxBuf, chunk]);
    while (true) {
      const headerEnd = this.rxBuf.indexOf("\r\n\r\n");
      if (headerEnd < 0) {
        return;
      }
      const headerText = this.rxBuf.slice(0, headerEnd).toString("ascii");
      const match = /Content-Length:\s*(\d+)/i.exec(headerText);
      if (!match) {
        this.rxBuf = this.rxBuf.slice(headerEnd + 4);
        continue;
      }
      const contentLen = parseInt(match[1], 10);
      const totalLen = headerEnd + 4 + contentLen;
      if (this.rxBuf.length < totalLen) {
        return;
      }
      const bodyStr = this.rxBuf.slice(headerEnd + 4, totalLen).toString("utf8");
      this.rxBuf = this.rxBuf.slice(totalLen);
      if (this.traceEnabled()) {
        this.output.appendLine(`[server -> client] ${bodyStr}`);
      }
      try {
        const msg = JSON.parse(bodyStr) as Record<string, unknown>;
        this.handleMessage(msg);
      } catch (err) {
        this.output.appendLine(`[strata-lsp parse error] ${String(err)}`);
      }
    }
  }

  private handleMessage(msg: Record<string, unknown>): void {
    if (typeof msg.id === "number" && this.pending.has(msg.id)) {
      const entry = this.pending.get(msg.id)!;
      this.pending.delete(msg.id);
      if (msg.error) {
        entry.reject(new Error(JSON.stringify(msg.error)));
      } else {
        entry.resolve(msg.result);
      }
      return;
    }
    if (msg.method === "textDocument/publishDiagnostics" && msg.params && typeof msg.params === "object") {
      this.applyDiagnostics(msg.params as Record<string, unknown>);
    }
  }

  private applyDiagnostics(params: Record<string, unknown>): void {
    const uriStr = typeof params.uri === "string" ? params.uri : "";
    const rawDiags = Array.isArray(params.diagnostics) ? params.diagnostics : [];
    if (!uriStr) {
      return;
    }
    const uri = vscode.Uri.parse(uriStr);
    const converted: vscode.Diagnostic[] = [];
    for (const item of rawDiags) {
      if (!item || typeof item !== "object") {
        continue;
      }
      const d = item as Record<string, unknown>;
      const r = (d.range ?? {}) as Record<string, Record<string, number>>;
      const sLine = r.start?.line ?? 0;
      const sChar = r.start?.character ?? 0;
      const eLine = r.end?.line ?? sLine;
      const eChar = r.end?.character ?? sChar + 1;
      const range = new vscode.Range(sLine, sChar, eLine, eChar);
      const sevNum = typeof d.severity === "number" ? d.severity : 1;
      const severity =
        sevNum === 1
          ? vscode.DiagnosticSeverity.Error
          : sevNum === 2
            ? vscode.DiagnosticSeverity.Warning
            : sevNum === 3
              ? vscode.DiagnosticSeverity.Information
              : vscode.DiagnosticSeverity.Hint;
      const diag = new vscode.Diagnostic(range, String(d.message ?? ""), severity);
      diag.source = typeof d.source === "string" ? d.source : "strata-lsp";
      if (typeof d.code === "string" || typeof d.code === "number") {
        diag.code = d.code;
      }
      converted.push(diag);
    }
    this.diagnostics.set(uri, converted);
  }

  public didOpen(doc: vscode.TextDocument): void {
    if (!this.initialized || doc.languageId !== "strata") {
      return;
    }
    this.sendNotification("textDocument/didOpen", {
      textDocument: {
        uri: doc.uri.toString(),
        languageId: doc.languageId,
        version: doc.version,
        text: doc.getText(),
      },
    });
  }

  public didChange(doc: vscode.TextDocument): void {
    if (!this.initialized || doc.languageId !== "strata") {
      return;
    }
    this.sendNotification("textDocument/didChange", {
      textDocument: { uri: doc.uri.toString(), version: doc.version },
      contentChanges: [{ text: doc.getText() }],
    });
  }

  public didClose(doc: vscode.TextDocument): void {
    if (!this.initialized || doc.languageId !== "strata") {
      return;
    }
    this.sendNotification("textDocument/didClose", {
      textDocument: { uri: doc.uri.toString() },
    });
    this.diagnostics.delete(doc.uri);
  }

  public async hover(doc: vscode.TextDocument, pos: vscode.Position): Promise<vscode.Hover | null> {
    if (!this.initialized) {
      return null;
    }
    const res = (await this.sendRequest("textDocument/hover", {
      textDocument: { uri: doc.uri.toString() },
      position: { line: pos.line, character: pos.character },
    })) as Record<string, unknown> | null;
    if (!res || !res.contents) {
      return null;
    }
    const contents = res.contents as Record<string, unknown> | string;
    const text = typeof contents === "string" ? contents : String(contents.value ?? "");
    return text.length > 0 ? new vscode.Hover(new vscode.MarkdownString(text)) : null;
  }

  public async definition(
    doc: vscode.TextDocument,
    pos: vscode.Position
  ): Promise<vscode.Location | null> {
    if (!this.initialized) {
      return null;
    }
    const res = (await this.sendRequest("textDocument/definition", {
      textDocument: { uri: doc.uri.toString() },
      position: { line: pos.line, character: pos.character },
    })) as Record<string, unknown> | null;
    if (!res || typeof res.uri !== "string") {
      return null;
    }
    const r = (res.range ?? {}) as Record<string, Record<string, number>>;
    const range = new vscode.Range(
      r.start?.line ?? 0,
      r.start?.character ?? 0,
      r.end?.line ?? 0,
      r.end?.character ?? 0
    );
    return new vscode.Location(vscode.Uri.parse(res.uri), range);
  }
}

let client: StrataStdioLspClient | undefined;
let statusTimer: ReturnType<typeof setInterval> | undefined;

function copilotConfig(): {
  enabled: boolean;
  serverUrl: string;
  sessionId: string;
  maxTokens: number;
  maxThoughtTicks: number;
} {
  const cfg = vscode.workspace.getConfiguration("strata");
  const rawK = cfg.get<number>("copilot.maxThoughtTicks", 1);
  return {
    enabled: cfg.get<boolean>("copilot.enabled", false),
    serverUrl: cfg.get<string>("copilot.serverUrl", "http://127.0.0.1:8080"),
    sessionId: cfg.get<string>("copilot.sessionId", "workspace"),
    maxTokens: cfg.get<number>("copilot.maxTokens", 48),
    maxThoughtTicks: Math.max(1, Math.min(8, Math.round(rawK))),
  };
}

function resolveExecutable(settingKey: string, defaultName: string): string {
  const config = vscode.workspace.getConfiguration("strata");
  const configured = config.get<string>(settingKey, defaultName);
  if (configured !== defaultName && configured.trim().length > 0) {
    return configured;
  }
  const exe = process.platform === "win32" ? `${defaultName}.exe` : defaultName;
  const folders = vscode.workspace.workspaceFolders;
  if (folders && folders.length > 0) {
    const root = folders[0].uri.fsPath;
    for (const rel of [
      path.join("dist", exe),
      path.join("target", "release", exe),
      path.join("target", "debug", exe),
    ]) {
      const candidate = path.join(root, rel);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
  }
  return configured;
}

function formatCompactTokens(n: number): string {
  if (n >= 1_000_000) {
    return `${(n / 1_000_000).toFixed(1)}M`;
  }
  if (n >= 1_000) {
    return `${(n / 1_000).toFixed(1)}k`;
  }
  return `${n}`;
}

async function refreshBrainStatusBar(item: vscode.StatusBarItem): Promise<void> {
  const cfg = copilotConfig();
  try {
    const res = await httpJsonRequest(
      cfg.serverUrl,
      "GET",
      `/v1/sessions/${encodeURIComponent(cfg.sessionId)}/status`,
      undefined,
      1500
    );
    if (res.status !== 200) {
      item.text = "$(pulse) Strata: offline";
      item.tooltip = `strata-serve unreachable at ${cfg.serverUrl}`;
      return;
    }
    const d = res.data;
    const seqLen = typeof d.seq_len === "number" ? d.seq_len : 0;
    const vramMib = typeof d.vram_mib === "number" ? d.vram_mib : 0;
    const plastic = d.plasticity_enabled !== false;
    const sleeping = d.consolidating === true;
    const dreaming = d.dreaming === true;
    const dreamRuns = typeof d.dream_runs === "number" ? d.dream_runs : 0;
    const ep = typeof d.episodic_entries === "number" ? d.episodic_entries : 0;
    const stateTag = dreaming
      ? "DREAMING"
      : sleeping
        ? "SLEEPING"
        : plastic
          ? "Plastic ON"
          : "Plastic OFF";
    item.text = `$(sparkle) Strata: ${stateTag} | K=${cfg.maxThoughtTicks} | ${formatCompactTokens(seqLen)} tok | ${vramMib.toFixed(0)} MiB`;
    item.tooltip =
      `Session: ${cfg.sessionId}\nModel: ${String(d.model_id ?? "strata3")}\n` +
      `Ingested tokens: ${seqLen}\nEpisodic n-grams: ${ep}\nDream runs: ${dreamRuns}\n` +
      `Latent Thought K: ${cfg.maxThoughtTicks}\n` +
      `VRAM: ${vramMib.toFixed(1)} MiB | FIM Inline: ${cfg.enabled ? "ON" : "OFF (opt-in)"}\n` +
      `Click to toggle Living Plasticity`;
  } catch {
    item.text = "$(circle-slash) Strata: offline";
    item.tooltip = `Start strata-serve at ${cfg.serverUrl} to activate Living Copilot`;
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const diagnostics = vscode.languages.createDiagnosticCollection("strata");
  const output = vscode.window.createOutputChannel("Strata Language Server");
  client = new StrataStdioLspClient(diagnostics, output);

  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 95);
  statusBar.command = "strata.togglePlasticity";
  statusBar.text = "$(pulse) Strata: connecting...";
  statusBar.show();

  const startServer = (): void => {
    const serverPath = resolveExecutable("lspPath", "strata-lsp");
    const hasStrataDoc = vscode.workspace.textDocuments.some((d) => d.languageId === "strata");
    if (hasStrataDoc || fs.existsSync(serverPath)) {
      void client?.start(serverPath);
    }
  };

  const inlineProvider: vscode.InlineCompletionItemProvider = {
    async provideInlineCompletionItems(
      document: vscode.TextDocument,
      position: vscode.Position,
      _ctx: vscode.InlineCompletionContext,
      token: vscode.CancellationToken
    ): Promise<vscode.InlineCompletionItem[]> {
      const cfg = copilotConfig();
      if (!cfg.enabled || token.isCancellationRequested) {
        return [];
      }
      const prefixStart = Math.max(0, position.line - 40);
      const suffixEnd = Math.min(document.lineCount - 1, position.line + 20);
      const prefix = document.getText(new vscode.Range(new vscode.Position(prefixStart, 0), position));
      const suffix = document.getText(
        new vscode.Range(position, document.lineAt(suffixEnd).range.end)
      );
      if (prefix.trim().length === 0) {
        return [];
      }
      try {
        const res = await httpJsonRequest(
          cfg.serverUrl,
          "POST",
          "/v1/completions",
          {
            prompt: prefix,
            suffix,
            max_tokens: cfg.maxTokens,
            temperature: 0.0,
            repetition_penalty: 1.12,
            session_id: cfg.sessionId,
            max_thought_ticks: cfg.maxThoughtTicks,
            stop: ["\n\n", "<|im_end|>", "<|file_sep|>"],
          },
          4000
        );
        if (token.isCancellationRequested || res.status !== 200) {
          return [];
        }
        const choices = Array.isArray(res.data.choices) ? res.data.choices : [];
        const first = choices[0] as Record<string, unknown> | undefined;
        const text = typeof first?.text === "string" ? first.text : "";
        if (text.length === 0) {
          return [];
        }
        return [new vscode.InlineCompletionItem(text, new vscode.Range(position, position))];
      } catch {
        return [];
      }
    },
  };

  const cmdIngestWorkspace = vscode.commands.registerCommand("strata.ingestWorkspace", async () => {
    const folders = vscode.workspace.workspaceFolders;
    if (!folders || folders.length === 0) {
      void vscode.window.showWarningMessage("Strata Copilot: Open a workspace folder first.");
      return;
    }
    const cfg = copilotConfig();
    const cli = resolveExecutable("cliPath", "strata");
    const root = folders[0].uri.fsPath;
    output.appendLine(`[strata watch] ingesting workspace ${root} -> session ${cfg.sessionId}`);
    const proc = cp.spawn(
      cli,
      ["watch", root, "--session", cfg.sessionId, "--server", cfg.serverUrl, "--ingest-now", "--once"],
      { stdio: ["ignore", "pipe", "pipe"] }
    );
    let outBuf = "";
    let errBuf = "";
    proc.stdout.on("data", (c: Buffer) => {
      outBuf += c.toString("utf8");
    });
    proc.stderr.on("data", (c: Buffer) => {
      errBuf += c.toString("utf8");
    });
    proc.on("close", (code: number | null) => {
      void refreshBrainStatusBar(statusBar);
      if (code === 0) {
        void vscode.window.showInformationMessage(`Strata Copilot: ${outBuf.trim() || "Workspace ingested."}`);
      } else {
        void vscode.window.showErrorMessage(`Strata Copilot ingest failed: ${errBuf.trim() || `exit ${code}`}`);
      }
    });
  });

  const cmdTriggerSleep = vscode.commands.registerCommand("strata.triggerSleep", async () => {
    const cfg = copilotConfig();
    try {
      const res = await httpJsonRequest(
        cfg.serverUrl,
        "POST",
        `/v1/sessions/${encodeURIComponent(cfg.sessionId)}/consolidate`,
        { mode: "zero-forget" },
        5000
      );
      void refreshBrainStatusBar(statusBar);
      void vscode.window.showInformationMessage(
        `Strata Sleep (${cfg.sessionId}): ${String(res.data.status ?? "ok")}`
      );
    } catch (err) {
      void vscode.window.showErrorMessage(`Strata Sleep failed: ${String(err)}`);
    }
  });

  const cmdTogglePlasticity = vscode.commands.registerCommand("strata.togglePlasticity", async () => {
    const cfg = copilotConfig();
    try {
      const res = await httpJsonRequest(
        cfg.serverUrl,
        "POST",
        `/v1/sessions/${encodeURIComponent(cfg.sessionId)}/toggle_plasticity`,
        {},
        3000
      );
      const enabled = res.data.plasticity_enabled !== false;
      void refreshBrainStatusBar(statusBar);
      void vscode.window.showInformationMessage(
        `Strata Living Plasticity (${cfg.sessionId}): ${enabled ? "ON" : "OFF"}`
      );
    } catch (err) {
      void vscode.window.showWarningMessage(`Strata Copilot unreachable: ${String(err)}`);
    }
  });

  const cmdDiffEditSelection = vscode.commands.registerCommand("strata.diffEditSelection", async () => {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      void vscode.window.showWarningMessage("Strata DiffEdit: Open an editor first.");
      return;
    }
    const cfg = copilotConfig();
    const doc = editor.document;
    const sel = editor.selection;
    const selectedText = doc.getText(sel);
    const hasMask = selectedText.includes("<|diff_mask|>");
    const prefixStart = Math.max(0, sel.start.line - 20);
    const suffixEnd = Math.min(doc.lineCount - 1, sel.end.line + 20);
    const template = hasMask
      ? selectedText
      : `${doc.getText(new vscode.Range(new vscode.Position(prefixStart, 0), sel.start))}<|diff_mask|>${doc.getText(new vscode.Range(sel.end, doc.lineAt(suffixEnd).range.end))}`;
    try {
      const res = await httpJsonRequest(
        cfg.serverUrl,
        "POST",
        "/v1/diffedit",
        {
          template,
          steps: 6,
          max_hole_tokens: Math.max(16, cfg.maxTokens),
          session_id: cfg.sessionId,
        },
        10000
      );
      if (res.status !== 200) {
        void vscode.window.showErrorMessage(`Strata DiffEdit failed (HTTP ${res.status})`);
        return;
      }
      const fills = Array.isArray(res.data.hole_fills) ? res.data.hole_fills : [];
      const replacement = hasMask
        ? String(res.data.assembled_code ?? selectedText)
        : String(fills[0] ?? "");
      if (replacement.length > 0) {
        await editor.edit((eb) => {
          eb.replace(sel, replacement);
        });
      }
      const tokS = typeof res.data.effective_tok_s === "number" ? res.data.effective_tok_s : 0;
      void vscode.window.showInformationMessage(
        `Strata 3.0 DiffEdit applied (${String(res.data.total_tokens_filled ?? 0)} tok @ ${tokS.toFixed(0)} tok/s)`
      );
    } catch (err) {
      void vscode.window.showErrorMessage(`Strata DiffEdit failed: ${String(err)}`);
    }
  });

  const cmdRunDreamCycle = vscode.commands.registerCommand("strata.runDreamCycle", async () => {
    const cfg = copilotConfig();
    try {
      const res = await httpJsonRequest(
        cfg.serverUrl,
        "POST",
        `/v1/sessions/${encodeURIComponent(cfg.sessionId)}/dream`,
        { cycles: 2, verifiers: "python,rustc,strata" },
        5000
      );
      void refreshBrainStatusBar(statusBar);
      void vscode.window.showInformationMessage(
        `Strata 3.0 Dream Cycle (${cfg.sessionId}): ${String(res.data.status ?? "started")} (runs=${String(res.data.dream_runs ?? 0)})`
      );
    } catch (err) {
      void vscode.window.showErrorMessage(`Strata 3.0 Dream Cycle failed: ${String(err)}`);
    }
  });

  const cmdToggleThoughtDepth = vscode.commands.registerCommand("strata.toggleThoughtDepth", async () => {
    const wsCfg = vscode.workspace.getConfiguration("strata");
    const cur = wsCfg.get<number>("copilot.maxThoughtTicks", 1);
    const next = cur < 4 ? 4 : cur < 8 ? 8 : 1;
    await wsCfg.update("copilot.maxThoughtTicks", next, vscode.ConfigurationTarget.Global);
    void refreshBrainStatusBar(statusBar);
    void vscode.window.showInformationMessage(`Strata 3.0 Latent Thought Depth: K=${next}`);
  });

  context.subscriptions.push(
    diagnostics,
    output,
    statusBar,
    vscode.workspace.onDidOpenTextDocument((doc) => client?.didOpen(doc)),
    vscode.workspace.onDidChangeTextDocument((e) => client?.didChange(e.document)),
    vscode.workspace.onDidCloseTextDocument((doc) => client?.didClose(doc)),
    vscode.languages.registerHoverProvider("strata", {
      provideHover: (doc, pos) => client?.hover(doc, pos) ?? null,
    }),
    vscode.languages.registerDefinitionProvider("strata", {
      provideDefinition: (doc, pos) => client?.definition(doc, pos) ?? null,
    }),
    vscode.languages.registerDocumentFormattingEditProvider("strata", {
      provideDocumentFormattingEdits: (doc) => {
        const cli = resolveExecutable("cliPath", "strata");
        const res = cp.spawnSync(cli, ["fmt", "--stdout", doc.uri.fsPath], { encoding: "utf8" });
        if (res.status !== 0 || !res.stdout) {
          return [];
        }
        const fullRange = new vscode.Range(
          doc.positionAt(0),
          doc.positionAt(doc.getText().length)
        );
        return [vscode.TextEdit.replace(fullRange, res.stdout)];
      },
    }),
    vscode.languages.registerInlineCompletionItemProvider({ pattern: "**/*" }, inlineProvider),
    vscode.commands.registerCommand("strata.restartLsp", startServer),
    cmdIngestWorkspace,
    cmdTriggerSleep,
    cmdTogglePlasticity,
    cmdDiffEditSelection,
    cmdRunDreamCycle,
    cmdToggleThoughtDepth,
    {
      dispose: () => {
        if (statusTimer) {
          clearInterval(statusTimer);
          statusTimer = undefined;
        }
        client?.stop();
      },
    }
  );

  startServer();
  void refreshBrainStatusBar(statusBar);
  statusTimer = setInterval(() => {
    void refreshBrainStatusBar(statusBar);
  }, 5000);
}

export function deactivate(): void {
  if (statusTimer) {
    clearInterval(statusTimer);
    statusTimer = undefined;
  }
  client?.stop();
}
