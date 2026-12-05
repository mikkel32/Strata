import * as cp from "child_process";
import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

/**
 * Self-contained, zero-external-npm-dependency JSON-RPC 2.0 stdio LSP client for `strata-lsp`.
 * Works immediately when installed from `strata-lang-0.6.0.vsix` without requiring `node_modules`.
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
      void vscode.window.showWarningMessage(
        `Strata LSP failed to start (${serverPath}): ${err.message}. Configure "strata.lspPath" in settings.`
      );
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
    for (const rel of [path.join("dist", exe), path.join("target", "release", exe), path.join("target", "debug", exe)]) {
      const candidate = path.join(root, rel);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
  }
  return configured;
}

export function activate(context: vscode.ExtensionContext): void {
  const diagnostics = vscode.languages.createDiagnosticCollection("strata");
  const output = vscode.window.createOutputChannel("Strata Language Server");
  client = new StrataStdioLspClient(diagnostics, output);

  const startServer = (): void => {
    const serverPath = resolveExecutable("lspPath", "strata-lsp");
    void client?.start(serverPath);
  };

  context.subscriptions.push(
    diagnostics,
    output,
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
    vscode.commands.registerCommand("strata.restartLsp", startServer),
    { dispose: () => client?.stop() }
  );

  startServer();
}

export function deactivate(): void {
  client?.stop();
}
