"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.activate = activate;
exports.deactivate = deactivate;

const cp = require("child_process");
const fs = require("fs");
const path = require("path");
const vscode = require("vscode");

/**
 * Self-contained, zero-external-npm-dependency JSON-RPC 2.0 stdio LSP client for `strata-lsp`.
 * Bundled directly in `dist/strata-lang-0.6.0.vsix` so local installation requires zero `node_modules`.
 */
class StrataStdioLspClient {
  constructor(diagnostics, output) {
    this.proc = undefined;
    this.rxBuf = Buffer.alloc(0);
    this.nextId = 1;
    this.pending = new Map();
    this.diagnostics = diagnostics;
    this.output = output;
    this.initialized = false;
  }

  traceEnabled() {
    const mode = vscode.workspace.getConfiguration("strata").get("trace.server", "off");
    return mode === "messages" || mode === "verbose";
  }

  async start(serverPath) {
    this.stop();
    this.output.appendLine(`[strata-lsp] starting: ${serverPath}`);
    const child = cp.spawn(serverPath, [], { stdio: ["pipe", "pipe", "pipe"] });
    this.proc = child;
    this.rxBuf = Buffer.alloc(0);

    child.stdout.on("data", (chunk) => this.onStdout(chunk));
    child.stderr.on("data", (chunk) => {
      this.output.appendLine(`[strata-lsp stderr] ${chunk.toString("utf8").trimEnd()}`);
    });
    child.on("error", (err) => {
      this.output.appendLine(`[strata-lsp error] ${err.message}`);
      void vscode.window.showWarningMessage(
        `Strata LSP failed to start (${serverPath}): ${err.message}. Configure "strata.lspPath" in settings.`
      );
    });
    child.on("exit", (code) => {
      this.output.appendLine(`[strata-lsp] exited with code ${code == null ? -1 : code}`);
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

  stop() {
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

  writeMessage(payload) {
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

  sendNotification(method, params) {
    this.writeMessage({ jsonrpc: "2.0", method, params });
  }

  sendRequest(method, params) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.writeMessage({ jsonrpc: "2.0", id, method, params });
    });
  }

  onStdout(chunk) {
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
        const msg = JSON.parse(bodyStr);
        this.handleMessage(msg);
      } catch (err) {
        this.output.appendLine(`[strata-lsp parse error] ${String(err)}`);
      }
    }
  }

  handleMessage(msg) {
    if (typeof msg.id === "number" && this.pending.has(msg.id)) {
      const entry = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (msg.error) {
        entry.reject(new Error(JSON.stringify(msg.error)));
      } else {
        entry.resolve(msg.result);
      }
      return;
    }
    if (msg.method === "textDocument/publishDiagnostics" && msg.params && typeof msg.params === "object") {
      this.applyDiagnostics(msg.params);
    }
  }

  applyDiagnostics(params) {
    const uriStr = typeof params.uri === "string" ? params.uri : "";
    const rawDiags = Array.isArray(params.diagnostics) ? params.diagnostics : [];
    if (!uriStr) {
      return;
    }
    const uri = vscode.Uri.parse(uriStr);
    const converted = [];
    for (const d of rawDiags) {
      if (!d || typeof d !== "object") {
        continue;
      }
      const r = d.range || {};
      const sLine = r.start && typeof r.start.line === "number" ? r.start.line : 0;
      const sChar = r.start && typeof r.start.character === "number" ? r.start.character : 0;
      const eLine = r.end && typeof r.end.line === "number" ? r.end.line : sLine;
      const eChar = r.end && typeof r.end.character === "number" ? r.end.character : sChar + 1;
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
      const diag = new vscode.Diagnostic(range, String(d.message || ""), severity);
      diag.source = typeof d.source === "string" ? d.source : "strata-lsp";
      if (typeof d.code === "string" || typeof d.code === "number") {
        diag.code = d.code;
      }
      converted.push(diag);
    }
    this.diagnostics.set(uri, converted);
  }

  didOpen(doc) {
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

  didChange(doc) {
    if (!this.initialized || doc.languageId !== "strata") {
      return;
    }
    this.sendNotification("textDocument/didChange", {
      textDocument: { uri: doc.uri.toString(), version: doc.version },
      contentChanges: [{ text: doc.getText() }],
    });
  }

  didClose(doc) {
    if (!this.initialized || doc.languageId !== "strata") {
      return;
    }
    this.sendNotification("textDocument/didClose", {
      textDocument: { uri: doc.uri.toString() },
    });
    this.diagnostics.delete(doc.uri);
  }

  async hover(doc, pos) {
    if (!this.initialized) {
      return null;
    }
    const res = await this.sendRequest("textDocument/hover", {
      textDocument: { uri: doc.uri.toString() },
      position: { line: pos.line, character: pos.character },
    });
    if (!res || !res.contents) {
      return null;
    }
    const text = typeof res.contents === "string" ? res.contents : String(res.contents.value || "");
    return text.length > 0 ? new vscode.Hover(new vscode.MarkdownString(text)) : null;
  }

  async definition(doc, pos) {
    if (!this.initialized) {
      return null;
    }
    const res = await this.sendRequest("textDocument/definition", {
      textDocument: { uri: doc.uri.toString() },
      position: { line: pos.line, character: pos.character },
    });
    if (!res || typeof res.uri !== "string") {
      return null;
    }
    const r = res.range || {};
    const range = new vscode.Range(
      r.start && typeof r.start.line === "number" ? r.start.line : 0,
      r.start && typeof r.start.character === "number" ? r.start.character : 0,
      r.end && typeof r.end.line === "number" ? r.end.line : 0,
      r.end && typeof r.end.character === "number" ? r.end.character : 0
    );
    return new vscode.Location(vscode.Uri.parse(res.uri), range);
  }
}

let client;

function resolveExecutable(settingKey, defaultName) {
  const config = vscode.workspace.getConfiguration("strata");
  const configured = config.get(settingKey, defaultName);
  if (configured !== defaultName && String(configured).trim().length > 0) {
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

function activate(context) {
  const diagnostics = vscode.languages.createDiagnosticCollection("strata");
  const output = vscode.window.createOutputChannel("Strata Language Server");
  client = new StrataStdioLspClient(diagnostics, output);

  const startServer = () => {
    const serverPath = resolveExecutable("lspPath", "strata-lsp");
    void client.start(serverPath);
  };

  context.subscriptions.push(
    diagnostics,
    output,
    vscode.workspace.onDidOpenTextDocument((doc) => client.didOpen(doc)),
    vscode.workspace.onDidChangeTextDocument((e) => client.didChange(e.document)),
    vscode.workspace.onDidCloseTextDocument((doc) => client.didClose(doc)),
    vscode.languages.registerHoverProvider("strata", {
      provideHover: (doc, pos) => (client ? client.hover(doc, pos) : null),
    }),
    vscode.languages.registerDefinitionProvider("strata", {
      provideDefinition: (doc, pos) => (client ? client.definition(doc, pos) : null),
    }),
    vscode.languages.registerDocumentFormattingEditProvider("strata", {
      provideDocumentFormattingEdits: (doc) => {
        const cli = resolveExecutable("cliPath", "strata");
        const res = cp.spawnSync(cli, ["fmt", "--stdout", doc.uri.fsPath], { encoding: "utf8" });
        if (res.status !== 0 || !res.stdout) {
          return [];
        }
        const fullRange = new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length));
        return [vscode.TextEdit.replace(fullRange, res.stdout)];
      },
    }),
    vscode.commands.registerCommand("strata.restartLsp", startServer),
    { dispose: () => client && client.stop() }
  );

  startServer();
}

function deactivate() {
  if (client) {
    client.stop();
  }
}
