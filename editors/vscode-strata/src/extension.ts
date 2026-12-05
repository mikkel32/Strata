import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
  TransportKind,
} from "vscode-languageclient/node";

let client: LanguageClient | undefined;

function resolveServerPath(): string {
  const config = vscode.workspace.getConfiguration("strata");
  const configured = config.get<string>("lspPath", "strata-lsp");
  if (configured !== "strata-lsp" && configured.trim().length > 0) {
    return configured;
  }

  const exe = process.platform === "win32" ? "strata-lsp.exe" : "strata-lsp";
  const folders = vscode.workspace.workspaceFolders;
  if (folders && folders.length > 0) {
    const root = folders[0].uri.fsPath;
    for (const profile of ["release", "debug"]) {
      const candidate = path.join(root, "target", profile, exe);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
  }
  return configured;
}

export function activate(context: vscode.ExtensionContext): void {
  const serverCommand = resolveServerPath();

  const serverOptions: ServerOptions = {
    run: { command: serverCommand, transport: TransportKind.stdio },
    debug: { command: serverCommand, transport: TransportKind.stdio },
  };

  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: "file", language: "strata" }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher("**/*.str"),
    },
  };

  client = new LanguageClient(
    "strataLsp",
    "Strata Language Server",
    serverOptions,
    clientOptions
  );

  context.subscriptions.push({
    dispose: () => {
      if (client) {
        void client.stop();
      }
    },
  });

  void client.start();
}

export function deactivate(): Thenable<void> | undefined {
  return client ? client.stop() : undefined;
}
