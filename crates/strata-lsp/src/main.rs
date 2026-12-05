use std::io::{self, BufReader};
use std::process::ExitCode;

use strata_lsp::LspServer;

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut server = LspServer::new();
    match server.run_transport(&mut reader, &mut writer) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("strata-lsp error: {err}");
            ExitCode::from(1)
        }
    }
}
