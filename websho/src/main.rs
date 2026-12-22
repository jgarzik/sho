use std::process::ExitCode;

use clap::Parser;
use websho::cli::{Cli, run_cli};

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("websho: {err}");
            ExitCode::FAILURE
        }
    }
}
