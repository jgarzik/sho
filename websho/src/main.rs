use std::process::ExitCode;

use clap::Parser;
use websho::cli::{Cli, run_cli};

fn main() -> ExitCode {
    if let Some(args) = websho::renderer::parse_internal_renderer_args() {
        return websho::renderer::run_renderer_child(args);
    }
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("websho: {err}");
            ExitCode::FAILURE
        }
    }
}
