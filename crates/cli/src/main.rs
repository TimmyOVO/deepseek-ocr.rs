mod app;
mod args;
mod bench;
mod debug;
mod logging;
mod paddle_fast;
mod prompt;

use crate::args::{Cli, CliCommand};
use anyhow::Result;
use clap::Parser;
use tracing::error;

fn main() {
    let cli = Cli::parse();
    logging::init(cli.infer.quiet || matches!(cli.command, Some(CliCommand::Paddle18Fast(_))));
    if let Err(err) = try_run(cli) {
        error!(error = %err, "CLI failed");
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn try_run(cli: Cli) -> Result<()> {
    let Cli { infer, command } = cli;
    match command {
        Some(CliCommand::Weights(weights)) => app::run_weights(weights),
        Some(CliCommand::Paddle18Fast(args)) => paddle_fast::run(args),
        None => app::run_inference(infer),
    }
}
