use std::process::ExitCode;

fn main() -> ExitCode {
    println!("sho {}", sho::version());
    ExitCode::SUCCESS
}
