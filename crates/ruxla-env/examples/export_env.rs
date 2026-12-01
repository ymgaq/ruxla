//! Writes a reference environment as a package for the Python package
//! (`ruxla.load_env`).
//!
//! ```text
//! cargo run -p ruxla-env --example export_env -- cartpole cartpole.ruxlapkg
//! ```

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| String::from("cartpole"));
    let path = args.next().unwrap_or_else(|| format!("{name}.ruxlapkg"));
    match name.as_str() {
        "cartpole" => ruxla_env::export(&ruxla_env::CartPole, &path),
        "acrobot" => ruxla_env::export(&ruxla_env::Acrobot, &path),
        "pendulum" => ruxla_env::export(&ruxla_env::Pendulum, &path),
        "breakout" => ruxla_env::export(&ruxla_env::Breakout, &path),
        "tic_tac_toe" => ruxla_env::export(&ruxla_env::TicTacToe, &path),
        other => panic!(
            "unknown environment `{other}`; expected cartpole, acrobot, pendulum, breakout, or \
             tic_tac_toe"
        ),
    }
    .expect("export");
    println!("wrote {path}");
}
