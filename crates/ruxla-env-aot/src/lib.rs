//! The reference environments of `ruxla-env` compiled ahead of time to Rust,
//! with their default parameters: `cartpole`, `acrobot`, `pendulum`,
//! `breakout`, and `tic_tac_toe`. Each module has a unit struct `Env` that
//! implements [`ruxla_env::compiled::CompiledEnv`].
//!
//! The build script (`build.rs`) generates the modules with
//! [`ruxla_env::compiled::generate`]; it is the template for compiling an
//! environment of your own.
//!
//! # Examples
//!
//! ```
//! use ruxla_env::compiled::{CompiledEnv, key, split_key};
//!
//! let env = ruxla_env_aot::cartpole::Env;
//! let (_, mut state) = env.reset(key(0));
//! let mut k = key(1);
//! for t in 0..10 {
//!     let (next, sub) = split_key(k);
//!     k = next;
//!     state = env.step(sub, &state, t % 2).state;
//! }
//! ```

include!(concat!(env!("OUT_DIR"), "/envs.rs"));
