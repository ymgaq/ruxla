//! Environments written in JAX, imported from the directories that
//! `python -m ruxla.export` writes.
//!
//! A directory has `manifest.json` (the name, the action space, and the
//! number of leaves of an observation), `reset.json`, `step.json`, and
//! optionally `legal_action_mask.json`: the functions of [`EnvFunctions`] as
//! documents of `ruxla.export_jaxpr`, which [`ruxla_import`] reads.
//! [`load_functions`] reads them, and [`crate::compiled::generate_from_functions`]
//! compiles them ahead of time to Rust like the environments written with
//! ruxla.

use std::path::Path;

use serde_json::Value;

use crate::ActionSpace;
use crate::compiled::EnvFunctions;

/// The version of `manifest.json` that this crate reads.
pub const MANIFEST_VERSION: u64 = 1;

/// Errors while loading an imported environment.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// The error.
        source: std::io::Error,
    },
    /// A function could not be imported.
    #[error("{path}: {source}")]
    Import {
        /// The file.
        path: String,
        /// The error.
        source: ruxla_import::Error,
    },
    /// The manifest is not well formed.
    #[error("{path}: malformed manifest: {message}")]
    Manifest {
        /// The file.
        path: String,
        /// What is wrong.
        message: String,
    },
}

fn read(path: &Path) -> Result<String, LoadError> {
    std::fs::read_to_string(path).map_err(|source| LoadError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn import(path: &Path) -> Result<ruxla_ir::Function, LoadError> {
    ruxla_import::from_json(&read(path)?).map_err(|source| LoadError::Import {
        path: path.display().to_string(),
        source,
    })
}

/// Reads the functions of the imported environment in `dir`.
///
/// # Errors
///
/// Returns an error if a file is missing or malformed, or if a function
/// uses a primitive or parameter that ruxla does not have.
pub fn load_functions(dir: &Path) -> Result<EnvFunctions, LoadError> {
    let manifest_path = dir.join("manifest.json");
    let bad = |message: String| LoadError::Manifest {
        path: manifest_path.display().to_string(),
        message,
    };
    let manifest: Value =
        serde_json::from_str(&read(&manifest_path)?).map_err(|e| bad(e.to_string()))?;
    let version = manifest.get("manifest_version").and_then(Value::as_u64);
    if version != Some(MANIFEST_VERSION) {
        return Err(bad(format!(
            "manifest version {version:?}; this build reads version {MANIFEST_VERSION}"
        )));
    }
    let name = manifest
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(String::from("no name")))?
        .to_string();
    let num_obs = manifest
        .get("num_obs")
        .and_then(Value::as_u64)
        .ok_or_else(|| bad(String::from("no num_obs")))? as usize;
    let space = manifest
        .get("action_space")
        .ok_or_else(|| bad(String::from("no action_space")))?;
    let action_space = action_space(space).map_err(bad)?;
    let legal = dir.join("legal_action_mask.json");
    Ok(EnvFunctions {
        name,
        action_space,
        num_obs,
        reset: import(&dir.join("reset.json"))?,
        step: import(&dir.join("step.json"))?,
        legal_action_mask: if legal.exists() {
            Some(import(&legal)?)
        } else {
            None
        },
    })
}

/// An action space of a manifest: `{"kind": "discrete", "n": 9}`,
/// `{"kind": "multi_discrete", "nvec": [5, 5]}`, or `{"kind": "box", "low":
/// [...], "high": [...], "shape": [...]}`.
pub(crate) fn action_space(v: &Value) -> Result<ActionSpace, String> {
    let uints = |k: &str| -> Result<Vec<usize>, String> {
        v.get(k)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("action space without {k}"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| format!("{k}: {x}"))
            })
            .collect()
    };
    let floats = |k: &str| -> Result<Vec<f32>, String> {
        v.get(k)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("action space without {k}"))?
            .iter()
            .map(|x| {
                x.as_f64()
                    .map(|x| x as f32)
                    .ok_or_else(|| format!("{k}: {x}"))
            })
            .collect()
    };
    match v.get("kind").and_then(Value::as_str) {
        Some("discrete") => Ok(ActionSpace::Discrete(
            v.get("n")
                .and_then(Value::as_u64)
                .ok_or("a discrete action space without n")? as usize,
        )),
        Some("multi_discrete") => Ok(ActionSpace::MultiDiscrete(uints("nvec")?)),
        Some("box") => Ok(ActionSpace::Box {
            low: floats("low")?,
            high: floats("high")?,
            shape: uints("shape")?,
        }),
        k => Err(format!("unknown kind of action space {k:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_action_spaces() {
        let v: Value = serde_json::from_str(r#"{"kind": "discrete", "n": 3}"#).unwrap();
        assert_eq!(action_space(&v).unwrap(), ActionSpace::Discrete(3));
        let v: Value =
            serde_json::from_str(r#"{"kind": "multi_discrete", "nvec": [2, 4]}"#).unwrap();
        assert_eq!(
            action_space(&v).unwrap(),
            ActionSpace::MultiDiscrete(vec![2, 4])
        );
        let v: Value =
            serde_json::from_str(r#"{"kind": "box", "low": [-1.0], "high": [2.5], "shape": [1]}"#)
                .unwrap();
        assert_eq!(
            action_space(&v).unwrap(),
            ActionSpace::Box {
                low: vec![-1.0],
                high: vec![2.5],
                shape: vec![1]
            }
        );
        let v: Value = serde_json::from_str(r#"{"kind": "graph"}"#).unwrap();
        assert!(action_space(&v).is_err());
    }
}
