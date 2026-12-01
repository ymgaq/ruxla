//! Writing environments as `.ruxlapkg` packages for the Python package.

use crate::StepInput;
use std::path::{Path, PathBuf};

use ruxla_core::random::{self, Key};
use ruxla_core::{Native, Trace, Tree, TreeDef, leaves, trace};
use serde_json::{Map, Value, json};

use crate::Environment;

/// The version of the package layout written by [`export`].
pub const SCHEMA_VERSION: u32 = 1;

/// Errors from [`export`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Writing the package failed.
    #[error("failed to write the package: {0}")]
    Io(#[from] std::io::Error),
}

/// Describes a pytree structure as JSON for the Python package.
fn structure(def: &TreeDef) -> Value {
    let children = |c: &[TreeDef]| c.iter().map(structure).collect::<Vec<_>>();
    match def {
        TreeDef::Leaf => json!({"kind": "leaf"}),
        TreeDef::None => json!({"kind": "none"}),
        TreeDef::Tuple(c) => json!({"kind": "tuple", "children": children(c)}),
        TreeDef::List(c) => json!({"kind": "list", "children": children(c)}),
        TreeDef::Struct {
            name,
            fields,
            children: c,
        } => json!({"kind": "struct", "name": name, "fields": fields, "children": children(c)}),
    }
}

/// Writes a `.ruxlapkg` package of any functions: each is traced and
/// written as IR, and [`finish`](Self::finish) writes the manifest. The
/// Python package `ruxla` loads it with `ruxla.load` and calls the functions
/// inside JAX programs through the primitive `ruxla_call`. [`export`] uses
/// it for environments.
///
/// # Examples
///
/// ```no_run
/// use ruxla_core::{Array, Native, Trace, jnp};
///
/// let mut package = ruxla_env::PackageWriter::new("sin.ruxlapkg")?;
/// package.function(
///     "sin",
///     |x: Array<Trace, f32>| jnp::sin(&x),
///     &Array::<Native, f32>::from_vec(vec![0.0; 3], [3]),
/// )?;
/// package.finish("functions", serde_json::Map::new())?;
/// # Ok::<(), ruxla_env::ExportError>(())
/// ```
#[derive(Debug)]
pub struct PackageWriter {
    dir: PathBuf,
    functions: Map<String, Value>,
}

impl PackageWriter {
    /// Starts a package in the directory `path`, which is created if needed.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot be created.
    pub fn new(path: impl AsRef<Path>) -> Result<Self, ExportError> {
        let dir = path.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            functions: Map::new(),
        })
    }

    /// Traces `f` on values shaped like `example` (with `B = Trace`) and
    /// writes it as `name`, with the pytree structure of its inputs and
    /// outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written.
    pub fn function<I: Tree<Native>, O: Tree<Trace>>(
        &mut self,
        name: &str,
        f: impl FnOnce(I::On<Trace>) -> O,
        example: &I,
    ) -> Result<(), ExportError> {
        let traced = trace(f, example);
        let file = format!("{name}.ruxlair");
        std::fs::write(
            self.dir.join(&file),
            ruxla_ir::serialize::to_bytes(&traced.function),
        )?;
        self.functions.insert(
            name.to_owned(),
            json!({
                "file": file,
                "inputs": structure(&traced.in_def),
                "outputs": structure(&traced.out_def),
            }),
        );
        Ok(())
    }

    /// Writes the manifest, with the package's `kind` (such as `"env"`) and
    /// `extra` fields (such as `"env"`, the description of an environment).
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest cannot be written.
    pub fn finish(self, kind: &str, extra: Map<String, Value>) -> Result<(), ExportError> {
        let mut manifest = Map::new();
        manifest.insert("schema_version".into(), json!(SCHEMA_VERSION));
        manifest.insert("kind".into(), json!(kind));
        manifest.insert("ruxla_version".into(), json!(env!("CARGO_PKG_VERSION")));
        manifest.insert("functions".into(), Value::Object(self.functions));
        manifest.extend(extra);
        std::fs::write(
            self.dir.join("manifest.json"),
            serde_json::to_string_pretty(&Value::Object(manifest)).expect("JSON") + "\n",
        )?;
        Ok(())
    }
}

/// Writes an environment as a `.ruxlapkg` package (a directory) for the
/// Python package `ruxla`, which loads it with `ruxla.load_env`.
///
/// The package holds `reset`, `step` (with automatic reset; it returns
/// `(obs, state, reward, terminated, truncated, final_observation,
/// discount)`), and `default_params`, traced for single episodes with
/// `B = Trace` from examples made natively (the default parameters and a
/// reset state). JAX's `vmap` batches them through ruxla's `vmap`.
///
/// # Errors
///
/// Returns an error if the files cannot be written.
pub fn export<E: Environment>(env: &E, path: impl AsRef<Path>) -> Result<(), ExportError> {
    let mut package = PackageWriter::new(path)?;
    let params = env.default_params::<Native>();
    let key = random::key::<Native>(0);
    let (obs, state) = env.reset(key.clone(), &params);

    package.function(
        "reset",
        |(k, p): (Key<Trace>, E::Params<Trace>)| env.reset(k, &p),
        &(key.clone(), params.clone()),
    )?;
    package.function(
        "step",
        |(k, s, a, p): StepInput<Trace, E>| {
            let st = env.step(k, &s, a, &p);
            (
                st.obs,
                st.state,
                st.reward,
                st.terminated,
                st.truncated,
                st.final_observation,
                st.discount,
            )
        },
        &(
            key,
            state.clone(),
            <E::Action<Native> as crate::ActionValue<Native>>::pattern(&env.action_space(), 0),
            params,
        ),
    )?;
    package.function(
        "default_params",
        |(): ()| env.default_params::<Trace>(),
        &(),
    )?;
    // The legal action mask of a state, for environments that have one (Pgx).
    if env.legal_action_mask(&state).is_some() {
        package.function(
            "legal_action_mask",
            |s: E::State<Trace>| env.legal_action_mask(&s).expect("a legal action mask"),
            &state,
        )?;
    }

    let obs_shapes: Vec<Vec<usize>> = leaves(&obs).iter().map(|l| l.shape().to_vec()).collect();
    let obs_shape = match obs_shapes.as_slice() {
        [one] => json!(one),
        _ => json!(obs_shapes),
    };
    let mut extra = Map::new();
    extra.insert(
        "env".into(),
        json!({
            "name": env.name(),
            "num_actions": env.num_actions(),
            "action_space": match env.action_space() {
                crate::ActionSpace::Discrete(n) => json!({"type": "discrete", "n": n}),
                crate::ActionSpace::MultiDiscrete(nvec) => {
                    json!({"type": "multi_discrete", "nvec": nvec})
                }
                crate::ActionSpace::Box { low, high, shape } => {
                    json!({"type": "box", "low": low, "high": high, "shape": shape})
                }
            },
            "obs_shape": obs_shape,
        }),
    );
    package.finish("env", extra)
}
