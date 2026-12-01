//! Host callbacks: Rust functions on host arrays that programs call
//! (`host_callback`, as JAX's `pure_callback`), so that native code that
//! cannot be written generically runs inside traced programs.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::host::HostArray;

/// The function of a host callback: the arguments to the results, or an
/// error message.
pub type HostFn = dyn Fn(&[HostArray]) -> Result<Vec<HostArray>, String> + Send + Sync;

/// A Rust function called on host arrays by a program (`host_callback`).
///
/// Compiled programs refer to it by an id ([`HostCallback::id`]), under
/// which it stays registered for the life of the process.
///
/// # Examples
///
/// ```
/// use ruxla_ir::HostArray;
/// use ruxla_ir::callback::HostCallback;
///
/// let double = HostCallback::new("double", |args: &[HostArray]| {
///     let x = args[0].to_vec::<f32>().map_err(|e| e.to_string())?;
///     let y: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
///     Ok(vec![HostArray::from_vec(y, args[0].shape().clone())])
/// });
/// let out = double.call(&[HostArray::from_vec(vec![1.0f32, 2.0], [2])]).unwrap();
/// assert_eq!(out[0].to_vec::<f32>().unwrap(), [2.0, 4.0]);
/// ```
#[derive(Clone)]
pub struct HostCallback {
    inner: Arc<Inner>,
}

struct Inner {
    name: String,
    f: Box<HostFn>,
    id: OnceLock<u64>,
}

impl HostCallback {
    /// A callback named `name` (for the printed IR and error messages).
    pub fn new(
        name: impl Into<String>,
        f: impl Fn(&[HostArray]) -> Result<Vec<HostArray>, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                name: name.into(),
                f: Box::new(f),
                id: OnceLock::new(),
            }),
        }
    }

    /// The name.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Calls the function.
    ///
    /// # Errors
    ///
    /// Returns the function's error message.
    pub fn call(&self, args: &[HostArray]) -> Result<Vec<HostArray>, String> {
        (self.inner.f)(args)
    }

    /// The id under which compiled programs find the callback, registering
    /// it (for the life of the process) the first time.
    pub fn id(&self) -> u64 {
        *self.inner.id.get_or_init(|| {
            let mut r = registry().lock().unwrap_or_else(PoisonError::into_inner);
            let id = r.len() as u64 + 1;
            r.insert(id, self.clone());
            id
        })
    }

    /// The callback registered under `id` ([`HostCallback::id`]).
    pub fn lookup(id: u64) -> Option<Self> {
        registry()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
    }
}

fn registry() -> &'static Mutex<HashMap<u64, HostCallback>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, HostCallback>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

impl PartialEq for HostCallback {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl fmt::Debug for HostCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostCallback")
            .field("name", &self.inner.name)
            .finish_non_exhaustive()
    }
}
