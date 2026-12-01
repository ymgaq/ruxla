//! Helpers shared by the integration tests.

// Each test binary uses only some of the helpers.
#![allow(dead_code, unreachable_pub)]

use std::path::PathBuf;

use ruxla_pjrt::{Client, ClientOption, Plugin};

/// Returns the root of the workspace.
pub fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Returns the path of a plugin from `env_var`, or from `.cache/pjrt/` where
/// `scripts/fetch-pjrt-plugins.sh` puts it.
fn plugin_path(env_var: &str, file_name: &str) -> PathBuf {
    std::env::var_os(env_var)
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join(".cache/pjrt").join(file_name))
}

/// Creates a client of the CPU plugin.
pub fn cpu_client() -> Client {
    let path = plugin_path("RUXLA_PJRT_CPU_PLUGIN", ruxla_pjrt::CPU_PLUGIN_FILE);
    Plugin::load(&path)
        .and_then(Plugin::client)
        .unwrap_or_else(|e| panic!("CPU plugin at {}: {e}", path.display()))
}

/// Creates a client of the CUDA plugin that allocates GPU memory on demand.
pub fn cuda_client() -> Client {
    let path = plugin_path("RUXLA_PJRT_CUDA_PLUGIN", ruxla_pjrt::CUDA_PLUGIN_FILE);
    Plugin::load(&path)
        .and_then(|p| p.client_with_options(&[ClientOption::bool("preallocate", false)]))
        .unwrap_or_else(|e| panic!("CUDA plugin at {}: {e}", path.display()))
}
