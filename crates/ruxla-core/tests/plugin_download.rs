//! Without any plugin configured, the runtime downloads the PJRT CPU plugin
//! into its cache on first use (x86-64 and AArch64 Linux, Apple silicon
//! macOS). Needs the network; run it with
//! `cargo test -p ruxla-core --test plugin_download -- --ignored`.

#[test]
#[ignore = "downloads the PJRT CPU plugin"]
#[cfg(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    all(target_os = "macos", target_arch = "aarch64")
))]
fn downloads_the_cpu_plugin_into_an_empty_cache() {
    let cache = std::env::temp_dir().join(format!("ruxla-plugin-test-{}", std::process::id()));
    // SAFETY: this test binary runs this one test and sets the variables
    // before any other thread reads them.
    unsafe {
        std::env::set_var("RUXLA_CACHE_DIR", &cache);
        std::env::remove_var("RUXLA_PJRT_CPU_PLUGIN");
        std::env::remove_var("RUXLA_PJRT_PLUGIN_DIR");
        std::env::remove_var("RUXLA_PJRT_DOWNLOAD");
    }
    let client = ruxla_core::runtime::client(ruxla_core::runtime::Platform::Cpu);
    assert!(client.is_ok(), "{:?}", client.err());
    assert!(
        cache
            .join("pjrt")
            .join(ruxla_core::runtime::Platform::Cpu.plugin_file())
            .is_file()
    );
    std::fs::remove_dir_all(cache).unwrap();
}
