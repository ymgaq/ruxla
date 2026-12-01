//! Finding the PJRT plugins without configuration: the user's cache, the
//! CUDA plugin of an installed JAX, and a download of the CPU plugin.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::Platform;

/// The release of the CPU plugins that are downloaded (builds of
/// `zml/pjrt-artifacts`, as `scripts/fetch-pjrt-plugins.sh` takes).
const CPU_RELEASE: &str =
    "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z";

/// The prebuilt CPU plugin of this platform, if the release has one: the
/// archive's name and the SHA-256 of the extracted plugin (third-party
/// builds: checked). The plugin in the archive is named
/// [`ruxla_pjrt::CPU_PLUGIN_FILE`].
pub(super) const CPU_ARCHIVE: Option<(&str, &str)> =
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some((
            "pjrt-cpu_linux-amd64.tar.gz",
            "edc5ecc1b13eceeba4b0c312a05efbfdd9bd0732040990024beacb64cc9c4569",
        ))
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        Some((
            "pjrt-cpu_linux-arm64.tar.gz",
            "a322e7983170881190d1a200e06ca4579945fe158587c4ad9f02f2be065c877f",
        ))
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some((
            "pjrt-cpu_darwin-arm64.tar.gz",
            "b00d157f2ca7583f17b50ca5c1d6c13377262b4d72a1676c4837a674ca9f46a1",
        ))
    } else {
        None
    };

/// The directory of downloaded plugins: `RUXLA_CACHE_DIR/pjrt`, or
/// `ruxla/pjrt` under `XDG_CACHE_HOME` or `~/.cache`.
pub(super) fn cache_dir() -> Option<PathBuf> {
    let base = if let Some(d) = std::env::var_os("RUXLA_CACHE_DIR") {
        PathBuf::from(d)
    } else if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
        PathBuf::from(d).join("ruxla")
    } else {
        PathBuf::from(std::env::var_os("HOME")?).join(".cache/ruxla")
    };
    Some(base.join("pjrt"))
}

/// The plugin of `platform` found without configuration: in the cache, then
/// (CUDA, on Linux) the plugin of the JAX installed for Python, then (CPU on
/// x86-64 and AArch64 Linux and on Apple silicon macOS) downloaded into the
/// cache unless `RUXLA_PJRT_DOWNLOAD=0`.
pub(super) fn find(platform: Platform) -> Option<PathBuf> {
    let cached = cache_dir().map(|d| d.join(platform.plugin_file()));
    if let Some(path) = cached.as_ref().filter(|p| p.is_file()) {
        return Some(path.clone());
    }
    match platform {
        Platform::Cuda if cfg!(target_os = "linux") => jax_cuda_plugin(),
        Platform::Cuda => None,
        Platform::Cpu => {
            let download = std::env::var("RUXLA_PJRT_DOWNLOAD").map_or(true, |v| v != "0");
            let (archive, sha256) = CPU_ARCHIVE.filter(|_| download)?;
            let path = cached?;
            match download_cpu(archive, sha256, &path) {
                Ok(()) => Some(path),
                Err(e) => {
                    eprintln!("ruxla: could not download the PJRT CPU plugin: {e}");
                    None
                }
            }
        }
    }
}

/// The CUDA plugin of the JAX installed for `RUXLA_PYTHON` (or `python3`):
/// `jax_plugins.xla_cuda13` or `xla_cuda12` (`jax[cuda13]`, `jax[cuda12]`).
fn jax_cuda_plugin() -> Option<PathBuf> {
    let python = std::env::var_os("RUXLA_PYTHON").unwrap_or_else(|| "python3".into());
    let script = "import importlib.util, os\n\
        for m in ('jax_plugins.xla_cuda13', 'jax_plugins.xla_cuda12'):\n\
        \x20   try:\n\
        \x20       s = importlib.util.find_spec(m)\n\
        \x20   except ImportError:\n\
        \x20       continue\n\
        \x20   if s and s.origin:\n\
        \x20       p = os.path.join(os.path.dirname(s.origin), 'xla_cuda_plugin.so')\n\
        \x20       if os.path.isfile(p):\n\
        \x20           print(p)\n\
        \x20           break\n";
    let out = Command::new(python).args(["-c", script]).output().ok()?;
    let path = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    (out.status.success() && path.is_file()).then_some(path)
}

/// Downloads `archive` of the release, checks the CPU plugin in it against
/// `sha256`, and moves it to `dest` (with `curl` and `tar`).
fn download_cpu(archive_name: &str, sha256_hex: &str, dest: &Path) -> Result<(), String> {
    let dir = dest.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tmp = dir.join(format!(".download-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let result = (|| {
        eprintln!(
            "ruxla: downloading the PJRT CPU plugin to {}",
            dest.display()
        );
        let archive = tmp.join("cpu.tar.gz");
        run(Command::new("curl")
            .args(["-fsSL", "-o"])
            .arg(&archive)
            .arg(format!("{CPU_RELEASE}/{archive_name}")))?;
        run(Command::new("tar")
            .arg("xzf")
            .arg(&archive)
            .arg("-C")
            .arg(&tmp))?;
        let plugin = tmp.join(ruxla_pjrt::CPU_PLUGIN_FILE);
        let bytes = std::fs::read(&plugin).map_err(|e| format!("{}: {e}", plugin.display()))?;
        let digest = hex(&sha256(&bytes));
        if digest != sha256_hex {
            return Err(format!(
                "checksum mismatch: {digest}, expected {sha256_hex}"
            ));
        }
        std::fs::rename(&plugin, dest).map_err(|e| e.to_string())
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd.status().map_err(|e| format!("{cmd:?}: {e}"))?;
    status
        .success()
        .then_some(())
        .ok_or_else(|| format!("{cmd:?} failed ({status})"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 (FIPS 180-4), to check the downloaded plugin.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*c);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            hex(&sha256(long)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cache_dir_follows_the_environment() {
        // Only checks the shape: the variables are process-wide.
        if let Some(d) = cache_dir() {
            assert!(d.ends_with("pjrt"));
        }
    }
}
