"""Compile environments exported from JAX to native code from Python.

``compile_env`` writes a small Rust crate around the exported environments
(``ruxla-build`` in its build script, ``ruxla_env::export_vec_envs!`` in its
library), builds it as a shared library with ``cargo``, and returns a handle
that makes ``ruxla.VecEnv`` instances from it. It needs a Rust toolchain
(``cargo``); the ruxla crates come from crates.io, a git repository, or a
local checkout (see ``compile_env``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._vec_env import VecEnv

#: The repository of the ruxla crates, used when no release matches.
GIT_URL = "https://github.com/ymgaq/ruxla"

#: The crates that the generated code and the build script use.
_DEPENDENCIES = ("ruxla-env", "ruxla-codegen", "ruxla-ir")
_BUILD_DEPENDENCIES = ("ruxla-build",)


def cache_dir() -> Path:
    """The cache of ruxla (``RUXLA_CACHE_DIR``, or ``ruxla`` under
    ``XDG_CACHE_HOME`` or ``~/.cache``), as the Rust runtime uses."""
    if d := os.environ.get("RUXLA_CACHE_DIR"):
        return Path(d)
    if d := os.environ.get("XDG_CACHE_HOME"):
        return Path(d) / "ruxla"
    return Path.home() / ".cache" / "ruxla"


class CompiledEnvs:
    """A shared library of compiled environments (made by ``compile_env``).

    Attributes:
        path: the shared library.
        modules: the module names of its environments, such as
            ``"gymnax_cartpole_v1"``.
    """

    def __init__(self, path: Path) -> None:
        from ._ruxla import library_modules

        self.path = path
        self.modules: list[str] = library_modules(str(path))

    def vec_env(
        self,
        name: str | None = None,
        num_envs: int = 1,
        seed: int = 0,
        num_threads: int | None = None,
    ) -> VecEnv:
        """``num_envs`` copies of the environment ``name`` (the only one if
        the library has one), stepped in parallel (see ``ruxla.VecEnv``)."""
        from ._vec_env import VecEnv

        if name is None:
            if len(self.modules) != 1:
                raise ValueError(f"name one of the environments: {', '.join(self.modules)}")
            name = self.modules[0]
        return VecEnv(name, num_envs, seed, num_threads, library=self)

    def __repr__(self) -> str:
        return f"CompiledEnvs({str(self.path)!r}, modules={self.modules!r})"


def _source_tree() -> Path | None:
    """The repository around the package, when it runs from a checkout."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "crates" / "ruxla-build" / "Cargo.toml").is_file() else None


def _dependency(crate: str, source: str) -> str:
    """The dependency line of ``crate`` from ``source``: a local checkout, a
    git URL, or a version."""
    if source.startswith(("http://", "https://", "git@", "ssh://")) or source.endswith(".git"):
        return f'{crate} = {{ git = "{source}" }}'
    path = Path(source).expanduser()
    if path.is_dir():
        crate_dir = (path / "crates" / crate).resolve().as_posix()
        return f'{crate} = {{ path = "{crate_dir}" }}'
    return f'{crate} = "={source}"'


def _resolve_source(source: str | None) -> str:
    if source:
        return source
    if env := os.environ.get("RUXLA_SOURCE"):
        return env
    if tree := _source_tree():
        return str(tree)
    try:
        version = importlib.metadata.version("ruxla")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    # Development builds (0.0.x) are not released: take the repository.
    return version if version and not version.startswith("0.0.") else GIT_URL


def _module_dirs(envs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[Path]:
    """The exported directories of ``envs``: exported directories, roots of
    several, or ``library:name`` environments to export first."""
    items = [envs] if isinstance(envs, (str, os.PathLike)) else list(envs)
    dirs: list[Path] = []
    to_export: list[str] = []
    for item in items:
        path = Path(item)
        if (path / "manifest.json").is_file():
            dirs.append(path.resolve())
        elif path.is_dir():
            found = sorted(p.parent.resolve() for p in path.glob("*/manifest.json"))
            if not found:
                raise ValueError(f"no exported environment in {path}")
            dirs.extend(found)
        elif isinstance(item, str) and (":" in item or item in _libraries()):
            to_export.append(str(item))
        else:
            raise ValueError(f"{item!r} is neither an exported directory nor library:name")
    if to_export:
        from .export import export_envs

        dirs.extend(p.resolve() for p in export_envs(to_export, out=cache_dir() / "exports"))
    names = [d.name for d in dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"two environments with the same module name among {names}")
    return dirs


def _libraries() -> list[str]:
    from .export import LIBRARIES

    return LIBRARIES


def _fingerprint(dirs: list[Path], source: str, release: bool) -> str:
    h = hashlib.sha256()
    h.update(f"{source}\n{release}\n{sys.platform}\n".encode())
    for d in sorted(dirs):
        h.update(d.name.encode())
        for f in ("manifest.json", "reset.json", "step.json", "legal_action_mask.json"):
            p = d / f
            if p.is_file():
                h.update(f.encode())
                h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def _library_file(target: Path, crate: str, release: bool) -> Path:
    profile = "release" if release else "debug"
    if sys.platform == "win32":
        name = f"{crate}.dll"
    elif sys.platform == "darwin":
        name = f"lib{crate}.dylib"
    else:
        name = f"lib{crate}.so"
    return target / profile / name


def _write_crate(project: Path, crate: str, dirs: list[Path], source: str) -> None:
    envs = project / "envs"
    if envs.exists():
        shutil.rmtree(envs)
    envs.mkdir(parents=True)
    for d in dirs:
        try:
            (envs / d.name).symlink_to(d, target_is_directory=True)
        except OSError:  # no symlinks (Windows without the privilege)
            shutil.copytree(d, envs / d.name)
    deps = "\n".join(_dependency(c, source) for c in _DEPENDENCIES)
    build_deps = "\n".join(_dependency(c, source) for c in _BUILD_DEPENDENCIES)
    (project / "Cargo.toml").write_text(
        f"""# Generated by ruxla.compile_env.
[package]
name = "{crate}"
version = "0.0.0"
edition = "2024"
publish = false

[lib]
crate-type = ["cdylib"]

[dependencies]
{deps}

[build-dependencies]
{build_deps}

# The code generator runs in the build script: optimize it.
[profile.dev.build-override]
opt-level = 3

[profile.release.build-override]
opt-level = 3

# Not part of any enclosing workspace.
[workspace]
"""
    )
    (project / "build.rs").write_text(
        "// Generated by ruxla.compile_env.\n"
        "fn main() {\n"
        f"    ruxla_build::Builder::new({_rust_str(envs.resolve().as_posix())}).compile();\n"
        "}\n"
    )
    src = project / "src"
    src.mkdir(exist_ok=True)
    (src / "lib.rs").write_text(
        "// Generated by ruxla.compile_env.\n"
        "// The generated environments are not linted.\n"
        "#![allow(warnings, clippy::all)]\n"
        "ruxla_env::include_envs!();\n"
        "ruxla_env::export_vec_envs!();\n"
    )


def _rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def compile_env(
    envs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    source: str | None = None,
    release: bool = True,
    verbose: bool = False,
) -> CompiledEnvs:
    """Compiles environments exported from JAX to a native shared library and
    loads it.

    Args:
        envs: an exported directory (``ruxla.export``), a directory of them,
            an environment ``library:name`` (or a library) to export first,
            or a list of these.
        source: where the ruxla crates come from: a local checkout of the
            repository, a git URL, or a version on crates.io. Defaults to
            ``RUXLA_SOURCE``, then the checkout around the package, then the
            release of the package's version, then ``GIT_URL``.
        release: build with optimizations (much faster environments).
        verbose: show cargo's output.

    Returns:
        The compiled environments; ``compiled.vec_env(name, num_envs)`` makes
        a ``ruxla.VecEnv``.

    The crate is written to ``<cache>/envs/<fingerprint>`` and built with a
    target directory shared by all compilations, so a second call with the
    same exports loads the library without building, and other environments
    reuse the compiled ruxla crates.

    Raises:
        RuntimeError: if ``cargo`` is missing or the build fails.
    """
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError("compile_env needs a Rust toolchain: install it with https://rustup.rs")
    dirs = _module_dirs(envs)
    source = _resolve_source(source)
    fingerprint = _fingerprint(dirs, source, release)
    crate = f"ruxla_envs_{fingerprint}"
    root = cache_dir()
    project = root / "envs" / fingerprint
    target = root / "target"
    library = _library_file(target, crate, release)
    if not library.is_file():
        project.mkdir(parents=True, exist_ok=True)
        _write_crate(project, crate, dirs, source)
        cmd = [cargo, "build", "--lib", "--manifest-path", str(project / "Cargo.toml")]
        if release:
            cmd.append("--release")
        env = {**os.environ, "CARGO_TARGET_DIR": str(target)}
        result = subprocess.run(cmd, env=env, capture_output=not verbose, text=True)
        output = result.stderr or ""
        if result.returncode != 0 or not library.is_file():
            tail = "\n".join(output.splitlines()[-40:])
            raise RuntimeError(f"cargo build failed for {project}:\n{tail}")
    return CompiledEnvs(library)
