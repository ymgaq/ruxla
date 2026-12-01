# Releasing ruxla

A release publishes the Python package `ruxla` to PyPI and the library crates to crates.io from the
workflow [`.github/workflows/release.yml`](.github/workflows/release.yml), when a tag `v<version>` is
pushed. The workflow builds the wheels (manylinux_2_28 for x86-64 and AArch64 Linux, macOS 11 or later
on Apple silicon), each on a runner of its platform where it is installed and smoke-tested
(`scripts/smoke_test.py`), and the sdist, checks them, then publishes to PyPI with Trusted Publishing
and the crates with `scripts/publish_crates.py`, in dependency order (it skips crates already on
crates.io, so a stopped release can be run again, and waits out crates.io's limit on new crates). When both succeed, it creates the
GitHub Release of the tag, titled `ruxla <version>`, with the version's section of
[CHANGELOG.md](CHANGELOG.md) as its notes (GitHub's generated notes if there is none) and the wheels and
the sdist attached. A manual run (*Run workflow*) only builds and checks.

## Published crates

`ruxla-kernels`, `ruxla-ir`, `ruxla-prims`, `ruxla-interp`, `ruxla-macros`, `ruxla-pjrt`,
`ruxla-stablehlo`, `ruxla-transforms`, `ruxla-core`, `ruxla-codegen`, `ruxla-import`, `ruxla-env`,
`ruxla-nn`, `ruxla` (the facade), and `ruxla-build` (for build scripts). `ruxla-env-aot`,
`ruxla-env-jax`, `ruxla-python`, and `ruxla-testing` have `publish = false`.

On other platforms (Windows, Intel macOS), `pip install ruxla` builds the sdist, which needs a Rust
toolchain; they are not tested.

## One-time setup

1. **GitHub environments.** In the repository settings, create the environments `pypi` and
   `crates-io` (the workflow's publishing jobs run in them). Restricting them to tags `v*` or adding
   required reviewers is recommended.
2. **PyPI.** Add a pending Trusted Publisher for the project `ruxla` (PyPI, *Publishing*): the
   repository's owner and name, the workflow `release.yml`, and the environment `pypi`. The first
   release then creates the project; no token is needed.
3. **crates.io, first release.** Trusted Publishing can only be configured for crates that exist. For
   the first release, create an API token with the scope *publish-new* and *publish-update* and store
   it as the secret `CARGO_REGISTRY_TOKEN` of the environment `crates-io`. (Alternatively, publish the
   first version locally with `python3 scripts/publish_crates.py`.)
4. **crates.io, afterwards.** For every published crate, add a Trusted Publisher (the crate's
   *Settings*): the repository's owner and name, the workflow `release.yml`, and the environment
   `crates-io`. Then delete the secret `CARGO_REGISTRY_TOKEN` and revoke the token.

## Each release

1. Set the new version in `[workspace.package]` of `Cargo.toml` and in the `version` of the internal
   crates under `[workspace.dependencies]`, and refresh the lock file (`cargo update --workspace`). The
   Python package takes its version from the crates.
2. Update [CHANGELOG.md](CHANGELOG.md): move the entries of *Unreleased* into a section
   `## [<version>] - <date>` and add its link at the end. `scripts/changelog-section.sh <version>`
   prints the notes the release will get.
3. Check locally:

   ```bash
   cargo publish --workspace --dry-run
   cd python && maturin build --release --sdist --out ../dist
   ```

   Running the workflow manually (*Actions*, *Release*, *Run workflow*) builds and checks the
   distributions without publishing them.
4. Commit, tag, and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

   The workflow refuses a tag that differs from the workspace version, publishes the packages, and
   creates the GitHub Release; nothing else is done by hand.

Published versions cannot be replaced: fix a broken release with a new version (and yank the broken
one on PyPI and crates.io if needed).

## If the crates.io job stops

The crates already published stay published, and `scripts/publish_crates.py` skips them. Fix the cause on `main`, then run the Release workflow manually with `publish_crates` checked (Actions, *Release*, *Run workflow*): it builds and checks the distributions again and publishes the remaining crates (after the approval of the environment `crates-io`). The GitHub Release of the tag is then created by hand, for example with `gh release create v<version> --verify-tag`.
