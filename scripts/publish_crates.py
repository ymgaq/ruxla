"""Publishes the workspace's crates to crates.io in dependency order.

Used by `.github/workflows/release.yml`. Each crate whose version is already on
crates.io is skipped, so a release that stopped halfway can simply be run
again. crates.io limits how many new crates an account can publish in a short
time; when it answers with that limit, this waits until the time it names (or
ten minutes) and retries.

    python3 scripts/publish_crates.py            # publish (CARGO_REGISTRY_TOKEN set)
    python3 scripts/publish_crates.py --dry-run  # print the order and what is on crates.io
"""

import email.utils
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

USER_AGENT = "ruxla-release (https://github.com/ymgaq/ruxla)"
MAX_ATTEMPTS = 20
DEFAULT_WAIT_S = 600


def workspace_order():
    """The publishable crates of the workspace, each after its dependencies."""
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    crates = {
        p["name"]: p
        for p in meta["packages"]
        if p["id"] in meta["workspace_members"] and p.get("publish") is None
    }
    deps = {
        name: {
            d["name"]
            for d in p["dependencies"]
            # Dev-dependencies too: a dev-dependency with a version stays in
            # the published manifest, so crates.io must already have it.
            if d["name"] in crates
        }
        for name, p in crates.items()
    }
    order, done = [], set()

    def visit(name, path=()):
        if name in done:
            return
        if name in path:
            sys.exit(f"dependency cycle: {' -> '.join(path + (name,))}")
        for d in sorted(deps[name]):
            visit(d, path + (name,))
        done.add(name)
        order.append(name)

    for name in sorted(crates):
        visit(name)
    return [(name, crates[name]["version"]) for name in order]


def published(name, version):
    """Whether `name` `version` is on crates.io."""
    req = urllib.request.Request(
        f"https://crates.io/api/v1/crates/{name}/{version}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def wait_time(output):
    """Seconds to wait from crates.io's rate-limit message, if it names a time."""
    m = re.search(r"try again after ([A-Z][a-z]{2}, \d{1,2} [A-Z][a-z]{2} \d{4} [\d:]{8} GMT)", output)
    if m:
        until = email.utils.parsedate_to_datetime(m.group(1))
        return max(30, (until - datetime.now(timezone.utc)).total_seconds() + 15)
    return DEFAULT_WAIT_S


def publish(name, version):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"publishing {name} {version} (attempt {attempt})", flush=True)
        p = subprocess.run(
            ["cargo", "publish", "-p", name, "--locked"], capture_output=True, text=True
        )
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        if p.returncode == 0:
            return
        out = p.stdout + p.stderr
        if published(name, version):
            print(f"{name} {version} is on crates.io", flush=True)
            return
        if re.search(r"429|Too Many Requests|too many new crates|rate limit", out, re.I):
            wait = wait_time(out)
            print(f"rate limited: waiting {wait / 60:.1f} min", flush=True)
            time.sleep(wait)
            continue
        sys.exit(f"cargo publish -p {name} failed")
    sys.exit(f"{name}: still rate limited after {MAX_ATTEMPTS} attempts")


def main():
    dry_run = "--dry-run" in sys.argv[1:]
    for name, version in workspace_order():
        if published(name, version):
            print(f"skip {name} {version}: already on crates.io", flush=True)
        elif dry_run:
            print(f"would publish {name} {version}", flush=True)
        else:
            publish(name, version)


if __name__ == "__main__":
    main()
