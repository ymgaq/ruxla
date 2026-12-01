#!/usr/bin/env bash
# Prints the section of a version in CHANGELOG.md (without its heading and the
# link references at the end), for the notes of its GitHub Release; prints
# nothing if there is no such section.
#
#     scripts/changelog-section.sh 0.1.0
set -euo pipefail

version="${1:?usage: $0 <version>}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
awk -v heading="## [$version]" '
  /^## \[/ { if (found) exit; if (index($0, heading) == 1) { found = 1; next } }
  /^\[[^]]*\]: / { if (found) exit }
  found { print }
' "$root/CHANGELOG.md" | sed -e '/./,$!d' | sed -e ':a' -e '/^\n*$/{$d;N;ba' -e '}'
