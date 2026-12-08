#!/usr/bin/env bash
# CPU-only Python 3.12 venv matching prime-rl main@4e94a86's verifiers stack, for
# testing the FHIR environment port (docs/rl-pilot-plan.md, "Environment port status").
# Usage: scripts/rl_venv.sh DIR   (DIR outside the repo; creates DIR/venv)
set -euo pipefail

dir=$(mkdir -p "${1:?usage: $0 DIR}" && cd "$1" && pwd)
repo=$(cd "$(dirname "$0")/.." && pwd)
prime_rl=4e94a8616558d99f9a39d6a1facbadbfe6233e86
verifiers=60290d436fcb4c2ad6dd7d0986bcf00ff2366031  # prime-rl's deps/verifiers
renderers=b6ab8c7d67229be6fb99d57a8395f978d94b0566  # prime-rl's deps/renderers

for name in verifiers renderers; do
  [ -d "$dir/$name" ] || git clone -q --filter=blob:none \
    "https://github.com/PrimeIntellect-ai/$name.git" "$dir/$name"
done
git -C "$dir/verifiers" checkout -q "$verifiers"
git -C "$dir/renderers" checkout -q "$renderers"
curl -sSfL -o "$dir/prime-rl-uv.lock" \
  "https://raw.githubusercontent.com/PrimeIntellect-ai/prime-rl/$prime_rl/uv.lock"
(cd "$dir/verifiers" && uv export -q --frozen --no-default-groups --no-emit-project \
  --no-hashes -o "$dir/verifiers-lock.txt")
uv venv -q --allow-existing --python 3.12 "$dir/venv"
py="$dir/venv/bin/python"

# verifiers' locked closure, re-pinned to prime-rl's lock where both name a version.
"$py" -I - "$dir/verifiers-lock.txt" "$dir/prime-rl-uv.lock" >"$dir/requirements.txt" <<'EOF'
import re, sys, tomllib
export, lock = sys.argv[1:]
pins = {}
for package in tomllib.load(open(lock, "rb"))["package"]:
    if "registry" in package.get("source", {}):
        pins.setdefault(package["name"], set()).add(package["version"])
for line in map(str.strip, open(export)):
    match = re.match(r"([\w.\-]+)==([^ ;]+)(.*)", line)
    if not line or line.startswith("#") or (match and match[1] in {"verifiers", "renderers"}):
        continue
    if match and len(pins.get(match[1], ())) == 1:
        line = f"{match[1]}=={next(iter(pins[match[1]]))}{match[3]}"
    print(line)
EOF

uv pip install -q --python "$py" -r "$dir/requirements.txt"
uv pip install -q --python "$py" --no-deps "$dir/verifiers" "$dir/renderers"
# The environment's own pin (verifiers==0.3.1) conflicts; its other needs are added here.
uv pip install -q --python "$py" --no-deps -e "$repo/environments/fhir_query_rl"
uv pip install -q --python "$py" "sqlglot>=30,<31" "pytest>=9,<10" "pytest-asyncio>=1,<2"
"$py" -c "from importlib.metadata import version as v; print(*(f'{p} {v(p)}' for p in \
('verifiers', 'renderers', 'mcp', 'openai', 'httpx2', 'transformers')), sep='; ')"
