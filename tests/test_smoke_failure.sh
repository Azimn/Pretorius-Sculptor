#!/usr/bin/env bash
# Controlled failure only: no GPU, checkpoint or upstream execution.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/scripts" "$TMP/bin"
cp "$ROOT/scripts/run_upstream_smoke.sh" "$TMP/scripts/"
cat > "$TMP/bin/python" <<'FAKE'
#!/usr/bin/env bash
if [[ -v GENERATOR_BACKEND || -v PERSONA_FILE || -v TOPK_INDICES ]]; then exit 99; fi
printf 'synthetic preflight stdout\n'
printf 'synthetic preflight stderr\n' >&2
exit 73
FAKE
chmod +x "$TMP/bin/python"
set +e
PATH="$TMP/bin:$PATH" GENERATOR_BACKEND=hf PERSONA_FILE=fake TOPK_INDICES=fake \
    bash "$TMP/scripts/run_upstream_smoke.sh"
status=$?
set -e
test "$status" -eq 73
runs=("$TMP"/runs/upstream-smoke-*)
test "${#runs[@]}" -eq 1
cd "${runs[0]}"
grep -qx 'exit_status=73' result.txt
grep -qx 'backend=vllm' settings.txt
grep -qx 'synthetic preflight stdout' stdout.log
grep -qx 'synthetic preflight stderr' stderr.log
sha256sum -c manifest.sha256
printf 'PASS: controlled failure evidence retained; not Gate A execution.\n'
