#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "[$(date '+%F %T')] NOTE: \`e2h_countdown_screen.sh\` is deprecated. Redirecting to \`e2h_screen.sh\`."
exec bash "$PROJECT_ROOT/e2h_screen.sh" "$@"
