#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "[$(date '+%F %T')] NOTE: \`uft_countdown_screen.sh\` is deprecated. Redirecting to \`uft_screen.sh\`."
exec bash "$PROJECT_ROOT/uft_screen.sh" "$@"
