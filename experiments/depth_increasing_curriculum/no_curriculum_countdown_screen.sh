#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "[$(date '+%F %T')] NOTE: \`no_curriculum_countdown_screen.sh\` is deprecated. Redirecting to \`no_curriculum_screen.sh\`."
exec bash "$PROJECT_ROOT/no_curriculum_screen.sh" "$@"
