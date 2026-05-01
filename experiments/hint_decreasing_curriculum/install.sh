#!/usr/bin/env bash
set -euo pipefail

# NOTE:
# - Use Python 3.10/3.11 (Ray/vLLM do not support Python 3.12 well).
# - flash-attn needs torch available during build, so we install it separately
#   with --no-build-isolation.

python -m pip install --upgrade pip setuptools wheel

# Build helpers used by flash-attn (pip wheels include the binaries)
python -m pip install --upgrade ninja cmake

python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install vllm==0.6.3 ray==2.42.1

# Install remaining deps but keep the pinned vLLM/Ray versions above.
tmp_reqs="$(mktemp)"
trap 'rm -f "$tmp_reqs"' EXIT
TMP_REQS_PATH="$tmp_reqs" python - <<'PY'
import re
import os
from pathlib import Path

lines = Path("requirements.txt").read_text().splitlines()
skip = re.compile(r"^(flash-attn|ray|vllm)\b")
kept = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#") and not skip.match(ln.strip())]
Path(os.environ["TMP_REQS_PATH"]).write_text("\n".join(kept) + "\n")
PY
python -m pip install -r "$tmp_reqs"

python -m pip install -e .

# flash-attn: avoid build isolation (needs torch), and avoid cross-device cache issues.
export TMPDIR="${TMPDIR:-$HOME/.cache/pip-tmp}"
mkdir -p "$TMPDIR"
python -m pip install flash-attn --no-build-isolation --no-cache-dir

python -m pip install wandb IPython matplotlib pyarrow
