#!/usr/bin/env python3
"""Validate that CUDA_VISIBLE_DEVICES is respected.

This script is called from `scripts/train.sh` before launching Ray / training to avoid
accidentally using GPU:0 (or any GPU outside the requested list) due to environment
propagation issues.

Expected behavior:
- If CUDA_VISIBLE_DEVICES is set to a comma-separated list, then torch.cuda.device_count()
  must equal the number of listed devices.
- The script exits with non-zero status on mismatch.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cuda_visible:
        print("[enforce_cuda_visible] ERROR: CUDA_VISIBLE_DEVICES is not set.", file=sys.stderr)
        return 2

    try:
        requested = [x.strip() for x in cuda_visible.split(",") if x.strip()]
    except Exception:
        print(f"[enforce_cuda_visible] ERROR: Failed to parse CUDA_VISIBLE_DEVICES={cuda_visible!r}", file=sys.stderr)
        return 2

    if not requested:
        print(f"[enforce_cuda_visible] ERROR: Empty CUDA_VISIBLE_DEVICES={cuda_visible!r}", file=sys.stderr)
        return 2

    try:
        import torch
    except Exception as e:
        print(f"[enforce_cuda_visible] ERROR: Failed to import torch: {e}", file=sys.stderr)
        return 2

    detected = int(torch.cuda.device_count())
    expected = len(requested)

    print(f"[enforce_cuda_visible] CUDA_VISIBLE_DEVICES={cuda_visible} (expected_count={expected})")
    print(f"[enforce_cuda_visible] torch.cuda.device_count()={detected}")

    if detected != expected:
        print(
            "[enforce_cuda_visible] ERROR: GPU count mismatch. "
            "CUDA_VISIBLE_DEVICES may not be respected in this process.",
            file=sys.stderr,
        )
        return 1

    # Best-effort: print device names for debugging.
    for i in range(detected):
        try:
            name = torch.cuda.get_device_name(i)
            cap = torch.cuda.get_device_capability(i)
            print(f"[enforce_cuda_visible]   GPU {i}: {name} (CC {cap[0]}.{cap[1]})")
        except Exception as e:
            print(f"[enforce_cuda_visible]   GPU {i}: <error reading name: {e}>")

    print("[enforce_cuda_visible] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

