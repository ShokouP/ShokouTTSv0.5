# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Conservative single-GPU admission, not a reservation against other programs."""

import os, subprocess, sys

LIMIT_MIB = 20 * 1024
RESERVE_MIB = 2048
MAX_POOL_MIB = 4096
MIN_POOL_MIB = 1536


def inspect_card():
    raw = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=4,
        check=True,
    )
    rows = raw.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError("single GPU required")
    total, used, free = map(int, rows[0].split(","))
    if not (total > 0 and 0 <= used <= total and 0 <= free <= total):
        raise ValueError("invalid counters")
    return total, used, free


def allowance(total, used, free):
    # Include reserved driver memory when it is accounted separately.
    headroom = min(total, LIMIT_MIB) - max(used, total - free) - RESERVE_MIB
    return min(headroom, MAX_POOL_MIB) if headroom >= MIN_POOL_MIB else 0


def choose(request):
    if request == "cpu":
        return "cpu"
    if request != "cuda":
        raise ValueError("device must be cpu or cuda")
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            raise ValueError("CUDA disabled")
        initial = allowance(*inspect_card())
        if not initial:
            raise ValueError("insufficient room below 20 GiB")
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        size = torch.cuda.get_device_properties(0).total_memory
        cap = min(initial, allowance(*inspect_card()))
        if not cap:
            raise ValueError("insufficient room after initialization")
        torch.cuda.set_per_process_memory_fraction(cap * 1024**2 / size, 0)
        print("PyTorch CUDA pool capped at", cap, "MiB", file=sys.stderr)
        return "cuda"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, AttributeError) as exc:
        print("CPU fallback:", exc, file=sys.stderr)
        return "cpu"


def guard(device):
    if device != "cuda":
        return
    total, used, free = inspect_card()
    if max(used, total - free) >= min(total, LIMIT_MIB) - 1024:
        raise RuntimeError("GPU headroom changed. Please retry on CPU in a new directory.")
