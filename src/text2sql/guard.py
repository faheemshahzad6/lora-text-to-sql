"""A memory guard so a run on a shared machine stops itself instead of pushing others into swap."""

from __future__ import annotations

import os
import sys
import threading
import time

import mlx.core as mx

DEFAULT_LIMIT_GB = 20.0


def start_memory_guard(limit_gb: float = DEFAULT_LIMIT_GB, interval_s: float = 1.0) -> None:
    """Exit the process (code 3) as soon as MLX holds more than limit_gb of active memory."""
    mx.set_cache_limit(int(2e9))
    limit = limit_gb * 1e9

    def watch() -> None:
        while True:
            active = mx.get_active_memory()
            if active > limit:
                print(f"memory guard: {active / 1e9:.1f} GB active, limit {limit_gb} GB; stopping",
                      file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(interval_s)

    threading.Thread(target=watch, daemon=True).start()
