"""Per-second chances in, [start, end) stretches out.

The score wants stretches of time, not per-second answers, so the last step is
always the same: smooth the chances, cut at a threshold, join the runs, drop the
blips.
"""

import numpy as np


def smooth(chance, width=1):
    """Average each second with its neighbours over a window of `width` seconds.

    Written with numpy rather than scipy so the file has one fewer thing to import
    in the box. The edges reuse the first and last value.
    """
    chance = np.asarray(chance, dtype=np.float64)
    if width <= 1 or len(chance) < 2:
        return chance
    half = width // 2
    padded = np.pad(chance, half, mode="edge")
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(padded, kernel, mode="valid")[:len(chance)]


def stretches(chance, threshold=0.6, width=5, min_seconds=3, max_gap=0):
    """Runs of seconds whose chance is above `threshold`, as (start, end) pairs."""
    chance = smooth(chance, width)
    found, start = [], None
    for k, c in enumerate(list(chance) + [0.0]):  # the extra 0 closes a run at the very end
        if c > threshold and start is None:
            start = k
        elif c <= threshold and start is not None:
            found.append([start, k])
            start = None

    joined = []
    for start, end in found:
        if joined and start - joined[-1][1] <= max_gap:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [(start, end) for start, end in joined if end - start >= min_seconds]
