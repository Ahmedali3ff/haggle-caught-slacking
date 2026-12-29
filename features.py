"""Turning the CLIP embeddings into a few numbers per second.

The embeddings say what is on screen; these say how much the screen is moving,
which is the signal that carries most of the score: a frozen screen or a screen
that keeps flipping to the same other window is what slacking looks like from
above, and it is a pattern a tree can draw and a straight line cannot.
"""

import numpy as np

# Seconds either side to compare with. 1 catches a single frame changing, 10 sees a
# screen that has been still for a while.
LAGS = (1, 2, 3, 5, 10)


def change(x, lags=LAGS):
    """How much the screen changes around each second.

    For each lag: the cosine similarity between second k and second k - lag, and
    between second k and second k + lag. Both are 1.0 at the edges, where there is
    no neighbour to compare with. Lower means the screen changed more.
    """
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    columns = []
    for lag in lags:
        before_after = np.ones((n, 2), dtype=np.float32)
        if 0 < lag < n:
            same = (x[:-lag] * x[lag:]).sum(axis=1)
            before_after[lag:, 0] = same      # this second against `lag` seconds before
            before_after[:-lag, 1] = same     # this second against `lag` seconds after
        columns.append(before_after)
    if not columns:
        return np.zeros((n, 0), dtype=np.float32)
    return np.hstack(columns)
