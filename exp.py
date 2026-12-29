"""Local experiments against train/ only. Not part of the entry; it exists so the
README's numbers are measured here rather than borrowed.

    python exp.py            (needs train/ next to it)

Every number is pooled time F1 over five person-grouped folds, so no video in a
fold's validation set belongs to a person the fold trained on.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from data import load_train
from features import change
from predict import fit_pca, make_model
from stretches import stretches
from validate import f1


def pooled(videos, chances, **settings):
    actual = [v["segments"] for v in videos]
    predicted = [stretches(chances[i], **settings) for i in range(len(videos))]
    return f1(actual, predicted, [v["duration"] for v in videos])


def stretch_weights(video, seconds):
    """Weight each second by how long the stretch it belongs to is: the score counts time."""
    w = np.ones(seconds, dtype=np.float32)
    for start, end in video["segments"]:
        a, b = int(start), int(np.ceil(end))
        w[a:b] = b - a
    return w


def keep(x, y, w, ratio=3, seed=0):
    """Every unfocused second plus `ratio` times as many focused ones, weights kept in step."""
    unfocused = np.flatnonzero(y == 1)
    focused = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    take = min(len(focused), ratio * len(unfocused)) if len(unfocused) else 0
    keep_rows = np.concatenate([unfocused, rng.choice(focused, take, replace=False)])
    keep_rows.sort()
    if w is None:
        return x[keep_rows], y[keep_rows], None
    return x[keep_rows], y[keep_rows], w[keep_rows]


def out_of_fold(videos, tables, ys, weights=None, fit="boost", cap=40000):
    people = np.array([v["person"] for v in videos])
    chances = [None] * len(videos)
    for train, valid in GroupKFold(5).split(np.arange(len(videos)), groups=people):
        x = np.concatenate([tables[i] for i in train])
        y = np.concatenate([ys[i] for i in train])
        w = np.concatenate([weights[i] for i in train]) if weights is not None else None
        x, y, w = keep(x, y, w)

        if fit == "boost":
            model = make_model().fit(x, y, sample_weight=w)
        else:
            if len(x) > cap:  # a linear model on 512 columns is slow; a sample is enough
                rows = np.random.default_rng(0).choice(len(x), cap, replace=False)
                x, y = x[rows], y[rows]
            model = LogisticRegression(max_iter=300).fit(x, y)
        for i in valid:
            chances[i] = model.predict_proba(tables[i])[:, 1]
    return chances


def main():
    videos, xs, ys = load_train()
    pca = fit_pca(xs)
    moved = [change(x) for x in xs]
    both = [np.hstack([m, pca.transform(x).astype(np.float32)]) for m, x in zip(moved, xs)]
    weights = [stretch_weights(v, len(y)) for v, y in zip(videos, ys)]
    print(f"{len(videos)} videos, {len(set(v['person'] for v in videos))} people")

    print("\nfeatures, default settings")
    for name, chances in (
        ("logistic regression, raw 512", out_of_fold(videos, xs, ys, fit="linear")),
        ("boosted, change only (10)", out_of_fold(videos, moved, ys)),
        ("boosted, change + PCA16 (26)", out_of_fold(videos, both, ys)),
        ("boosted, change + PCA16, weighted", out_of_fold(videos, both, ys, weights=weights)),
    ):
        print(f"  {name:34s} {pooled(videos, chances):.3f}")

    chances = out_of_fold(videos, both, ys)
    print("\npost-processing, change + PCA16")
    for threshold in (0.4, 0.5, 0.6, 0.7, 0.8):
        print(f"  threshold {threshold:.1f}                      {pooled(videos, chances, threshold=threshold):.3f}")
    for width in (1, 3, 5, 9, 15):
        print(f"  width {width:2d}                          {pooled(videos, chances, width=width):.3f}")
    for min_seconds in (1, 2, 3, 5, 8, 12):
        print(f"  min_seconds {min_seconds:2d}                    {pooled(videos, chances, min_seconds=min_seconds):.3f}")
    for max_gap in (0, 2, 5):
        print(f"  max_gap {max_gap:2d}                        {pooled(videos, chances, max_gap=max_gap):.3f}")


if __name__ == "__main__":
    main()
