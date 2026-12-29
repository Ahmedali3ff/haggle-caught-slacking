"""What this entry actually scores on people it never trained on.

    python validate.py

Needs train/ next to it. Trains on four fifths of the people, guesses on the fifth,
five times over, then scores the guesses with the competition's own time F1.
Nothing here touches test/ or the hidden videos.
"""

import numpy as np
from sklearn.model_selection import GroupKFold

from data import load_train, shrink
from predict import fit_pca, make_model, table
from stretches import stretches


def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def merge(spans, duration):
    out = []
    for s, e in sorted((max(0, s), min(e, duration)) for s, e in spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        elif s < e:
            out.append([s, e])
    return out


def f1(actual, predicted, durations):
    """The competition's score: time F1, pooled over every video."""
    predicted = [merge(p, d) for p, d in zip(predicted, durations)]
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0


def chances_out_of_fold(videos, xs, ys):
    """A chance for every second of every video, from a model that never saw that person."""
    people = np.array([v["person"] for v in videos])
    pca = fit_pca(xs)  # on all of train: PCA is unsupervised, so it leaks no labels
    tables = [table(x, pca) for x in xs]
    chances = [None] * len(videos)
    for fold, (train, valid) in enumerate(GroupKFold(5).split(np.arange(len(videos)), groups=people), 1):
        x, y = shrink(np.concatenate([tables[i] for i in train]), np.concatenate([ys[i] for i in train]))
        model = make_model().fit(x, y)
        for i in valid:
            chances[i] = model.predict_proba(tables[i])[:, 1]
        print(f"  fold {fold}: {len(train)} train videos, {len(valid)} held out")
    return chances


def score(videos, chances, which=None, **settings):
    which = range(len(videos)) if which is None else list(which)
    actual = [videos[i]["segments"] for i in which]
    predicted = [stretches(chances[i], **settings) for i in which]
    return f1(actual, predicted, [videos[i]["duration"] for i in which])


def main():
    videos, xs, ys = load_train()
    print(f"{len(videos)} videos from {len(set(v['person'] for v in videos))} people")
    chances = chances_out_of_fold(videos, xs, ys)

    print(f"\nall videos, default settings: {score(videos, chances):.3f}")
    print(f"flag every second:            "
          f"{score(videos, chances, threshold=0.0, width=1, min_seconds=1):.3f}")
    print("flag nothing:                 0.000")

    print("\nthreshold:")
    for threshold in (0.4, 0.5, 0.6, 0.7, 0.8):
        print(f"  {threshold:.1f}  {score(videos, chances, threshold=threshold):.3f}")
    print("min_seconds:")
    for min_seconds in (1, 2, 3, 5, 8, 12):
        print(f"  {min_seconds:2d}   {score(videos, chances, min_seconds=min_seconds):.3f}")

    # Pick settings on half the people, then check them on the other half: the best
    # number on the people you tuned on is always flattering.
    people = sorted({v["person"] for v in videos})
    half = set(people[::2])
    tune = [i for i, v in enumerate(videos) if v["person"] in half]
    check = [i for i, v in enumerate(videos) if v["person"] not in half]
    grid = [(t, m) for t in (0.4, 0.5, 0.6, 0.7) for m in (2, 3, 5, 8)]
    best = max(grid, key=lambda g: score(videos, chances, tune, threshold=g[0], min_seconds=g[1]))
    print(f"\nbest on half the people: threshold {best[0]}, min_seconds {best[1]} "
          f"-> {score(videos, chances, tune, threshold=best[0], min_seconds=best[1]):.3f}")
    print(f"same settings, other people: {score(videos, chances, check, threshold=best[0], min_seconds=best[1]):.3f}")
    print(f"default settings, other people: {score(videos, chances, check):.3f}")


if __name__ == "__main__":
    main()
