"""Caught Slacking: find the seconds a coder stopped working.

    python predict.py

Reads train/ (train.json, embeddings.npz) and test/ (videos.csv, embeddings.npz)
next to this file, as the box lays them out, and writes predictions.csv with the
header id,start,end.

The model is trained inside this run, on the labelled timelapses in train/, so the
repo carries no weight file, pins no library versions and downloads nothing. The
box has LightGBM, scikit-learn, numpy and pandas already; there is no
requirements.txt because nothing else is needed.
"""

import csv
import time
from pathlib import Path

import numpy as np

from data import load_train, shrink
from features import change
from stretches import stretches

HERE = Path(__file__).resolve().parent
TEST = HERE / "test"

# Settings, measured with validate.py on people the model never trained on.
THRESHOLD = 0.6   # a second above this chance counts as unfocused
WIDTH = 5         # average each second with the two either side
MIN_SECONDS = 3   # a blip shorter than this is almost always a false alarm
SCREEN_PARTS = 16  # how many PCA columns to keep for what is on screen
SEED = 0


def read_test():
    with open(TEST / "videos.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, np.load(TEST / "embeddings.npz")


def fit_pca(xs, parts=SCREEN_PARTS):
    """Squeeze the 512 numbers of what is on screen down to `parts`, on every 10th second."""
    from sklearn.decomposition import PCA

    sample = np.concatenate([x[::10] for x in xs]) if xs else np.zeros((0, 512), np.float32)
    if len(sample) <= parts:
        return None
    return PCA(parts, random_state=SEED).fit(sample)


def table(x, pca=None):
    """One row per second: how much the screen moves, plus a squeezed view of what it shows."""
    moved = change(x)
    if pca is None or not len(x):
        return moved
    return np.hstack([moved, pca.transform(x).astype(np.float32)])


def make_model():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=200, learning_rate=0.05, verbose=-1, n_jobs=4, random_state=SEED
        )
    except ImportError:  # the box has LightGBM; this is the same kind of model if it ever doesn't
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, random_state=SEED
        )


def number(value):
    """Write whole seconds without a trailing .0, keep the rest short."""
    value = float(value)
    return int(value) if value.is_integer() else round(value, 3)


def main():
    started = time.time()
    rows, test = read_test()
    test_ids = {row["id"] for row in rows}

    # The public demo run's videos are also in train/, so they are left out here;
    # otherwise the demo score would be a memory test.
    videos, xs, ys = load_train(skip=test_ids)
    pca = fit_pca(xs)
    tables = [table(x, pca) for x in xs]
    seconds = sum(len(t) for t in tables)

    x, y = shrink(np.concatenate(tables), np.concatenate(ys))
    model = make_model().fit(x, y)
    trained = time.time() - started

    # The box runs this from the repo root, so cwd and HERE are the same; write to both
    # places when they are not, so predictions.csv is found either way.
    targets = [Path.cwd() / "predictions.csv"]
    if targets[0] != HERE / "predictions.csv":
        targets.append(HERE / "predictions.csv")

    stretches_written = 0
    with open(targets[0], "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for row in rows:
            video_id = row["id"]
            if video_id not in test.files:
                continue
            chance = np.zeros(len(test[video_id]))
            if len(chance):
                chance = model.predict_proba(table(test[video_id].astype(np.float32), pca))[:, 1]
            duration = float(row["duration"])
            for start, end in stretches(chance, THRESHOLD, WIDTH, MIN_SECONDS):
                end = min(end, duration)
                if start < end:
                    out.writerow([video_id, number(start), number(end)])
                    stretches_written += 1

    for extra in targets[1:]:
        extra.write_text(targets[0].read_text())

    print(
        f"trained on {len(videos)} videos / {seconds} seconds in {trained:.0f}s, "
        f"wrote {stretches_written} stretches for {len(rows)} videos "
        f"in {time.time() - started:.0f}s"
    )


if __name__ == "__main__":
    main()
