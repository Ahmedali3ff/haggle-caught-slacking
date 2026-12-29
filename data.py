"""Loading the labelled timelapses.

The box puts train.json and embeddings.npz in train/ next to predict.py, laid out
exactly like the Data tab, so the same code runs on a laptop and in the box.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "train"


def labels(video, seconds):
    """One 0/1 answer per second: 1 where an unfocused stretch touches the second.

    `seconds` is the number of rows in the video's embedding array, not `duration`:
    the two can differ by a second.
    """
    y = np.zeros(seconds, dtype=np.int8)
    for start, end in video["segments"]:
        y[int(start):int(np.ceil(end))] = 1
    return y


def load_train(skip=(), folder=TRAIN):
    """Every train video with frames: its row, its per-second embeddings, its labels.

    Videos listed in `skip` are left out. predict.py skips the videos in test/,
    because the public demo run's videos are also in train/ and training on them
    would make the demo score a lie.
    """
    folder = Path(folder)
    embeddings = np.load(folder / "embeddings.npz")
    with open(folder / "train.json") as f:
        rows = json.load(f)

    videos, xs, ys = [], [], []
    for video in rows:
        if video["id"] in skip:
            continue
        x = embeddings[video["id"]]
        if len(x):  # a video ffmpeg could not read has no rows
            videos.append(video)
            xs.append(np.asarray(x, dtype=np.float32))
            ys.append(labels(video, len(x)))
    return videos, xs, ys


def shrink(x, y, ratio=3, seed=0):
    """Every unfocused second, plus `ratio` times as many focused ones picked at random.

    About one second in twenty is unfocused, so a model trained on all of it learns
    to answer "focused" and scores nothing.
    """
    unfocused = np.flatnonzero(y == 1)
    focused = np.flatnonzero(y == 0)
    if not len(unfocused) or not len(focused):
        return x, y
    rng = np.random.default_rng(seed)
    take = min(len(focused), ratio * len(unfocused))
    focused = rng.choice(focused, take, replace=False)
    keep = np.concatenate([unfocused, focused])
    keep.sort()
    return x[keep], y[keep]
