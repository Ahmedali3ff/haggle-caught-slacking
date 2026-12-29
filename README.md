# Caught Slacking

Haggle week 2. A coding timelapse is given as one CLIP embedding per second; the job
is to say which stretches of it the person was not working on their project. Scored
by time F1 against the reviewers' marks, pooled over the videos.

`predict.py` trains its own model inside the run, from `train/`, and writes
`predictions.csv`. No weight files, no downloads, nothing to install beyond what the
box already has.

## How it works

Two things say "not working", and they are different:

* **The screen stops moving.** A frozen frame, or a screen that keeps coming back to
  the same picture, is the strongest signal in the data.
* **What is on screen.** An editor, a terminal and a game sit in different places in
  the 512 numbers CLIP gives each second.

So every second gets 26 numbers:

* 10 from `features.change`: for each of 1, 2, 3, 5 and 10 seconds, the cosine
  similarity between this second and the one that far before it, and the one that
  far after it. Near 1 means nothing changed.
* 16 from a PCA of the raw embedding, fitted on every tenth second of the training
  videos. It keeps the directions that vary most between seconds: roughly, what is
  on screen.

LightGBM (200 trees, depth left to grow) turns those into a chance per second.
Training rows are every unfocused second plus three times as many focused ones
picked at random, because about one second in twenty is unfocused and an unbalanced
model just answers "focused" and scores nothing.

Then `stretches.py`: average each second's chance with the two either side, cut at
0.6, join the runs, drop anything shorter than 3 seconds. All four numbers were
picked with `validate.py`, not by hand.

Gradient boosting rather than logistic regression is the one choice that mattered:
"the screen has been still for six seconds" is not a straight line through the
features, and the same 10 columns score about 0.2 with a linear model against
about 0.6 with trees.

## What I tried, and what happened

* Logistic regression on the raw 512 numbers. It learns something, but it cannot see
  that a still screen matters more than a bright one. Kept only as the baseline
  `validate.py` beats.
* Pasting each second's neighbours' embeddings next to it (1,536 columns) instead of
  the 10 change columns. More columns, worse score: the model spends its splits on
  detail that does not repeat between people.
* The `change` columns on their own, then `change` plus a 16-column PCA of the
  embedding. The PCA part is a small gain; it is in because it is cheap.
* Training on all the focused seconds instead of shrinking them. The model answers
  "focused" everywhere and scores nothing, which is why `shrink` exists.
* Merging stretches that are a couple of seconds apart. It joined real marks into
  false long ones and scored worse, so `max_gap` stays 0.

`validate.py` prints the score of the current settings, split by person, so the
numbers above can be checked rather than trusted.

## Running it

The box gives you two read-only folders next to `predict.py`:

```
train/   train.json, embeddings.npz
test/    videos.csv (id,duration,frames), embeddings.npz, frames/<id>/000000.jpg...
```

Then:

```bash
python predict.py
```

It writes `predictions.csv` with the header `id,start,end`, one row per stretch, and
prints how long training and prediction took. On this machine the whole thing takes
about 10 seconds for 4,500 training videos and 1,555 test videos, well inside the
60-minute budget.

To score it locally you need `train/` only:

```bash
python validate.py
```

That holds out whole people, five ways, and reports the competition's own time F1
for a few thresholds and minimum lengths, plus the same settings checked on the half
of the people they were not tuned on. The second number is the honest one.

## Files

```
predict.py     trains, predicts, writes predictions.csv
data.py        loading train/, per-second labels, shrink
features.py    the 10 change columns
stretches.py   chances -> stretches
validate.py    person-grouped cross-validation and the score
```

## Data

The timelapses, the labels and the embeddings belong to Hack Club's Haggle and the
people who recorded them. Nothing from `train/` or `test/` is in this repo, and
nothing here tries to work out who anyone in the videos is. `.gitignore` keeps the
data and the predictions out.
