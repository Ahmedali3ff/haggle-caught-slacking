# Caught Slacking

Haggle week 2. A coding timelapse is given as one CLIP embedding per second; the job
is to say which stretches of it the person was not working on their project. Scored
by time F1 against the reviewers' marks, pooled over the videos.

`predict.py` trains its own model inside the run, from `train/`, and writes
`predictions.csv`. No weight files, no downloads, nothing to install beyond what the
box already has.

## The score

Five person-grouped folds over all 6,060 training videos (423 people in the folds:
one person's videos all had no readable frames), pooled time F1:

| | F1 |
| --- | --- |
| **this entry, default settings** | **0.592** |
| flag every second | 0.082 |
| flag nothing | 0.000 |

Every number below is measured the same way, by `validate.py` and `exp.py`.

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

LightGBM (200 trees) turns those into a chance per second. Training rows are every
unfocused second plus three times as many focused ones picked at random, because
only about one second in twenty-three is unfocused and an unbalanced model just
answers "focused" and scores nothing.

Then `stretches.py`: average each second's chance with the two either side, cut at
0.6, join the runs, drop anything shorter than 3 seconds.

## What I tried, and what it scored

| idea | F1 |
| --- | --- |
| logistic regression on the raw 512 numbers | 0.300 |
| gradient boosting on the 10 change numbers only | 0.589 |
| gradient boosting on change + 16 PCA numbers | **0.592** |
| the same, with training rows weighted by stretch length | 0.304 |

* **Change beats content.** Ten numbers about how much the screen moves carry almost
  all of the score; the raw embeddings on their own get a third of it. Gradient
  boosting rather than logistic regression is what turns that into a score: "the
  screen has been still for six seconds" is not a straight line through the
  features.
* **Weighting by stretch length is a trap.** It sounds right, because the score
  counts seconds, but it pushed the model to be greedy and the F1 fell to 0.30.
* **Threshold.** 0.4 → 0.564, 0.5 → 0.589, **0.6 → 0.592**, 0.7 → 0.572, 0.8 → 0.547.
* **Smoothing width.** 1 → 0.590, 3 → 0.592, 5 → 0.592, 9 → 0.592, 15 → 0.583.
* **Shortest stretch.** 1 s → 0.589, 3 s → 0.592, 5 s → 0.593, 8 s → 0.584, 12 s → 0.571.
* **Merging nearby stretches.** `max_gap` 2 → 0.593, 5 → 0.594. Inside the noise, so
  it stays at 0.
* **Rolling-window features add nothing.** Six more columns, the average screen change
  over the last and next 5, 15 and 31 seconds, to say "still for a while" directly:
  0.592, the same as without them. The lag columns already say it.
* **Matching the true unfocused rate is worse than a fixed threshold.** Picking the
  threshold so the model flags about as much time as the labels say is unfocused
  (4.3%) scores 0.585, and 3% or 4% targets score 0.590 and 0.591. The fixed 0.6
  wins, so the threshold is not tuned to the prior.
* **Tuning does not transfer.** Picking the best threshold and minimum length on half
  the people gave 0.628 on that half and 0.557 on the other, while the plain
  defaults scored 0.556 there. So the defaults are kept, and the sweeps above are
  reported rather than mined for the last thousandth.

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
prints how long training and prediction took. On a laptop, training on 4,500 videos
and predicting 1,555 takes about 6 seconds; the box allows 60 minutes.

To score it locally you need `train/` only:

```bash
python validate.py
```

That holds out whole people, five ways, and reports the competition's own time F1
for a few thresholds and minimum lengths, plus the same settings checked on the half
of the people they were not tuned on. The second number is the honest one.

`exp.py` is the same thing for the feature comparisons in the table above.

## Files

```
predict.py     trains, predicts, writes predictions.csv
data.py        loading train/, per-second labels, shrink
features.py    the 10 change columns
stretches.py   chances -> stretches
validate.py    person-grouped cross-validation and the score
exp.py         the feature and setting comparisons in this README
```

## Data

The timelapses, the labels and the embeddings belong to Hack Club's Haggle and the
people who recorded them. Nothing from `train/` or `test/` is in this repo, and
nothing here tries to work out who anyone in the videos is. `.gitignore` keeps the
data and the predictions out.
