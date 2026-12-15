# Method

## Preparation

Each image is reduced to the coin disc at 512 px. For photographs the disc is found by thresholding (whichever side
of an Otsu threshold differs from the border), with a fallback to a Hough circle; a component that is not round
(a pen note or a neighbouring coin touching it) is peeled with a morphological opening. For cut-out catalogue
plates ('print' profile) the crop is taken as the coin and halftone dots are blurred away. Contrast is equalised
locally (CLAHE) after light denoising. The flan outline is kept for duplicate detection.

## Alignment

Two sides of a die study differ by rotation (photographs), shift (off-centre strikes), small scale (crops), wear,
corrosion and light. The scorer keeps several alignment hypotheses and lets point-level evidence choose:

1. RootSIFT correspondences with a ratio test and mutual check, then a RANSAC similarity fit.
2. A rotation, shift and scale search on a band-pass image (design kept, wear and texture dropped): for every
   angle and scale, FFT cross-correlation gives the best shift; the top three hypotheses are kept. Nine scales from
   0.66 to 1.5 are screened at half resolution and the best three (with 1.0) searched in full.
3. ECC refinement of the best hypothesis.
4. For every hypothesis, guided matching: each keypoint looks for its partner only near where the hypothesis puts
   it, and a similarity is fitted with a 3 px tolerance; the fit is refined twice. The hypothesis with most points
   in agreement wins. A wrong rotation leaves few points agreeing, the right one many, even on a worn coin.

The rim is excluded throughout: its lighting highlight and the flan edge say nothing about the die.

## Scores

After alignment: points agreeing within 3 px and their residual, correlation of fine detail (high-pass), share of
coin patches whose detail agrees, the SSIM-derived distance of Labedan et al. (2025), and, for duplicates, toning
(very low frequencies), micro-texture (very high frequencies) and flan-outline overlap.

## Probabilities, dies and estimates

A logistic model turns the scores into a link probability, recalibrated by isotonic regression on out-of-fold
scores with folds that keep whole types or sets together. Probabilities reported for a held-out group are nested:
the isotonic map applied to it is fitted on the other folds only. Dies are formed by agglomerative clustering on
1 - p. Reviewer decisions and known labels bind: a rejected pair is set far apart and never ends in one die (its
cluster is split along the weakest link), and a confirmed pair merges the two dies it joins. The original number of
dies uses Esty's 2011 geometric model, D = n d / (n - d); the interval is simulated under the same model and widened
by resampling doubtful links at their probabilities, each resolved as a reviewer's answer would be.

## Both sides

Coins on one reverse die usually share an obverse die (in the RRDP, 62% to 75% of such coin pairs against about 1%
of coin pairs of an issue). An optional two-sided model, a logistic regression per side on both sides' logits and
their product fitted on labelled studies, combines a coin pair's two probabilities. A label-free alternative (EM for
the four-state prior of the two die relations) overestimates the pairing, because a coin's two sides come off one
photograph and their scores share its quality.

## Local disagreement

After alignment the coin is cut into a 16 by 16 grid; windows with fine detail on both coins are correlated. The
second-lowest window correlation, the share of windows below 0.1 and the largest connected group of such windows
describe a compact disagreement inside an otherwise agreeing pair, which is how a control mark or a recut letter
shows. The group's box is drawn on the review page.

## Readability, die states, whole coinages

A readability model scores each image with image measures alone (detail energy, noise share, sharpness, contrast,
keypoints, resolution) and is trained where dies are known. Coins a reviewer marks unreadable are left out of dies
and counts. Die states: the coins of a die are aligned onto one reference; relief that stands out against the other
coins, connects and recurs counts as damage; coins are ordered by damage and the order is accepted only if it is
more nested than matrices with the same margins (curveball null). For whole coinages, a coarse rotation, scale and
shift screen of every pair on 64-pixel band-pass images picks each coin's candidates before full scoring.

## Validation (night 1, see NIGHT1.md)

| set | images | check | result |
|---|---|---|---|
| Juillac (ACCADIL), Roman 294-313 | 329 | ROC AUC per set, paper's AC_max clustering | 7 of 8 sets at the paper's level or above; DS8 0.895 vs 0.997; precision 0.97 |
| Synthetic dies, realistic light | 222 | train on one study, score another | ROC 0.985, BCubed F1 0.986, duplicates 20/20 with 0.85% false flags |
| RRDP archive plates, 40 types held out | 2,780 | ROC AUC, BCubed F1, die count | ROC 0.92 obverse, 0.88 reverse; BCubed F1 0.92 and 0.89; obverse die count within 11% (median) |
| Berlin Byzantine gold, public domain | 214 | die links; planted copies | no die links among 107 coins; 5 of 5 planted copies rejoined |
