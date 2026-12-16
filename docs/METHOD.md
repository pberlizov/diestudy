# Method

This document describes each step of the method of diestudy for a technical reader in some detail. The
[README](../README.md) gives the measured results, and the [model card](../diestudy/models/MODEL_CARD.md) the training
data of each model.

## Preparation

Each image is reduced to the coin disc at 512 pixels before any comparison of two coins. A photograph's disc is
found by an Otsu threshold, on the side of it unlike the border, with a Hough circle as the fallback. A component that
is not round, such as a pen note or a neighbouring coin touching the disc, is peeled away by a morphological opening.

For cut-out catalogue plates (`--prints`) the crop is taken as the coin, and halftone dots are blurred away. Contrast
is equalised locally (CLAHE) after light denoising, and the flan outline is kept for the detection of duplicates.

## Alignment

Two sides of a die study differ by rotation and shift, and by small changes of scale. Wear and corrosion change
them further, and so does the light. The scorer keeps several alignment hypotheses and lets point-level evidence
choose among them.

1. RootSIFT correspondences with a ratio test and a mutual check, then a RANSAC similarity fit.
2. A search over rotation and scale on a band-pass image that keeps the design and drops wear. For every angle and
   scale, FFT cross-correlation gives the best shift, and the top three hypotheses go on. Nine scales between 0.66
   and 1.5 are screened at half resolution, and the best three (with 1.0) are searched in full.
3. ECC refinement of the best hypothesis.
4. Guided matching for every hypothesis. Each keypoint looks for its partner near the place the hypothesis puts it,
   and a similarity is fitted with a tolerance of 3 pixels and refined twice. The hypothesis with the most points in
   agreement wins, since a wrong rotation leaves few points in agreement and the right one many.

The rim is left out of every step after the preparation, since its highlight says nothing of the die and neither does
the flan edge.

## Features

After alignment the scorer measures the points that agree within 3 pixels and their residual. It also measures the
correlation of fine detail and the share of coin patches whose detail agrees, with the SSIM distance of Labedan et
al. (2025). XFeat correspondences (Potje et al. 2024) add a second set of point features when torch is installed.

Duplicates are two photographs of one coin, and the scorer gives them extra features of their own. Toning shows in
the lowest frequencies and micro-texture in the highest, and the two flan outlines overlap.

## Networks

The aligned-pair networks give a second opinion on each pair when a study runs with `--net`. Coin B is warped into the
frame of coin A, and both are cropped to the inner disc of A at 192 pixels, with every pixel outside the disc of both
coins set to zero. A residual network of 5.2 million weights takes the two images and that mask as channels and gives a
logit for the same die. Every alignment the scorer tests is scored, and the link model uses the logit at the chosen
alignment and the highest over all alignments (hmax), each the mean of two networks.

## Probabilities

A logistic model turns the features into a link probability, recalibrated by isotonic regression on out-of-fold
scores. The folds keep whole types or sets together, and the probabilities of a test group come out of an isotonic map
fitted on the other folds.

Each link model is a JSON file with the logistic weights and the knots of the isotonic map. Loading one runs no code,
and its probabilities do not depend on the installed scikit-learn.

## Dies

Dies are formed by agglomerative clustering on `1 - p`, at the setting each link model recommends.
Reviewer decisions and known labels bind. A rejected pair ends in two dies, since its cluster is split along the
weakest link, and a confirmed pair merges the two dies it joins. Coins marked unreadable leave the dies and the
counts.

The review asks die-level questions in the order of the chance that the answer changes the result. One kind asks
whether two dies are one, using their best-matching coins. The other asks whether the weakest link inside a die
belongs there.

## Placement

The Place tab puts the coins into dies one at a time. For each coin the dies found so far are ranked, and the
reviewer answers for each in that order until the answer is yes. When the stop score of the next die falls below
0.5, the coin starts a new die. The first question is always asked.

A set of up to 250 sides of one type and side has every pair scored. Its rank and stop scores are the link
probability averaged with the mean of its three best paths through a third coin, `min(p_ik, p_kj)`, so a candidate
die-mate is also judged by the coins both resemble.

A larger set is a whole coinage, and a coarse screen of every pair on 64-pixel band-pass images over rotation and scale
first gives each coin its 80 best partners. Only those pairs get the full scorer, and four additions recover most of the
die-mates the shortlist misses.

* Completion raises every pair's rank score to its best path through one third coin, with ranks in tiers so that
  scored and completed pairs come before the rest, which follow the coarse screen.
* The die embedding picks each side'"'"'s 20 nearest unscored sides for the full scorer with its networks.
* An isotonic fit on the scored pairs puts the picks' network and embedding values on the scale of the link
  probabilities without labels.
* A die's rank score adds the coin's mean embedding cosine to the die's members to the score of its best member.
  Dies still equal are ordered by that mean, then by age.

When the reviewer places a coin's obverse before its reverse, the reverse dies already placed with that obverse die
come first in the reverse ranking. Each part keeps its rank order, and a coin whose obverse is not yet placed gets
the plain ranking.

## Embedding

The die embedding gives one vector per coin side, close for sides of the same die. DINOv2 ViT-S/14 with registers
takes the inner disc at 448 pixels, standardised inside the disc. Its class token and mean patch token are projected
to 256 numbers of unit length, and the vector is the mean over the four quarter turns. The weights were fine-tuned
with a supervised contrastive loss on die-labelled sides.

## Estimates

The original number of dies follows Esty'"'"'s 2011 geometric model, `D = nd / (n - d)` for n coins on d dies. The
interval comes out of a simulation of the same model and covers which coins happen to survive. The doubtful links
stay outside it until the review settles them. The file estimates.csv also gives an interval with the doubtful links
resolved at random by their probabilities (the Dlink columns). Those draws ignore transitivity, and with many doubtful
links they merge whole dies, so the report leaves them out.

## Sides

Coins on one reverse die usually share an obverse die, as two sides of one striking. In the Roman Republican Die
Project 62 % to 75 % of such coin pairs do, against 1 % of all coin pairs of an issue. An optional two-sided model
(`--joint-model`), a logistic regression per side on the logits of both sides and their product, combines a coin
pair'"'"'s two probabilities.

## Disagreement

After alignment the coin is cut into a grid of 16 by 16 windows, and windows with fine detail on both coins are
correlated. The second-lowest window correlation, the share of windows below 0.1 and the largest connected group of
such windows describe a compact disagreement inside an otherwise agreeing pair. A control mark or a recut letter
shows this way, and the review page draws the group's box.

## Readability

A readability model scores each image on image measures alone, trained on studies with known dies. The measures are
detail energy and noise share. Sharpness and contrast count too. Keypoints and resolution count as well.

## States

The coins of a die are aligned onto one reference to order its states by damage. Relief that stands out against the
other coins counts as damage when it connects and recurs. Coins are ordered by damage, and the order is accepted only if
it is more nested than matrices with the same margins (curveball null).
