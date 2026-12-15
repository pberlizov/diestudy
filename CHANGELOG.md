# Changelog

## 0.3.0 (2026-12-15)

- **Measured review.** `diestudy review` has a Place view: each coin in turn, with the dies found so far in rank
  order, until you place it or start a new die. The ranking is the one measured on held-out die studies
  (diestudy.ranking). Up to 250 sides, every pair is scored and a candidate die-mate is also judged by the coins
  both resemble (top3). Above 250 sides, the die embedding adds each side's 20 nearest unlisted sides, and their
  scores are put on the link probabilities' scale without labels, and dies tied on score are ordered by the coin's
  mean embedding similarity to their coins. Answers are saved as ordinary decisions.
- **Trained weights released.** The die embedding (89 MB) and the two archive networks (21 MB each) are downloaded
  with `diestudy weights fetch` and checked against checksums in the package. What they learned from, and the
  terms of those images, are in diestudy/models/MODEL_CARD.md.
- `diestudy run --net` scores every pair with the archive networks and their link model, photographs included, as
  the research scored Nero's and Corpus Nummorum's coins.
- Link models are plain JSON (format `diestudy-link-model/1`): no pickle, and scoring does not depend on the
  installed scikit-learn.
- A Greek link model (Corpus Nummorum pairs) ships beside the archive one: `--model` to use it.
- New extra `[deep]` (torch and timm) for the embedding; `[xfeat]` still installs torch alone.

## 0.2.0 and earlier

Private previews (November and December 2026).
