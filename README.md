# diestudy

Computer-assisted die studies for hand-struck coins. Give it photographs of the coins of an issue; it proposes which
coins share an obverse or reverse die, asks you about the doubtful links one die at a time, and estimates how many
dies the issue used, with intervals that include the doubt about individual links. It runs on your own computer and
sends nothing anywhere.

Built for numismatists: every link can be checked on screen, every answer you give overrides the model, and the
results come out as a die table, die plates, a die-link chart, an Excel workbook and Nomisma linked data.

## Use

    diestudy study my_photos/ my_study/

reads the folder (one subfolder per type; file names ending in `_obv` or `_rev`, or photographs showing both sides),
scores every pair of coins of a type and side, writes the report and opens the review in your browser. The
[tutorial](docs/TUTORIAL.md) walks through a first study.

## Install

    python -m venv dies
    dies/bin/pip install "diestudy[deep]"
    dies/bin/diestudy weights fetch

The `[deep]` part installs PyTorch and timm for the XFeat matcher (bundled), which clearly improves the link
probabilities, and for the die embedding and the aligned-pair networks (`--net`). `diestudy weights fetch` downloads
their trained weights (131 MB) and checks each against its checksum; diestudy/models/MODEL_CARD.md says what they
learned from. Without them the tool still works. From a copy of this repository: `pip install -e ".[deep]"`.

## Review

Each question is about dies: are these two dies one, or is this die really one? The page shows every coin of both
dies, then the two coins in question aligned, with an overlay slider, flicker and a difference view in which a red
box marks the area of strongest disagreement. Keys: S same die, D different, U unsure, X or Y coin unreadable, Z undo.
The dies re-form after every answer, and the answers are saved as you go. Stop at any time and come back with
`diestudy review my_study/`; rebuild the results with `diestudy run my_study/manifest.csv my_study/ --decisions
my_study/decisions.json`. Several reviewers can merge their answers with `diestudy merge-decisions`.

The Place view is the review the study measured: each coin in turn, with the dies found so far ranked for it. You
answer same die or not down the list until the coin is placed, or the view says no likely die is left and you start
a new one. A candidate die is ranked by how closely the coin matches its coins and by the coins both resemble; above
250 coins of a type and side, with `--net`, the die embedding also brings forward coins the coarse screen missed.
Answers are saved as decisions like the others.

## Archive

`diestudy identify ARCHIVE.csv NEW.csv OUT/` matches new coins to the known dies of a labelled archive, such as
Schaefer's archive in the RRDP. ARCHIVE.csv gives each coin's image and die with its side and type; NEW.csv gives
the same without the die. Each new coin is compared with the archive's coins of its type and side, and identify.csv
ranks the known dies by their best-matching coin. A coin whose best die has p below 0.5 is reported as a new die. The
page in OUT/review shows each new coin aligned to the best coin of each proposed die, for a numismatist to confirm.

## Outputs

| file | content |
|---|---|
| report.html | dies and Esty estimates with intervals, how far to trust them, image quality, links to the rest |
| plates.html | every die with its coins side by side, weakest links marked, ready to print |
| chart_TYPE.svg | obverse-reverse die-link chart |
| study.xlsx | dies, die list, estimates, image quality and doubtful pairs in one workbook |
| dies.csv | coin, side, die, the weakest link inside its die |
| estimates.csv | coins, dies seen, singletons, coverage, Esty 2011 estimate, intervals, coinage size range |
| nomisma.ttl | die links in the Nomisma model used by the Roman Republican Die Project |
| conflicts.csv | three-way contradictions (a links b, b links c, a and c far apart): duplicates, bad photos or mislabels |
| pairs.csv, quality.csv | every scored pair with its features and probability; image quality per photograph |

## Method

1. Finds the coin, crops it to a fixed size, flattens the background and equalises contrast. Catalogue plates and
   photocopies (`--prints`) are taken as cut out, with printing dots smoothed away.
2. Aligns each pair of coins of a type and side: RootSIFT and XFeat correspondences, and a rotation, scale and shift
   search on a band-pass image that keeps the design and drops wear; each alignment is tested by point matching.
3. Measures the agreement of fine detail on the aligned pair and turns it into a link probability with a model fitted
   on labelled die studies and checked on issues it never saw. Pairs of two photographs use a model fitted on museum
   photographs; pairs with a plate or photocopy use one fitted on archive plates.
4. Groups the coins into dies and applies your decisions: a confirmed link merges two dies, a rejected one keeps them
   apart, an unreadable coin leaves the count.
5. Estimates the original number of dies with Esty's 2011 formula, D = n d / (n - d), and an interval under his
   geometric model widened by resampling the doubtful links.

Whole coinages (more than 250 specimens of one type and side) are first screened by a coarse alignment of every pair
on 64-pixel images; each coin keeps its 80 best candidates for full scoring.

## Results

All numbers come from issues the models never saw, each against a bar written down before the run. Decisions are the
questions an expert answers in the Place view to put every coin into its die.

| test | result |
|---|---|
| Schaefer's archive, 62,910 coin sides, every pair within a type | true die-mates ranked above false pairs 98.9 % (obverse) and 97.7 % (reverse) of the time |
| Expert decisions to sort the archive's 492 fully scored groups (19,084 sides) | 318,871 in Mayer's manual sweep (each coin against every die found so far), 35,834 with the first guided review, 22,689 with the ranked review |
| Whole coinages: 50 of the archive's 58 groups above 250 sides (37,588 sides; the other 8 served development) | 436,305 decisions on pass 1's 80-candidate shortlist alone, 80,134 with the whole-coinage ranking: completion, embedding picks and tie order (82 % fewer) |
| Greek silver, Corpus Nummorum, 30 groups on mints the model never saw | 62,390 decisions with plain image matching, 36,734 with ours (41 % fewer) |
| Greek bronze, Corpus Nummorum, 39 groups, no bronze labels in training | 7,443 decisions with plain image matching, 4,604 with ours (38 % fewer) |
| 8,230 museum photographs placed into Schaefer's dies | right die first for 89 %; 98 % right when the tool is confident |
| Celtic staters of the Riedones, no Celtic labels | die groups agree with the expert's at 0.98, 0.99 and 0.92 (Fowlkes-Mallows) |
| Cestianus denarii, RRC 409/2, 712 coins | 707 coins land in machine dies led by their own expert die |

The earlier figures below come from the first release (November 2026, before the archive network).

- Juillac (ACCADIL, museum photographs of Roman reverses): matches or beats the published scores on all eight sets.
- Roman Republican Die Project, photocopied archive plates: on 40 issues used once for testing, pairs ranked at ROC
  AUC 0.92 (obverse) and 0.90 (reverse). Adding XFeat raised it to 0.95 and 0.93 on development issues. The opt-in
  aligned-pair network (`--net`) ranked 34 untouched groups at 0.96 on each side. The released networks were
  retrained on the whole archive (diestudy/models/MODEL_CARD.md).
- Review: in simulation, 100 answers per issue of 50 coins brought die grouping to 0.98 (BCubed F1). Checking every
  pair of those coins by eye means 1,225 comparisons.
- Unreviewed die counts are a first draft: on the test issues the median Esty error was 29% (obverse), because a few
  missed links split dies and the formula magnifies that.
- Whole coinages: the coarse screen of all 3.5 million pairs of a 2,661-coin issue took less than 40 minutes on a
  16-core server and kept a true die-mate for 97% of coins.

## Limits

- The shipped models were fitted on Roman coins: photocopied plates of the RRDP and museum photographs of the Juillac
  set. On other material, give the dies of some coins in a `die` column: with 20 labelled pairs or more the tool fits
  a model on your own coins and checks it on held-out types.
- Two photographs of one coin (a resale) look like a die link; the review shows them for a decision.
- Coins struck per die are not known for most coinages; coinage size is reported for a range you choose.

## Release

Apache License 2.0 (LICENSE). The trained weights are released with the code: the die embedding and the
aligned-pair networks learned from the RRDP archive's photocopies, which the ANS licenses for research use without
redistribution, and a Greek link model fitted on features of Corpus Nummorum pairs, whose images carry per-image
rights. No image is distributed. diestudy/models/MODEL_CARD.md lists every model, what it learned from, how it was
checked and the terms of its training images.

## Thanks

Emanuel Mayer and Frédérique Duyrat of DIEGEST, Ashmolean Museum, University of Oxford, for guidance on how die-study
tools should be measured. Prof. Eurydice Georganteli, HAA 174, Harvard.

## Credits

XFeat (Potje et al., CVPR 2024) is bundled under the Apache License 2.0 (diestudy/xfeat/LICENSE). The test data are
the Roman Republican Die Project of the American Numismatic Society, read through Nomisma, and the Juillac set of the
ACCADIL project (Labedan et al. 2025).
