# Your first die study with diestudy

This walks through a die study of your own coins: photographs in, dies, die-link chart and die-count estimates out,
with you deciding every doubtful link. It needs Python 3.10 or later and runs on a laptop; nothing leaves your
computer.

## Install

    python -m venv dies
    dies/bin/pip install "diestudy[deep]"         # on Windows: dies\Scripts\pip install "diestudy[deep]"
    dies/bin/diestudy weights fetch               # the trained networks and die embedding, 131 MB

The `[deep]` part adds PyTorch for the XFeat matcher, which makes the link probabilities clearly better on worn coins
and photocopies, and for the networks of `--net`; without it everything still works.

## Try it on synthetic coins

    dies/bin/diestudy synth demo --types 2 --label-share 0.5
    dies/bin/diestudy study demo/manifest.csv demo/out

Half the synthetic coins come with their die, as in a study begun by hand: the tool fits its link model on them and
groups the other half (on this demo, all 46 coins land in their true dies). A browser page then opens with the review.
With `--label-share 0` the tool has to rely on its shipped models alone, which were fitted on real photographs and
split these synthetic dies too finely: the same thing to expect when your photographs look unlike ours, and the
reason to give the dies of a few coins you already know.

## Your photographs

Put the photographs in one folder, one subfolder per type if the study covers several types, and end each file
name with the side:

    Athens_tetradrachms/
        BM_1897.1/  ...                       (subfolders are types)
        ANS_1944.100.24_obv.jpg
        ANS_1944.100.24_rev.jpg
        CNG_e512_lot_201.jpg                  (both sides in one photograph: split automatically)

Accepted side endings: obv, obverse, o, a, av, vs, recto for the obverse; rev, reverse, r, b, rv, rs, verso for the
reverse. A photograph showing both sides next to each other needs no ending; the tool splits it between the coins,
obverse on the left (use `--reverse-first` if your source prints the reverse first).

    dies/bin/diestudy study Athens_tetradrachms/ athens_out

For catalogue plates, scans of printed plates or photocopies add `--prints`: the crop is then taken as the coin and
printing dots are smoothed away.

The command reports what it read (coins, sides, types) and lists any file it left out with the reason. Fix the names
and run it again; images already prepared are not prepared twice.

## Reviewing

The review page asks about dies, one question at a time:

- "possible merge of two dies": the two dies' best-matching coins are shown aligned. Same die (S) merges the two
  dies; Different (D) keeps them apart for good.
- "weakest link inside a die": the least certain link holding a die together. Different (D) splits the die there.

Each question shows every coin of both dies, then the two coins in question aligned onto each other: drag the
overlay slider, press F to flicker, and read the difference view, where agreeing detail is dark and a red box marks
the area that disagrees most. U records "unsure", X or Y marks coin A or B as unreadable (left out of the counts),
Z undoes. Answers are saved after each one in `athens_out/decisions.json`; you can stop and come back with

    dies/bin/diestudy review athens_out

The questions come in the order that saves you the most work. In tests on 50-coin issues, 100 answers brought die
grouping to 0.98 (BCubed F1); checking every pair by eye means 1,225 comparisons.

The Dies tab shows every die of a type and side with its coins. Click any two coins to see them aligned and decide
on them, whether the tool asked about them or not: this is the place to apply what you already know about your coins.

When you have answered what you want to answer, rebuild the results with your decisions:

    dies/bin/diestudy run athens_out/manifest.csv athens_out --decisions athens_out/decisions.json

Several people can review the same study and merge their answers: `diestudy merge-decisions merged.json a.json b.json`
(disagreements are listed and left open).

## What you get

Dies are numbered per type as die studies number them: O1 is the obverse die with most coins, R1 the reverse die
with most coins.

| file | content |
|---|---|
| report.html | dies and Esty estimates with intervals, image quality, links to everything below |
| plates.html | every die with its coins side by side, ready to print |
| chart_TYPE.svg | obverse-reverse die-link chart |
| study.xlsx | dies, die list, estimates, image quality and doubtful pairs in one workbook |
| dies.csv | coin, side, die, the weakest link inside its die |
| nomisma.ttl | the die links as Nomisma linked data, the model of the Roman Republican Die Project (give `--uri-base` the web address where you will publish the dies) |
| conflicts.csv | three-way contradictions (a links b, b links c, a and c far apart): often a duplicate or a bad photo |

## How far to trust it

The link probabilities are calibrated: of the pairs scored 0.8, about eight in ten share a die. Unreviewed die
counts are only a first draft. On photocopied archive plates of issues the model never saw, pair ranking reached ROC
AUC 0.92, but the median error of the Esty die count was 29%, because a few missed links split dies and Esty's
formula magnifies that. The review is what makes the counts publishable; the report says how many doubtful links
remain.

## When your photographs differ from ours

The shipped models were fitted on photocopied plates of the Roman Republican Die Project and on museum photographs of
Roman coins (Juillac). If you already know the dies of some coins, put them in a `die` column of the manifest: with
20 or more labelled pairs the tool fits a model on your own material and checks it on held-out types.
