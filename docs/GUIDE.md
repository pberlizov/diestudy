# Guide

This guide takes a folder of coin photographs to a finished die study in four steps. The [README](../README.md) shows
how to install diestudy before the first step.

## Photographs

Put all the photographs of the study in one folder on your computer. With more than one coin type, give each type a
subfolder named after it.

```
Maroneia/
    distaters/
        ANS_1944.100.24_obv.jpg
        ANS_1944.100.24_rev.jpg
        CNG_e512_lot_201.jpg
    tetrobols/
        ...
```

End each file name with the side of the coin, as in `ANS_1944.100.24_obv.jpg`. The rest of the name becomes the
name of the coin in the results. Each run of spaces or punctuation in it becomes one underscore. The files
`lot 12 - obv` and `lot_12_rev` thus make one coin, named `lot_12`.

| side | endings |
|---|---|
| obverse | `obv` `obverse` `o` `a` `av` `avers` `vs` `recto` `d` `droit` |
| reverse | `rev` `reverse` `r` `b` `rv` `rs` `revers` `verso` |

A photograph with both sides of a coin next to each other needs no ending, since sale catalogues print coins this
way. The tool cuts it in two and takes the left coin as the obverse. Add `--reverse-first` when your source prints the
reverse on the left.

Scans of catalogue plates and photocopies need the option `--prints` on every command. With it the tool takes each
image as the coin and smooths away the printing dots.

## Study

Open Terminal on a Mac or PowerShell on Windows, and type `diestudy study` with the name of your folder.

```
diestudy study Maroneia
```

The tool first lists the coins and sides it found, and any file it left out with the reason. It then prepares each
image and compares every pair of coins of a type and side. The results go to a new folder named `Maroneia_study`,
and the review opens in your browser when the comparisons finish.

Add `--net` for the trained networks, which find more die links on worn coins and photocopies at the cost of a
longer run. The networks need `diestudy weights fetch` once after the install.

For Greek coins, `--model greek` selects the link model fitted on Greek silver of Corpus Nummorum. It turns on the
networks by itself. On mints outside its training it needed 41 % fewer decisions than plain image matching.

## Review

The review page has three tabs for your answers, and each answer is saved at once to `decisions.json` in the study
folder. The dies re-form after every answer.

![Questions tab](img/review.png)

The Questions tab asks one question at a time, in the order that saves you the most work. A question asks whether
two dies are in fact one, or whether a die joins coins of two dies. The coins of both dies run along the top, and the
two coins in question appear below, aligned on each other.

| view | shows |
|---|---|
| A | coin A as photographed |
| B aligned | coin B turned and scaled onto coin A |
| Overlay | the two coins blended, with a slider; press F to flicker between them |
| Difference | agreeing detail in dark, with a red box on the area of largest disagreement |

| key | answer |
|---|---|
| S | same die |
| D | different dies |
| U | unsure |
| X | coin A is unreadable and leaves the counts |
| Y | coin B is unreadable and leaves the counts |
| Z | undo the last answer |

The Dies tab lists every die of a type and side with its coins. Click any two coins to compare them and record a
decision, including pairs the tool did not ask for.

![Place tab](img/place.png)

The Place tab takes the coins one at a time and ranks the dies found so far for each coin. Answer same die or
different down the list until the coin finds its die. When the page says the remaining dies are unlikely matches,
start a new die. Place the obverses of a type before its reverses, and the reverse ranking shows first the dies
already seen with each coin's obverse die. The figures in the README count the decisions this tab asks for.

You can stop at any time and come back later with every answer kept. Close the browser tab and press Ctrl+C in the
terminal window to stop, and type `diestudy review Maroneia_study` to open the review again.

Several people can review the same study, each in their own copy of the study folder. This command combines their
decisions and lists each pair they disagree on, which stays open for another look.

```
diestudy merge-decisions merged.json anna/decisions.json ben/decisions.json
```

## Results

The report and the other files keep the dies of the first run until you run the study again with your decisions.
The second run reuses the comparisons of the first and finishes in a fraction of the time.

```
diestudy run Maroneia_study/manifest.csv Maroneia_study --decisions Maroneia_study/decisions.json
```

Dies are numbered per type and side in the usual way of die studies. O1 is the obverse die with the most coins, and R1
the reverse die with the most coins.

![Report](img/report.png)

| file | contents |
|---|---|
| report.html | the die counts and estimates with their intervals, and how far to trust them |
| plates.html | every die with its coins side by side, ready to print |
| chart_TYPE.svg | the die-link chart of each type, for a publication |
| study.xlsx | the whole study in one Excel workbook |
| dies.csv | the die of each coin side with its best link inside the die (p_best) |
| estimates.csv | the die counts and estimates per type and side |
| nomisma.ttl | the die links as Nomisma linked data, the model of the Roman Republican Die Project |
| conflicts.csv | contradictions in which coin A links to B and B to C while A and C look unrelated |
| pairs.csv | every compared pair with its link probability |
| quality.csv | an image quality score for each photograph |

A contradiction in conflicts.csv often points to a wrong label or a poor photograph, and sometimes to two photographs of
one coin. Give `--uri-base` the web address of your published dies, so nomisma.ttl names them correctly.

## Labels

If you already know the dies of some coins, add a `die` column to `manifest.csv` in the study folder and run the
study again with `diestudy run`. With 20 labelled pairs or more, the tool fits a link model on your own coins and
checks it on the types it leaves out. Known dies then bind like reviewer decisions.

Type `diestudy init Maroneia` to write the manifest of the folder without running the study itself. The manifest
gives the coin and side of each image, and you can edit it in Excel before the first run.

## Archive

The command `diestudy identify ARCHIVE.csv NEW.csv OUT` matches new coins to the dies of a labelled archive, such as
Schaefer's archive in the Roman Republican Die Project. ARCHIVE.csv is a manifest with the die of every coin filled in.
NEW.csv is a manifest of the new coins without a die column.

Each new coin is compared with the archive coins of its type and side, and `identify.csv` ranks the known dies by
their best-matching coin. A coin whose best die scores below 0.5 is reported as a new die. The page in `OUT/review`
shows each new coin aligned to the best coin of each proposed die, for a numismatist to confirm.

## Estimates

The report estimates the original number of dies with Esty's 2011 formula `D = nd / (n - d)` for n coins on d dies.
Its interval comes out of a simulation of the same model and covers which coins happen to survive, and the doubtful
links stay outside it until you review them. The command
`diestudy estimate dies.csv` gives the same estimates for any table of coins and dies.

The number of coins struck by one die is unknown for most coinages. The report gives the size of the coinage for 10,000
to 30,000 coins per die, and `--coins-per-die 5000,20000` sets another range.

## Problems

| problem | remedy |
|---|---|
| `diestudy: command not found` | close the terminal window and open a new one after the install |
| a file is left out | check that its name ends with a side, as in the table at the top of this guide |
| the networks are missing | type `diestudy weights fetch`, then `diestudy weights` to check each file |
| the computer is busy during a run | add `--jobs 2` to leave the other processor cores free |
| a dark or blurred photograph | mark the coin unreadable in the review, and it leaves the counts |
