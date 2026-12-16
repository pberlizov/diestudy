# diestudy

![The review page of diestudy, asking whether two distaters of Maroneia share an obverse die](https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.0/docs/img/review.png)

diestudy finds the dies of hand-struck coins in a folder of photographs, on your own computer. It groups the coins
struck by the same obverse or reverse die and puts each doubtful link to you as a question. Then it estimates how many
dies struck the issue, and it counts the links still in doubt. Every answer you give overrides the
model, and no photograph leaves your computer.

## Install

Installing diestudy takes three commands in a terminal window, which is Terminal on a Mac and PowerShell on Windows.
First install uv, a small program that installs Python tools.

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On a Windows computer, type the following command in PowerShell to install uv.

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close the terminal window and open a new one before you type the next two commands.

```
uv tool install --python 3.12 "diestudy[deep] @ https://github.com/pberlizov/diestudy/releases/download/v0.4.0/diestudy-0.4.0-py3-none-any.whl"
diestudy weights fetch
```

The first of these commands installs diestudy with PyTorch, and the second downloads the trained networks (131 MB)
and checks each file against its checksum.

## Start

Put the photographs in one folder and end each file name with the side of the coin, as in `BM_1897.1_obv.jpg`. A
photograph with both sides of a coin needs no ending. Then type `diestudy study` with the name
of the folder.

```
diestudy study Maroneia
```

The tool compares every pair of coins of a type and side. When it finishes, the review opens in your browser and the
report waits in the new folder `Maroneia_study`. The [guide](https://github.com/pberlizov/diestudy/blob/v0.4.0/docs/GUIDE.md) covers each step of a first study, with
the options for catalogue plates and photocopies.

## Review

![The Place tab, ranking the dies found so far for one coin](https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.0/docs/img/place.png)

Each question in the review shows two coins aligned on each other. An overlay slider and a difference view help to
compare them. You answer S for the same die or D for different dies, and the dies re-form after every answer. The Place
tab takes the coins one at a time and ranks the dies found so far for each coin. The figures below count the
decisions this tab asks for.

## Results

![The report of a study of 139 distaters of Maroneia, which gives its die counts above the chart of its die links](https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.0/docs/img/report.png)

Each study writes a report with the die counts and their estimates, and die plates ready to print. The die-link chart
of each type is a vector file for a publication, and an Excel workbook keeps the whole study in one place.

![The die plates of the same study, which set the coins of each die side by side in one row](https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.0/docs/img/plates.png)

## Accuracy

Each figure counts coins the models did not see in training, against a bar written down before the run. A decision is
one question an expert answers in the Place tab to put a coin into its die.

| test | result |
|---|---|
| Schaefer's archive of Roman Republican dies (62,910 coin sides) | a true die-mate outranks a pair of different dies 98.9 % of the time on obverses and 97.7 % on reverses |
| decisions to sort 492 groups of the archive (19,084 sides) | 22,689 with the ranked review, against 318,871 for a manual sweep that compares each coin with every die found so far |
| decisions to sort 50 whole coinages of the archive above 250 sides each (37,588 sides) | 63,627 with the whole-coinage ranking, against 436,305 with the first shortlist alone (85 % fewer) |
| Greek silver of Corpus Nummorum, 30 groups of mints the model did not see | 36,734 decisions, against 62,390 with plain image matching (41 % fewer) |
| Greek bronze of Corpus Nummorum, 39 groups with no bronze in training | 4,604 decisions, against 7,443 with plain image matching (38 % fewer) |
| 8,230 museum photographs matched to the dies of Schaefer's archive | the right die first for 89 % of photographs, and 98 % right when the tool is confident |
| Celtic staters of the Riedones, with no Celtic coins in training | die groups agree with the expert's at 0.98, 0.99 and 0.92 (Fowlkes-Mallows) |
| Cestianus denarii, RRC 409/2 (712 coins) | 707 coins land in a machine die led by their own expert die |
| Juillac hoard (ACCADIL), 8 sets of Roman reverses | equal to the published scores or better on all 8 sets |
| simulated review of test groups of the Roman Republican Die Project | 100 answers per group bring the die groups to 0.98 agreement with the expert's (BCubed F1) |

Version 0.4.0 adds two steps to the whole-coinage ranking, each measured on the 50 coinages before its adoption. A
die's score now includes the mean similarity of the coin to its members, which took 80,134 decisions to 72,902.
The reverse ranking then shows first the dies already seen with the coin's obverse die, which took them to 63,627.

## Limits

* The networks learned Roman Republican denarii in photocopies, and the photo link models learned Roman reverses
  in museum photographs.
* On other material, give the dies of some coins in a `die` column of the manifest. With 20 labelled pairs or more,
  the tool fits a link model on your own coins and checks it on types it leaves out.
* Two photographs of one coin look like a die link, and the review asks you to decide on them.
* The output of one die is unknown for most coinages, so the report gives the size of the coinage for a range of
  outputs you choose.

## Licence

diestudy and its trained weights are free to use with the Apache License 2.0. The [model
card](https://github.com/pberlizov/diestudy/blob/v0.4.0/diestudy/models/MODEL_CARD.md) lists what each model learned and the terms of its training images. The package
itself contains no coin photographs. The [method](https://github.com/pberlizov/diestudy/blob/v0.4.0/docs/METHOD.md) describes each step in detail for a technical
reader.

## Credits

Emanuel Mayer and Frédérique Duyrat of DIEGEST at the Ashmolean Museum in Oxford guided the way die-study tools are
measured here. The work began in Prof. Eurydice Georganteli's course HAA 174 at Harvard.

XFeat (Potje et al., CVPR 2024) is part of the package with its own Apache License 2.0, and the review page uses IBM
Plex with its SIL Open Font License. The tests use the Roman Republican Die Project of the American Numismatic Society
through Nomisma, with the Juillac set of the ACCADIL project (Labedan et al. 2025) and Corpus Nummorum.

The screenshots show photographs of distaters of Maroneia published by Corpus Nummorum. Their photographers and the
collections that own the coins are named in [the image credits](https://github.com/pberlizov/diestudy/blob/v0.4.0/docs/img/CREDITS.md).

Cite diestudy with the file CITATION.cff, which GitHub turns into a reference with the button Cite this repository.
