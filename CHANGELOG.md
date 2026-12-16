# Changelog

## 0.4.1 (2026-12-16)

With 0.4.1 a whole study runs in the browser, and the practitioner types no command after the one-line install.

* `diestudy` alone opens a start page. It lists folders with their images, shows what a folder holds and which files
  it will leave out before anything runs, runs the study with its progress, opens the review, and lists earlier
  studies to open again.
* One line installs diestudy with its networks and puts a Die study icon on the desktop (install.sh for Mac and
  Linux, install.ps1 for Windows).
* The review opens the report, the plates, the workbook and the study folder. Update the report runs the study again
  with the answers given until then, and typing `diestudy study FOLDER` a second time also uses them.
* The trained networks download by themselves the first time a study uses them.
* A study is named after its folder unless `--study` names it.
* Each question in the review says in a sentence what it asks and why, and whether a red box marks the greatest
  difference between the two coins.
* Try made-up coins on the start page makes a small study of two types with an answer key, to see the whole path
  before using one's own photographs.
* `--ranking top3_diffused` ranks the dies of sets of 250 sides or fewer through chains of links and places the two
  sides of each coin in turn in the Place tab. The default ranking is unchanged.

A test on Byzantine coin catalogues found the first two faults below, the work on the start page the next two, and a full review of
the code after the 0.4.0 release the rest.

* `--prints` was ignored when the study was given a manifest CSV. Plates and photocopies listed in a manifest were
  then prepared as photographs. It now applies to every row without a profile, and `diestudy run` takes it too.
* Two coins whose photographs are the same file stopped the study at the clustering. The photograph is now compared
  once, and the summary names the coins.
* A rerun started in another folder could not find images named by relative paths. The manifest now holds full paths.
* `--jobs` counted every core of the machine, not the cores the process may use.
* The Place tab lost coins in two cases. A coin marked unreadable and restored with Undo left the review, and a placed
  coin marked unreadable later cut short the placement restored when the review was opened again.
* A study stopped with an error before writing any result when a type or side had a single coin.
* A shortcut pressed twice before the first answer was saved sent the answer twice. In the Place tab the second press
  placed the next coin as well. The page now waits for each answer, and the server refuses to place any coin but the
  one on screen.
* Keyboard shortcuts ignore keys pressed with a modifier such as Cmd or Ctrl, and Cmd+S no longer answers Same die.
* `diestudy study` on a folder without photographs reports that it found none and leaves no empty output folder.
  `--threshold` and `--coins-per-die` check their values, and `diestudy review` on a folder that is not a study says
  what to give it.
* The summary at the end of a run names each image that failed to open.

## 0.4.0 (2026-12-16)

* The whole-coinage ranking of the Place tab adds the coin's mean embedding similarity to each die's score. On the 50
  whole coinages of the archive this cut the decisions of a full sort to 72,902, against 80,134 before.
* A reverse ranking now shows first the dies already placed with the coin's obverse die, once the obverse is placed.
  On the same coinages this took the decisions to 63,627. On Corpus Nummorum silver it needed 0.8454 times the
  decisions without it, short of the target of 0.7929 set before that test.
* The review page and the report have a new design. So do the plates and the die-link charts, and the package includes
  the IBM Plex type they use.
* `diestudy study PHOTOS` needs no output folder and writes to PHOTOS_study. `diestudy review` opens the browser,
  finds the run's own cache and takes a free port when 8765 is busy.
* Errors print one plain sentence with the remedy, in place of a Python traceback.
* `--model greek` and `--model archive` select the link models of the package by name and turn on the networks.
* The plates show each coin's best link to the other coins of its die, and outline it in red below 0.7. They
  showed its weakest link before, which flagged sound coins of large dies. dies.csv gains the column p_best.
* The report and the coinage range use the Esty interval of the dies found. The interval with the doubtful links
  resolved at random merged whole dies when many links were in doubt, and stays in estimates.csv for reference.
* One guide (docs/GUIDE.md) replaces the tutorial, and one model card replaces the three model READMEs.

## 0.3.0 (2026-12-15)

* The review has a Place tab. It takes each coin in turn and ranks the dies found so far, until you place the coin
  or start a new die. The ranking is the one measured on test die studies (diestudy.ranking), and the answers are
  saved as ordinary decisions.
* Up to 250 sides every pair is scored, and a candidate die-mate is also judged by the coins both resemble. Above 250
  sides the die embedding adds each side's 20 nearest unscored sides, whose values go on the scale of the link
  probabilities without labels.
* The die embedding (89 MB) and the two archive networks (21 MB each) are release files. `diestudy weights fetch`
  downloads them and checks each against its checksum in the package.
* `diestudy run --net` scores every pair with the archive networks and their link model, photographs included.
* Link models are plain JSON in the format `diestudy-link-model/1`. They contain no pickle, and their probabilities
  do not depend on the installed scikit-learn.
* A Greek link model fitted on Corpus Nummorum pairs comes with the archive model, and `--model` selects it.
* The extra `[deep]` installs torch and timm for the embedding, and `[xfeat]` still installs torch alone.

## 0.2.0

Versions 0.2.0 and earlier were private previews in November and December 2026.
