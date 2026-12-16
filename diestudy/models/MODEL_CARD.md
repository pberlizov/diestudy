# Model card

This card lists every trained model of diestudy with its training data and its checks. The last section gives the
terms of the images each model learned on.

## Models

| model | file | size | use |
|---|---|---|---|
| die embedding | embed/embed_rrdp.pt | 89 MB | nearest sides in sets above 250 sides |
| aligned-pair networks | net/archive_f0s0.pt and net/archive_f0s1.pt | 21 MB each | logit and hmax of each pair with `--net` |
| archive link model | net/link_archive_net.json | 11 kB | link probability of each pair with `--net` |
| Greek link model | net/link_greek_net.json | 11 kB | link probability for Greek collections with `--model` |
| print link models | link_print.json and link_print_xfeat.json | 9 kB | plates and photocopies without `--net` |
| photo link models | link_photo.json and link_photo_xfeat.json | 3 kB | photographs without `--net` |
| XFeat | xfeat/xfeat.pt | 6 MB | local features of each image |

The package includes the link models and XFeat, which are small enough for the Python wheel. The embedding and the
networks are release files on GitHub, and `diestudy weights fetch` downloads them to the weights folder. That folder is
`~/.cache/diestudy/VERSION` unless `DIESTUDY_WEIGHTS` names another. Each file is checked against the sha256 in
embed/embed.json or net/nets.json before it loads, and a file that differs is refused. `DIESTUDY_NET_DIR` names
another folder of networks with their own nets.json and link model.

## Training

The die embedding starts with DINOv2 ViT-S/14 with registers (Meta, Apache-2.0) and was fine-tuned for 6,000 steps
with a supervised contrastive loss. It learned on die-labelled photocopies of folds 1 to 4 of Schaefer'"'"'s archive in the
Roman Republican Die Project (RRDP).

The aligned-pair networks are two seeds of one residual network of 5.2 million weights. Both learned on the alignment
crops of photocopy pairs of the same folds.

The archive link model learned on 500,000 of the 3,200,596 pairs of folds 1 to 4, with its folds grouped by issue. It
uses the 16 features of the scorer with the logit and hmax of the networks. The Greek link model uses the same columns,
fitted on every development pair of Corpus Nummorum (424,369 pairs in 316 groups).

The print link models learned on the archive plates of 68 RRDP issues (155,988 pairs). The photo link models learned
on the 8 sets of Roman reverses of the Juillac hoard (ACCADIL, 8,368 pairs). Each `_xfeat` variant adds the XFeat
features and runs when torch is installed.

## Format

Each link model is a plain JSON file in the format `diestudy-link-model/1`, readable in any text editor. It gives the
feature names with the scaler'"'"'s means and scales. The logistic weights and the knots of the isotonic map follow, and
then the recommended clustering setting and the check on test issues, which models.json lists for the print and photo
models.

Loading a link model runs no code, and its probabilities do not depend on the installed scikit-learn. A model fitted
on your own labelled coins (a `die` column in the manifest) is written in the same format.

## Checks

* The JSON link models give the probabilities of the scikit-learn models behind them within 1e-12
  (tools/export_link_models.py).
* Given the research run's features, the archive link model gives the research probabilities within 7.3e-13 on Nero
  (206,761 pairs) and 6.2e-13 on Corpus Nummorum (386,354 pairs).
* Every tensor of the released weights is bit-identical to the research checkpoint, and the outputs on fixed inputs
  are identical (tools/export_weights.py). A weight changed in its last bit is refused by the checksum.
* The library runs the networks on the CPU in float32, and the research ran them on the GPU in bfloat16. A test fixed
  the tolerance between the two at 0.25 in logit and hmax on 99 % of pairs, and the largest difference seen was 0.022.
* The print and photo models were fitted on features of an earlier scorer. The current scorer gives the same features
  within 1e-4 and the same alignment on 3,839 of 3,840 RRDP development pairs.
* A refit depends on the scikit-learn version. The archive link model was fitted with 1.7.2, and the same fit with 1.10
  differs by up to 0.058 in probability.

## Terms

The RRDP archive of the American Numismatic Society trained the embedding and the networks. It also trained the
archive and print link models. The ANS licenses these images for research use without redistribution. diestudy
distributes no RRDP image, and the weights learned on them are part of the release.

The Greek link model learned on pair features of Corpus Nummorum, whose images each belong to their holder. The model
contains no image.

The photo link models learned on pair features of the Juillac set of the ACCADIL project (Labedan et al. 2025,
https://doi.org/10.57745/LYCQIT), whose terms are quoted below.

> "Researchers working on automatic die link detection with AI and/or computer vision are authorized to use this data
> (the 791 images and the ground truth) provided that they cite this dataset in any publications or presentations,
> including the following reference and DOI link: https://doi.org/10.57745/LYCQIT. They are not authorized to use it
> for any other purpose, whether commercial or non-commercial."

## Limits

The embedding and the networks learned Roman Republican denarii in photocopies, and the research also scored Nero'"'"'s
coins and the photographs of Corpus Nummorum with them. On collections they did not see the embedding finds fewer
die-mates among each side'"'"'s nearest sides. The probabilities are calibrated on the RRDP archive, and in a large set the
review puts the values of the embedding'"'"'s picks on that scale without labels.
