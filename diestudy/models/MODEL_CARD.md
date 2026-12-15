# Model card

Every trained model diestudy uses, what it learned from, how it was checked, and the terms of its training images.

## Models

| model | file | size | learned from | used for |
|---|---|---|---|---|
| die embedding | embed/embed_rrdp.pt (fetched) | 89 MB | RRDP archive, folds 1-4: die-labelled photocopies, 6,000 steps, supervised contrastive loss; backbone DINOv2 ViT-S/14 with registers | each side's 20 nearest unlisted sides in sets above 250 sides |
| aligned-pair networks | net/archive_f0s0.pt, archive_f0s1.pt (fetched) | 21 MB each | RRDP archive, folds 1-4: pass-1 alignment crops of photocopy pairs, two seeds | logit and hmax of each pair |
| archive link model | net/link_archive_net.json | 11 kB | 500,000 pass-1 pairs of RRDP folds 1-4 (of 3,200,596), grouped by issue | link probability of every pair, with the networks |
| Greek link model | net/link_greek_net.json | 11 kB | every Corpus Nummorum development pair (424,369 pairs, 316 groups) | optional, for Greek collections |
| print link models | link_print.json, link_print_xfeat.json | 9 kB | RRDP archive plates, 68 issues, 155,988 pairs | plates and photocopies without the networks |
| photo link models | link_photo.json, link_photo_xfeat.json | 3 kB | Juillac (ACCADIL), 8 sets of Roman reverses, 8,368 pairs | photographs without the networks |
| XFeat | xfeat/xfeat.pt | 6 MB | its authors' training (Apache-2.0, xfeat/LICENSE) | local features |

Fetched files are checked against the sha256 in embed/embed.json and net/nets.json before they load.

## Checks

- Archive link model: given the research run's features, it gives the research probabilities within 7.3e-13 on
  Nero (206,761 pairs) and 6.2e-13 on Corpus Nummorum (386,354 pairs).
- Weights: every tensor is bit-identical to the research checkpoint, and the outputs on fixed inputs are identical
  (tools/export_weights.py). A weight changed in its last bit, and a stray path left in a file, are both refused.
- Link models: the JSON gives the scikit-learn model's probabilities within 1e-12 (tools/export_link_models.py).
- Refits depend on the scikit-learn version. The archive link model was fitted under 1.7.2; the same fit under 1.10
  differs by up to 0.058 in probability. Scoring with the shipped JSON does not depend on the installed version.
- Networks: the library runs them on the CPU in float32. The research ran them on the GPU in bfloat16, and bar B26
  set the tolerance between the two engines: logit and hmax within 0.25 on 99 % of pairs (largest difference seen
  0.022).

## Training images and their terms

| source | used for | terms |
|---|---|---|
| Roman Republican Die Project (RRDP), American Numismatic Society | die embedding, networks, archive and print link models | licensed for research use without redistribution. The images are not distributed; the weights learned from them are |
| Corpus Nummorum | Greek link model (pair features only) | rights held per image by each image's holder |
| Juillac hoard (ACCADIL) | photo link models (pair features only) | the ACCADIL datasets' terms of use (Recherche Data Gouv, doi:10.57745/LYCQIT); to be confirmed |
| DINOv2 (Meta) | the embedding's starting weights | Apache-2.0 |

No images ship with diestudy. A link model holds a mean, a scale and a weight per feature and the knots of an
isotonic map.

## Limits

- The embedding and the networks learned Roman Republican denarii from photocopies. The research scored Nero's
  and Corpus Nummorum's photographs with them; on collections it never saw, the embedding finds fewer die-mates
  among each side's nearest than on the RRDP archive.
- The probabilities are calibrated on the RRDP archive. In a large set, the review puts the picks' values on the
  listed pairs' scale without labels (diestudy.ranking).
