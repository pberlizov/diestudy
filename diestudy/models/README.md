# Shipped link models

`diestudy run` and `diestudy study` choose among these automatically: a pair of two photographs is scored by a photo
model, a pair with a catalogue plate or photocopy by a print model, and the `_xfeat` variants are used when PyTorch
is installed. Each file stores its recommended clustering setting and its held-out check.

| file | for | fitted on | held-out check |
|---|---|---|---|
| link_print_xfeat.json | plates and photocopies, with XFeat | RRDP archive plates, 68 issues, 155,988 pairs | see models.json |
| link_print.json | plates and photocopies, without XFeat | the same | see models.json |
| link_photo_xfeat.json | museum and sale photographs, with XFeat | Juillac (ACCADIL), 8 sets of Roman reverses | see models.json |
| link_photo.json | museum and sale photographs, without XFeat | the same | see models.json |

The models were fitted on features of the day-3 scorer. The faster scorer of day 4 gives the same features within
1e-4 and the same alignment on 3,839 of 3,840 RRDP dev pairs (the last differs by one RootSIFT match),
so the models need no refit.

Each file is plain JSON: the feature names, the scaler's means and scales, the logistic weights and the knots of the
isotonic map (format `diestudy-link-model/1`). Loading one runs no code, and the probabilities do not depend on the
installed scikit-learn. They equal those of the scikit-learn models they were exported from to within 1e-12
(tools/export_link_models.py). To fit a model on your own labelled coins, give their dies in a `die` column of the
manifest.
