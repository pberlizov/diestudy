# Networks

`diestudy study --net` and `diestudy run --net` add the aligned-pair networks to each pair (diestudy/verify.py). They
need torch (`pip install "diestudy[deep]"`) and these files:

| file | what it is |
|---|---|
| archive_f0s0.pt, archive_f0s1.pt | the two networks (two seeds, RRDP archive folds 1-4); fetched by `diestudy weights fetch` |
| nets.json | their sha256 checksums (a file that differs is refused), the clustering setting and the checks |
| link_archive_net.json | the link model: pass 1's 16 features plus the networks' logit and hmax |
| link_greek_net.json | the same columns fitted on Corpus Nummorum pairs, for Greek collections (`--model`) |

To use other networks, put them with their own nets.json and link model in a folder and name it in
DIESTUDY_NET_DIR. What the models learned from and the terms of those images: ../MODEL_CARD.md.
