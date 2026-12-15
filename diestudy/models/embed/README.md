# Die embedding

`embed.json` names the weights of the die embedding (diestudy/embed.py) and their sha256 checksum. The file itself,
89 MB, is not in the package: `diestudy weights fetch` downloads it and checks the checksum. A file that differs is
refused. What it was trained on, and the terms of those images, are in ../MODEL_CARD.md.
