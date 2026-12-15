"""Open one Hub PR per dataset card with the hero recoloured in the preprint blue (PAMPA #451, PR #452).

Run on a Grid'5000 frontend:  uv run --no-project --with 'huggingface_hub<1' python hub_prs.py
Reads the token from ~/.hf_token. Never commits to main: create_pr=True on top of each PARENT.
"""

import hashlib
import urllib.request
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

RAW = "https://raw.githubusercontent.com/NoeFlandre/PAMPA/"
MAIN = "b8854e201038e85d29b5e5be97ca82a822c05410/"
INAT = "550a264850402e68f5550eef40b018e54f9f8905/"
JOBS = [
    ("NoeFlandre/PAMPA-Corpus", "88a6ca86aae5f178aa9637dbd1e560b9bde69cd8", "assets/pipeline.png",
     RAW + MAIN + "packages/corpus/src/pampa_corpus/publish/assets/hero.png",
     "ae4b44c33cc5d6939e9258f6abd42faff3ba552c2b851fdf24c7f61aa5059c61"),
    ("NoeFlandre/PAMPA-Photos", "0004c9d17ff10f21125dd72fa34d595974d5d1d2", "assets/pipeline.png",
     RAW + MAIN + "packages/photos/dataset/assets/pipeline.png",
     "266d7b793948552a0438b5e20c1fdeb716502f55c4576461101d704b271947eb"),
    ("NoeFlandre/PAMPA-Assessment", "60f0b29fedc288256e84c8bce36947fa7d6a9577", "assets/pipeline.png",
     RAW + MAIN + "packages/assessment/src/pampa_assessment/assets/pipeline.png",
     "39fb78f4662667d46952cb74456bd491f3d86b2ece5d8189fd7fa56339174f1a"),
    ("NoeFlandre/inat-landscape-filtering", "5338cee12bc6dcbaf5f571b2e608b6894069b1f6", "assets/hero.png",
     RAW + INAT + "inat-hero.png",
     "ff47d1c4daab1c43f89be5c2e3c751a0559d7f7bbbcec6a8acbdc4501fbbe618"),
]

api = HfApi(token=(Path.home() / ".hf_token").read_text().strip())
for repo, parent, path, url, sha in JOBS:
    png = urllib.request.urlopen(url).read()
    assert hashlib.sha256(png).hexdigest() == sha, f"{repo} png sha256"
    info = api.create_commit(
        repo,
        repo_type="dataset",
        operations=[CommitOperationAdd(path, png)],
        commit_message="Hero diagram in the preprint blue",
        commit_description=(
            "The hand-drawn hero now uses the preprint's colours (map blue #2A78D6 in three shades, its ink, on white) "
            "and keeps the hand lettering. Only the image changes. "
            "Code: https://github.com/NoeFlandre/PAMPA/pull/452"
        ),
        create_pr=True,
        parent_commit=parent,
    )
    print("PR", info.pr_url)
