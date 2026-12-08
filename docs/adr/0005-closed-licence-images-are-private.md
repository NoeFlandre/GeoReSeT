# 0005. Images whose license does not allow sharing them live in a private repo

Status: Accepted (2026-12-08)

## Context

About 2.1 million stored Flickr photos are "All Rights Reserved", and 97 Wikimedia Commons and WildObs photos are
"Do not reuse" or have no license. Their owners did not allow anyone to share them. The Flickr API terms ask
users to respect each owner's license, and the EU text and data mining exception for research (DSM Directive,
article 3) covers keeping copies securely, not sharing them. The research still needs those images.

## Decision

- A license is open when `attribution.license_of` knows it: Creative Commons, CC0, the Public Domain Mark, CDLA
  Permissive and the other free licenses of Wikimedia Commons and Flickr. Any other license is closed.
- The images of closed licenses live in the private dataset `NoeFlandre/GeoReSeT-geotagged-photos-private`, at
  the same paths and with the same columns. In the public dataset their rows, embeddings, captions and scores
  stay, and their `image` is empty (`georeset-photos private`).
- Every commit to a repo other than the private one refuses a file that holds a closed image
  (`contracts.closed_images`). The card mosaics and the explorer show openly licensed photos only.

## Consequences

- The public dataset shares only what may be shared, and the closed images stay available for the research.
- A photo's public row no longer means its image is public: readers check `image`, not only `status`.
- A future fetch of closed photos fails at its commit until it writes them to the private repo.
- The public history had to be squashed so that the old revisions no longer hold the closed images.
