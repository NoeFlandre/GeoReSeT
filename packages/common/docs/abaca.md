# Grid'5000 abaca helper

`georeset_common.abaca`, from [`packages/common`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/common), is the one
helper for abaca jobs in the GeoReSeT repos. It is stdlib only. Run it on a Grid'5000 frontend or inside a
job, never on a laptop. Each package's docs link to this one page.

## What it does

- **Place:** `read_gpus` reads every GPU of every site over ssh, counting GPU ids, not
  CPU core records. `plan` splits jobs over the sites by usable GPUs. `launch` submits
  each shard with `SHARD_INDEX` and `SHARD_COUNT`, naming every compatible cluster of
  its site rather than one pinned cluster. `grele` is excluded (torch fails there).
- **Submit:** `oarsub_line` builds the line for `oarsub -q abaca`. OAR maps that queue
  to `p3` (project `evergreen`) on the nodesets in `NODESETS`.
- **Stage:** `stage_file` copies a file into node-local `/tmp` and checks its SHA-256
  before the copy replaces anything. A corrupt archive fails loudly.
- **Resume:** `run_shards` runs the shards that have no done marker, so a restart
  picks up where the last run stopped.
- **Gather:** `gather` pulls each site's output into one frontend's home, with
  `rsync --checksum`. It needs ssh from that frontend to the other sites.
- **Pace the Hub:** `Pacer` keeps a job under a call budget per window. `with_backoff`
  retries HTTP 429, honouring `Retry-After`.

## Container images

Jobs do not build environments: each repo's job scripts run its commands from the container image that
its CI builds from the repo's `Dockerfile` and pushes to the Hugging Face registry on every merge to
main, tagged with the commit SHA. `scripts/g5k/image.sh`, a shell helper kept once in `packages/common/shared/` and linked from each package, does the
rest in the job:

- **Pin:** it finds the tag of the commit checked out on the frontend (`IMAGE_FLAVOUR`, when set,
  prefixes it, as `label-<sha>`; in a repository with several packages, `IMAGE_PATHS` makes it the last
  commit that touched the package, which is the one CI tags) and resolves it to its digest, so a job runs the code it was
  submitted with, and the digest goes to the job as `GEORESET_IMAGE`. The dataset cards print it
  next to the code link.
- **Pull once per node:** Apptainer pulls the image into `/tmp/georeset-images`, never the home.
  Jobs on the same node wait for one pull and share it; an image unused for a day is deleted.
- **Check the CPU:** the images' Polars needs AVX2, so a job stops at once (exit 7) on a node without
  it: abaca's `mercantour1` and `mercantour2` at Sophia (Ivy Bridge) and `roazhon11` and `roazhon12` at Rennes
  (Sandy Bridge). CPU jobs at those sites add
  `AND cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')` to their `-p`.
- **Run:** `in_image CMD` runs a command in the image with the GPU (`--nv`) when the node has one,
  the home and `/tmp` mounted as they are outside, and the site's ssh configuration.

| Repo | Image | Flavours |
| --- | --- | --- |
| GeoReSeT-Corpus | [`cr.hf.co/noeflandre/georeset-corpus`](https://huggingface.co/containers/NoeFlandre/georeset-corpus) | `<sha>` (translate, embed, tokenize, explorer), `label-<sha>` (SGLang on the CUDA toolkit) |
| GeoReSeT-Corpus-Assessment | [`cr.hf.co/noeflandre/georeset-corpus-assessment`](https://huggingface.co/containers/NoeFlandre/georeset-corpus-assessment) | `<sha>` (vLLM, labelling, quality) |
| GeoReSeT-geotagged-photos | [`cr.hf.co/noeflandre/georeset-geotagged-photos`](https://huggingface.co/containers/NoeFlandre/georeset-geotagged-photos) | `<sha>` (SigLIP2 on CPU torch, maps, card, explorer) |

Each image is tagged `<sha>`, the last commit that touched its package or `packages/common`. A release
(Release workflow) also tags the images of its commit with its own tag, such as `corpus-v3.1.0` and
`label-corpus-v3.1.0`, so a release names the exact images that ran it. Anyone can pull them without a token.

The images hold no model weights: those stay on the Hub at pinned revisions. The jobs pull with the Hub token, so
they count against the account's rate limits rather than the site's address.

No script names a machine path. Each place comes from an environment variable with a default:

| Variable | Default | What |
| --- | --- | --- |
| `HF_TOKEN` | read from `HF_TOKEN_PATH` | the Hub token the jobs use (`hub_token` in `image.sh`) |
| `HF_TOKEN_PATH` | `~/.hf_token`, else `~/.cache/huggingface/token` | the file that holds it, mode 600 |

Each repo's own variables (its code and work folders on the frontend) are listed in its docs.
To run a branch before merging it, run the repo's Image workflow on that branch ("Run workflow"),
then check the branch out on the frontend.

## Policy and sites (audited 2026-12-03)

Queue and policy facts, checked live with `oarstat`, `oarnodes` and `usagepolicycheck`:

- Abaca GPU nodes accept walltimes of 24 h, 48 h or 7 days, depending on the node.
- `usagepolicycheck` shows no daytime quota for the abaca clusters. Clusters that have one
  (for example `grouille`) count a job that crosses 09:00 or 19:00 for its full length.
- Fair share is OAR's `Karma`, shown in `oarstat -f`.

| Site | Abaca GPU clusters | Free GPUs, 3 Dec 10:45 UTC |
| --- | --- | --- |
| Nancy | granite, grele, gruss, grue, graffiti, grat, gratouille, gres | 21 |
| Rennes | abacus1, 2, 4, 8, 9, 11, 14, 16, 25, 28, 30 | 8 (abacus30) |
| Sophia | musa, esterel10, 19, 20, 27, 28, 29, 41 | 0 |
| Grenoble | vercors16, vercors17 | 0 |

Lille, Lyon, Nantes, Toulouse and Luxembourg have no abaca GPUs.

Per-user home quotas were over the soft limit on Nancy (76.6 GB against 24.4 GB, 97.7 GB
hard), Grenoble and Rennes, with a 6-day grace. Sophia was just under. Keep inputs and
outputs out of home where possible: stage in `/tmp` and gather into one site.

## Do not wait in vain

- `usable` takes only GPUs that are free now and whose node has enough free cores and
  walltime room, so most shards start at once.
- `relaunch_stale(sites, prefix, job, max_wait_s)` cancels this user's jobs that queued
  past the limit and resubmits them where GPUs are free now.
- A shard can still queue if another job takes its GPU first. `cancel_stale(site, prefix,
  max_wait_s)` cancels this user's jobs whose name starts with `prefix` and that waited
  longer than `max_wait_s`. Jobs of other threads are never touched. The dispatcher uses
  9 minutes.
- The p3 queue is shared by this account's threads, so check `oarstat -u` before a large
  launch.

## Storage and quota

Every site gives this user a home quota with a 24.4 GB soft limit and a 97.7 GB hard
limit. Going over the soft limit starts a 6-day grace, after which writes stop. Usage
on 2026-12-03 (`quota -s`):

| Site | Home used | Status |
| --- | --- | --- |
| Nancy | 83.3 GB | over soft, grace running |
| Rennes | 25.3 GB | over soft, grace running |
| Grenoble | 24.7 GB | over soft, grace running |
| Sophia | 23.5 GB | just under soft |
| Lille, Lyon, Nantes, Toulouse, Luxembourg | under 0.1 GB | room to spare |

The helper keeps jobs inside the quota:

- `read_quota(site)` and `assert_room(quota, need_mb)` raise `QuotaError` before a write
  would pass the soft limit.
- `scratch_dir(path)` holds a job's staged files and work in node-local `/tmp`, and
  deletes them when the block ends, even when the job fails.
- `gather(..., remove_source=True)` deletes each site's copy only after its checksummed
  pull succeeds. It refuses absolute and `..` paths.

## Refresh the nodesets

The admission rule can change. To refresh `NODESETS`, read the `nodeset in (...)`
property of a live abaca job:

```bash
oarstat -f -j JOB_ID | grep -o "nodeset in ([^)]*)"
```
