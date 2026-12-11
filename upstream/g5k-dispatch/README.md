# g5k-dispatch

Keeps one-hour GPU jobs running on free [Grid'5000](https://www.grid5000.fr) GPUs until a project reports
that nothing is pending, within the usage policy:

* default-queue jobs last one hour, are submitted only onto GPUs that are free now, and never cross 09:00
  or 19:00 (so they are exempt from the daytime quota); between those boundaries only besteffort pools are used;
* jobs are capped per site, in total and in the besteffort queue, counting **every** job of the user, so
  several dispatchers (or hand-submitted jobs) share the caps;
* jobs still waiting after 9 minutes are cancelled; clusters that refuse submissions twice are left alone;
  a work item whose jobs end three times without progress is given up.

The project tells the dispatcher what is pending through a command printing JSON:

```json
[{"key": "translate", "memory_gb": 16, "remaining": 412, "fp16_ok": true}]
```

`exclusive: true` starts a new batch only once none of the item's jobs runs (each job then gets its own
`SHARD_INDEX` of `SHARD_COUNT`); `env` adds variables to its jobs. Every job also gets `WORK_KEY` and `DTYPE`
(`float16` on GPUs without bf16).

```yaml
# dispatch.yaml
name: my-project                       # OAR job name; logs in $HOME/jobs/<name>.<id>.{out,err}
pending: my-project pending            # run where the dispatcher runs
job: bash $HOME/src/my-project/job.sh  # run on the GPU node
ready: test -d $HOME/src/my-project    # passes on a site's frontend once the site can run the job
limits: {per_site: 24, total: 60, besteffort: 4, per_item: 60, items_per_job: 1}
sites:
  - {site: nancy, cluster: gres, gpu_model: L40S, memory_gb: 48}
  - {site: rennes, cluster: abacus27, gpu_model: H100 NVL, memory_gb: 96, queue: besteffort}
```

```bash
g5k-dispatch run dispatch.yaml --dry-run   # one cycle, print placements only
g5k-dispatch run dispatch.yaml             # every 5 minutes until done
```

`scripts/dispatch_job.sh CONFIG` runs the dispatcher inside a one-hour CPU job on Grid'5000 and resubmits
itself until the project is done, so nothing runs on your own machine.

```bash
make check    # ruff, ty, pytest with 100% branch coverage, CRAP < 6
make mutate   # mutation testing
```
