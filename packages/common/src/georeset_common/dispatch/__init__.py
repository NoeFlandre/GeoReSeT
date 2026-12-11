"""Keep short GPU jobs running on free Grid'5000 GPUs, within the usage policy, until a project is done.

A project describes its GPU pools and commands in a TOML file and reports its pending work as JSON; see
``config`` and ``docs/dispatch.md``. Formerly the ``g5k-dispatch`` repository, which ran the Corpus
translation and English-embedding jobs.
"""
