# llms-xx-to-en-translation

A reproducible benchmark that ranks open translation models on X→English, to choose the model that translates the
[GeoReSeT Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) into English.

Seventeen models were scored with chrF++, COMET-22 and MetricX-24 on WMT22, WMT23, Tatoeba, FLORES+ and NTREX-128,
for the 87 languages they all cover. The results, the plots and the method are on the
[dataset card](https://huggingface.co/datasets/NoeFlandre/llms-xx-to-en-translation).

```bash
uv sync
uv run xx2en --help
```

Every step is an `xx2en` command; the [README](https://github.com/NoeFlandre/llms-xx-to-en-translation#readme)
lists them. Exit codes: 0 done, 1 failed (with a message on stderr), 2 usage error.
