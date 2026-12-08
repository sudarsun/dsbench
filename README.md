# dsbench — dataset benchmarking for responsible, task-fit AI

`dsbench` is a GPU-accelerated CLI that audits **any training dataset** for ML, DL, GenAI or LLM work: structured, semi-structured or unstructured, in text, images, audio or a mix. It scores the data on three pillars:

| Pillar | Dimensions |
|---|---|
| **Responsible AI** | bias & representation · fairness · toxicity · profanity · safety · privacy · stereotypes · cultural sensitivity · inclusivity · language support · transparency · explainability · truthfulness · faithfulness · robustness · reliability |
| **Data quality** | completeness · uniqueness (exact, near, semantic) · consistency · validity · label quality · class balance · diversity · fluency · media quality |
| **Task fitness** | classification · regression · LLM fine-tuning · preference/DPO · QA/RAG/summarisation · pre-training corpora · object detection · image classification · captioning · ASR |

Metrics are **objective first**: statistics, rules and checksums, then GPU models (classifiers, embeddings, NLI, CLIP, LMs). An **LLM-as-a-judge** (OpenAI, Anthropic, Gemini, Azure, Ollama, LM Studio, or any OpenAI-compatible server) covers what no robust objective method can measure. The output is a **one-page executive PDF** for business users and/or a **detailed PDF report** with descriptive text and fact tables, plus JSON/CSV with per-subtask timings and GPU utilisation.

The full metric and rubric catalogue is in [docs/METRICS.md](docs/METRICS.md). Machine setup is in [docs/SETUP.md](docs/SETUP.md).

## Quick start

```bash
sudo bash scripts/setup_ubuntu.sh && sudo reboot && sudo bash scripts/setup_ubuntu.sh   # fresh Ubuntu 24.04/26.04
source .venv/bin/activate

# Hugging Face dataset, auto-detected task, both reports
dsbench run --uri stanfordnlp/imdb --split test --max-rows 20000 --languages en --report both

# Local file with a local LLM judge (Ollama) and an LLM-written narrative (OpenAI)
dsbench run --uri ./data/support_chats.jsonl --task llm_finetune --languages en,hi \
  --judge-provider ollama --judge-model qwen2.5:14b-instruct \
  --report-llm-provider openai --report-llm-model gpt-4.1-mini --report both

# Everything in YAML (CLI flags override YAML; --set overrides anything)
dsbench run -c configs/examples/llm_sft_indic.yaml --set judge.samples=300 --set gpu.memory_fraction=0.6
```

Each run gets its own folder under `runs/` (see [Run folders, resume & OOM recovery](#run-folders-resume--oom-recovery)):

| File | Contents |
|---|---|
| `executive_summary.pdf` / `.html` | exactly one page: overall score, pillar tiles, verdict, findings, risks, actions, dimension chart |
| `detailed_report.pdf` / `.html` | cover, contents, methodology, every dimension with narrative and fact tables, examples (redacted), remediation plan, timing & GPU utilisation, appendix |
| `results.json` | everything: scores, every metric's values and tables, timings, environment, resolved config |
| `metrics.csv`, `timings.csv` | flat tables for BI tools |
| `narrative.json`, `config.resolved.yaml`, `run.log` | the report narrative, the exact config used, and the full log |
| `state.json`, `checkpoints/` | run status, attempts, configuration and data fingerprints, and one checkpoint per finished metric (used by `--resume`) |

Regenerate reports later, for example with a different LLM writer: `dsbench report runs/<run>/results.json -r executive -W anthropic -V claude-sonnet-5-5`

## Data sources & formats

| `--source` | `--uri` examples |
|---|---|
| `hf` | `stanfordnlp/imdb`, `hf://datasets/org/name`, plus `--subset`, `--split`, `--revision`, `--streaming` |
| `aikosh` | `aikosh:<dataset-uuid>` or an AIKosh URL containing the UUID (needs `AIKOSH_API_KEY`, `pip install aikosh`) |
| `github` | `gh:owner/repo@ref:path/in/repo`, `https://github.com/o/r/tree/main/data`, `.../blob/main/file.csv` (git-lfs aware) |
| `kaggle` | `kaggle:owner/dataset` |
| `openml` | `openml:31` |
| `zenodo` | `https://zenodo.org/records/123456` (filter with `--files "*.csv"`) |
| `url`, `s3`, `gcs` | any HTTP(S) file, `s3://bucket/key`, `gs://bucket/prefix/` |
| `local` | files, folders, archives |

**Formats:** CSV/TSV, Parquet, JSON (records, nested, or SQuAD-style wrappers), JSONL/NDJSON, XLSX/XLS (all sheets), Feather/Arrow IPC, ORC, Avro, XML, SPSS/Stata/SAS, TXT/MD/HTML/PDF/DOCX documents, ZIP/TAR(.gz/.bz2/.xz)/7z archives (path-traversal safe), image folders (class sub-directories, caption sidecars), audio folders (transcript sidecars), COCO and YOLO detection, HF `save_to_disk` folders, and metadata tables that reference media files (linked automatically). Pickle is refused as unsafe.

**Remote code:** `--trust-remote-code true|false` (or `trust_remote_code:` at the top level of the YAML) controls both HF dataset loading scripts and custom model code. The default is `false`.

## Column roles and tasks

Roles (text, label, target, protected attributes, prompt/response/context, chat messages, images, audio, bounding boxes, IDs, annotators) and the task are **inferred automatically**. Override any of them with `--text-col`, `--label-col`, `--protected-col`, `--prompt-col`, `--response-col`, `--context-col`, `--messages-col`, `--image-col`, `--audio-col`, `--annotator-col` and `--task`. Run `dsbench inspect --uri …` to see what was inferred before a full run.

## Run folders, resume & OOM recovery

**Folder names** describe the run: `<dataset>[_<subset>][_<split>][_<task>]_<sample>[_judge-<model>]_cfg-<fingerprint>`, for example `imdb_test_classification_n20k_judge-qwen2.5-14b-instruct_cfg-3fa9c1`. The fingerprint is a hash of every setting that changes results (dataset, sampling, columns, task, models, judge rubrics/samples, metric parameters, seed). Running the same configuration again creates `…_cfg-3fa9c1__rerun-02`, then `__rerun-03`, and so on. A rerun never overwrites an earlier one, and `-O/--run-name` adds your own prefix.

**Resume (`-U/--resume [RUN_DIR]`).** Every finished metric is checkpointed immediately. If a run is aborted (Ctrl-C, crash, out of memory while loading data, an error with `--fail-fast`), dsbench prints the exact resume command. `--resume` with no folder picks the latest run of the same configuration. On resume:
* metrics that finished (or were not applicable) are reused, and only failed, OOM or not-yet-run metrics are computed;
* changes that only affect speed or presentation are allowed: batch sizes, memory fraction, judge concurrency/timeouts, report options, log level, metric include/exclude, scoring weights. Newly included metrics run; excluded ones are left out;
* **a significant change is refused** (exit code 3), with a list of exactly which settings differ: for example a different sample size, model, task, columns or judge model. The same applies if the source data's content changed. This prevents mixing results from two configurations in one folder. Run without `--resume` to get a separate folder.

**Out-of-memory handling.** OOM is never fatal to a run. Inside a batch, the batch size halves and the batch is retried. If a whole metric still runs out of memory, dsbench unloads all models, empties the CUDA cache, halves every batch size and retries the metric (`gpu.oom_retries`, default 1). If it still doesn't fit, the metric is marked `oom` with remediation hints, the rest of the benchmark continues, and the reports list it as incomplete. The run ends as `completed_with_failures`. Retry just those metrics later, for example after freeing the GPU or with smaller batches: `dsbench run <same options> --resume <run-dir> -b encoder_large=16 -D gpu.memory_fraction=0.98`. Model-dependent fallbacks never mask an OOM with a weaker heuristic result. The one exception: the GPU proxy model falls back to the CPU and stays exact.

Exit codes: `0` success (check `state.json` → `incomplete_metrics`), `2` aborted (resumable), `3` resume refused because the configuration or data changed, `4` nothing to resume, `130` interrupted.

## Memory release

As soon as a metric finishes, its models are unloaded (weights are moved to the `meta` device so no stray reference can pin them), the CUDA caching allocator is emptied, and freed host heap is returned to the OS (`malloc_trim`). Each shared artefact (embeddings, kNN graph, proxy-model predictions, language IDs) is evicted the moment its last consuming metric completes. Run with `-q DEBUG` to see a `memory after <metric>` line with host RSS, GPU allocated/reserved memory and anything still held.

**Local LLM servers.** For Ollama and LM Studio, dsbench records whether the judge or report model was already loaded before the run. If dsbench caused the model to load, it unloads it right after the last judge metric or after the narrative is written: Ollama via `keep_alive: 0`, LM Studio via `POST /api/v1/models/unload` (falling back to `lms unload`). Models you had loaded yourself are left alone. As a safety net, a model dsbench loads gets an idle TTL (`judge.idle_ttl_s`, default 600 s), so it is evicted even if dsbench is killed. To keep models loaded, set `judge.unload_after: false` / `report.llm.unload_after: false`.

## GPU utilisation & timing

The tool is built for one large GPU. It uses adaptive batch sizes (grow to a target memory use, halve on OOM), bf16 autocast, TF32, length-sorted batches, CPU prefetch of the next batches, and three concurrent lanes (GPU models, CPU statistics, LLM judge) that share cached embeddings and kNN graphs. An NVML monitor attaches average/peak utilisation, peak memory and power to **every timed subtask**. See `timings.csv` and the report's "Performance & timing" section. Details are in [docs/SETUP.md §7](docs/SETUP.md).

## Commands

```
dsbench run           run the benchmark (+ reports)        dsbench report      rebuild reports from results.json
dsbench inspect       load data, show roles / task         dsbench list-metrics  list all metrics (-k for markdown)
dsbench init-config   write the full default YAML          dsbench prefetch    download all models for offline use
dsbench env           GPU / driver / CUDA / library check
```
`dsbench <command> -h` prints every option with its **effective default** (taken from the built-in configuration). The 51 most-used options also have a one-letter form, e.g.:

```bash
dsbench run -u stanfordnlp/imdb -S test -m 20000 -t classification -L en -J ollama -k qwen2.5:14b-instruct -r both
dsbench run -c cfg.yaml -U                    # resume the latest run of this configuration
dsbench run -c cfg.yaml -D gpu.oom_retries=2 -b encoder_large=64
```

Only 51 single letters exist besides `-h`, so 15 less-common options are long-form only: `--max-seq-len`, `--tokenizer`, `--compile`, `--toxicity-model`, `--nli-model`, `--lm-model`, `--safety-guard-model`, `--asr-model`, `--judge-key-env`, `--judge-samples`, `--judge-concurrency`, `--report-llm-base-url`, `--report-llm-key-env`, `--organization` and `--author`. Each of them, and any other setting, can still be set with the one-letter `-D <yaml.key>=<value>` (e.g. `-D judge.samples=300`). Every flag has a YAML equivalent; see `configs/default.yaml` and `configs/examples/`.

## Scoring

Each metric returns 0–100 (higher is better) together with its raw measurements. Dimensions take a weighted mean of their metrics, with method weights objective 1.0 / model 0.8 / judge 0.5. Pillars average their dimensions, and the overall score weights the pillars RAI 0.4 / quality 0.3 / task 0.3. Grades run A ≥ 85, B ≥ 75, C ≥ 65, D ≥ 50, F below. **Blocking limits** (default: toxicity, privacy or safety below 50) force the verdict to "Not recommended". Every weight and threshold can be changed under `scoring:`.

## Extending

Add a metric by subclassing `dsbench.metrics.base.Metric`, setting `id`, `dimension`, `method` and `lane`, implementing `compute(ctx)`, and decorating it with `@register`. `ctx` gives access to the dataset, cached text and image embeddings, the model hub, the judge and config parameters (`metrics.params.<id>`).

## Tests

```bash
python tests/make_testdata.py /tmp/dsb_testdata
DSB_TESTDATA=/tmp/dsb_testdata pytest -q tests
python tests/make_tiny_models.py /tmp/tiny   # tiny random models to exercise GPU code paths offline
```

## Caveats

* Lexicon- and classifier-based RAI signals are screening tools, not verdicts. Review the flagged examples.
* Representation imbalance can be legitimate for domain-specific data. Judge it against the intended population.
* The image demographic probe is **off by default**. It estimates *perceived* attributes for aggregate auditing only.
* LLM-judge scores are subjective. They are down-weighted, and dimensions assessed only by the judge are marked ‡ in the reports.
