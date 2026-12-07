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

Output goes to `runs/<name>-<timestamp>/`:

| File | Contents |
|---|---|
| `executive_summary.pdf` / `.html` | exactly one page: overall score, pillar tiles, verdict, findings, risks, actions, dimension chart |
| `detailed_report.pdf` / `.html` | cover, contents, methodology, every dimension with narrative and fact tables, examples (redacted), remediation plan, timing & GPU utilisation, appendix |
| `results.json` | everything: scores, every metric's values and tables, timings, environment, resolved config |
| `metrics.csv`, `timings.csv` | flat tables for BI tools |
| `narrative.json`, `config.resolved.yaml`, `run.log` | the report narrative, the exact config used, and the full log |

Regenerate reports later, for example with a different LLM writer: `dsbench report runs/<run>/results.json --report executive --report-llm-provider anthropic --report-llm-model claude-sonnet-5-5`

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

## GPU utilisation & timing

The tool is built for one large GPU. It uses adaptive batch sizes (grow to a target memory use, halve on OOM), bf16 autocast, TF32, length-sorted batches, CPU prefetch of the next batches, and three concurrent lanes (GPU models, CPU statistics, LLM judge) that share cached embeddings and kNN graphs. An NVML monitor attaches average/peak utilisation, peak memory and power to **every timed subtask**. See `timings.csv` and the report's "Performance & timing" section. Details are in [docs/SETUP.md §7](docs/SETUP.md).

## Commands

```
dsbench run           run the benchmark (+ reports)        dsbench report      rebuild reports from results.json
dsbench inspect       load data, show roles / task         dsbench list-metrics  list all metrics (--markdown)
dsbench init-config   write the full default YAML          dsbench prefetch    download all models for offline use
dsbench env           GPU / driver / CUDA / library check
```
Run `dsbench run -h` for every flag. Every flag has a YAML equivalent; see `configs/default.yaml` and `configs/examples/`.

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
