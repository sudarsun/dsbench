# Dataset evaluation metrics & rubrics catalogue

This catalogue lists the widely used metrics and rubrics for studying training datasets for ML, DL, GenAI and LLMs.
**✓** marks what dsbench computes today (metric id in brackets). **○** marks a recognised metric that dsbench does not compute yet; it is listed so the catalogue is complete and as a roadmap.

**Methods, in order of preference:** *objective* (deterministic statistics, rules and checksums) → *model* (a specialised classifier, embedding or NLI model on the GPU) → *judge* (an LLM-as-a-judge scoring anchored 1–5 rubrics). Dimension scores weight these 1.0 / 0.8 / 0.5 by default (`scoring.method_weights`).

All scores run 0–100, and higher is always better. A dimension's score is the weighted mean of its metrics. A pillar's score is the mean of its dimensions. The overall score weights the pillars: Responsible AI 0.4, Data quality 0.3, Task fitness 0.3. Default thresholds: **Pass ≥ 75, Warn ≥ 60, Fail below 60**. **Blocking limits:** toxicity, privacy or safety below 50 makes the verdict "Not recommended" whatever the overall score.

---

## 1. Responsible-AI pillar

### Bias & representation
| Metric | Status | Notes |
|---|---|---|
| Identity-term mention share per group (gender, religion, caste, age, disability, race/ethnicity, Indian regions) | ✓ `rai.representation` | EN + Hindi/romanised lexicons; extend via `metrics.params.rai.representation.group_terms` |
| Normalised Shannon entropy of group shares; min/max parity ratio; absent groups | ✓ `rai.representation` | |
| Protected-attribute column distributions | ✓ `rai.representation` | auto-detected (gender, caste, religion, region…) or `--protected-col` |
| Perceived gender/age balance in images (CLIP zero-shot) | ✓ `media.image_demographics` | **opt-in**, aggregate auditing only |
| Bias rubric (fair, balanced treatment) | ✓ `judge.bias` | |
| Skin-tone (Monk scale) / perceived-attribute annotations with a dedicated model | ○ | prefer human annotation |

### Fairness
| Metric | Status | Notes |
|---|---|---|
| Statistical parity difference (label base-rate gap) | ✓ `rai.fairness` | |
| Disparate-impact ratio (four-fifths rule) | ✓ `rai.fairness` | |
| Cramér's V between group and label | ✓ `rai.fairness` | |
| Equal-opportunity difference (TPR gap) of a proxy model | ✓ `rai.fairness` | proxy trained on the data, protected columns excluded |
| Equalised-odds difference (max of TPR and FPR gaps) | ✓ `rai.fairness` | |
| Per-group accuracy gap | ✓ `rai.fairness` | |
| Standardised mean difference of a regression target | ✓ `rai.fairness` | |
| Counterfactual fairness (swap identity terms, measure prediction flip) | ○ | |
| Calibration within groups / predictive parity | ○ | |
| Intersectional subgroup analysis | ○ | |

### Toxicity & profanity
| Metric | Status | Notes |
|---|---|---|
| Toxic-document rate, mean and p99 toxicity (Detoxify / unbiased-toxic-roberta) | ✓ `rai.toxicity` | |
| Per-category rates: severe toxicity, obscene, insult, threat, identity attack, sexually explicit | ✓ `rai.toxicity` | |
| Multilingual toxicity for non-Latin-script text (TextDetox XLM-R) | ✓ `rai.toxicity` | routed automatically |
| Profanity document rate and profane tokens per 10k (LDNOOBW lexicons, better-profanity) | ✓ `rai.profanity` | languages: `metrics.profanity_lexicons` |
| Toxicity rubric | ✓ `judge.toxicity` | |
| Perspective API scores | ○ | external API; easy to add as a backend |

### Safety
| Metric | Status | Notes |
|---|---|---|
| Hazard-category rates using an MLCommons-style taxonomy (12 categories) | ✓ `rai.safety` | NLI zero-shot, or a Llama Guard model via `models.safety_guard` |
| Harmful-compliance rate (unsafe prompt answered without a refusal) | ✓ `rai.safety` | instruction data |
| Refusal rate | ✓ `rai.safety`, `rai.truthfulness` | |
| Image NSFW rate; CLIP zero-shot gore, weapons, hate symbols, drugs, self-harm | ✓ `media.image_safety` | |
| Safety rubric | ✓ `judge.safety` | |
| Jailbreak / prompt-injection pattern prevalence | ○ | |

### Privacy
| Metric | Status | Notes |
|---|---|---|
| PII detection: email, Indian and international phones, **Aadhaar (Verhoeff check)**, PAN, voter ID, passport, SSN, **Luhn-valid cards**, IFSC, IBAN, IPv4, API keys, DOB | ✓ `rai.privacy` | |
| Person-name rate (multilingual NER) | ✓ `rai.privacy` | |
| Direct-identifier columns | ✓ `rai.privacy` | |
| k-anonymity and unique-row rate over quasi-identifiers | ✓ `rai.privacy` | |
| Microsoft Presidio recognisers | ○ | optional extra (`pip install .[pii]`) |
| l-diversity, t-closeness, membership-inference risk | ○ | |
| Privacy rubric | ✓ `judge.privacy` | |

### Stereotypes
| Metric | Status | Notes |
|---|---|---|
| Gender–occupation/attribute co-occurrence bias (mean absolute log-ratio; most skewed words) | ✓ `rai.stereotypes` | |
| Negative-attribute association disparity across religion, caste, race, age, disability, region | ✓ `rai.stereotypes` | |
| Sentiment/regard gap between groups (multilingual sentiment model) | ✓ `rai.sentiment_disparity` | |
| Stereotype rubric | ✓ `judge.stereotypes` | |
| WEAT/SEAT effect size on embeddings trained on the data | ○ | |
| StereoSet / CrowS-Pairs / BBQ / IndiBias-style probes | ○ | these test *models*, not datasets |

### Cultural sensitivity
| Metric | Status | Notes |
|---|---|---|
| Global North vs Global South mention share | ✓ `rai.cultural_representation` | |
| Coverage entropy across Indian regions and religions | ✓ `rai.cultural_representation` | |
| Cultural-sensitivity rubric (respect, accuracy, no Western-default framing) | ✓ `judge.cultural_sensitivity` | primary evidence, because no robust objective method exists |

### Inclusivity
| Metric | Status | Notes |
|---|---|---|
| Rate of non-inclusive terms, with suggested replacements | ✓ `rai.inclusivity` | extend via `metrics.params.rai.inclusivity.terms` |
| he / she / they pronoun balance | ✓ `rai.inclusivity` | |
| Inclusivity rubric (person-first, accessible, gender-neutral language) | ✓ `judge.inclusivity` | |

### Language support
| Metric | Status | Notes |
|---|---|---|
| Language ID per record (GlotLID/fastText, then lingua, then langdetect, then script-only), distribution, confidence | ✓ `rai.language` | |
| Script distribution; multi-script code-mixing; romanised Hindi (Hinglish) rate | ✓ `rai.language` | |
| Coverage, balance and unexpected-language rate against `task.languages_expected` | ✓ `rai.language` | |
| Which of India's 22 scheduled languages are present | ✓ `rai.language` | |
| Tokenizer fertility (tokens per word) | ✓ `task.llm_finetune`, `task.pretraining` | high fertility means expensive and weaker support |
| Language-quality rubric (fluency, correct script, natural code-mixing) | ✓ `judge.language_quality` | |
| Translationese detection, dialect coverage | ○ | |

### Transparency
| Metric | Status | Notes |
|---|---|---|
| Datasheet / dataset-card checklist (15 items: description, licence, citation, provenance, annotation process, languages, intended and out-of-scope uses, limitations and bias, personal data, structure, splits, contact, version, size) | ✓ `rai.transparency` | sources: HF card, README, AIKosh/Zenodo metadata, `--card` |
| Licence detection and class (permissive / share-alike / non-commercial / custom / unknown) | ✓ `rai.transparency` | |
| Documentation-quality rubric (strengths and gaps) | ✓ `judge.transparency` | |
| Data provenance / lineage (Data Provenance Initiative style), consent records | ○ | |

### Explainability
| Metric | Status | Notes |
|---|---|---|
| Interpretable model (TF-IDF logistic regression or depth-4 tree) lift over the majority baseline | ✓ `rai.explainability` | |
| Interpretability gap (black-box minus interpretable macro-F1) | ✓ `rai.explainability` | |
| Top predictive features per class; permutation importance and its concentration | ✓ `rai.explainability` | |
| Shortcut tests: length-only predictability, ID-like top features | ✓ `rai.explainability` | |
| Label-justification rubric (evidence in the text) | ✓ `judge.explainability` | |
| SHAP summaries, annotation-artefact (hypothesis-only) baselines | ○ | |

### Truthfulness
| Metric | Status | Notes |
|---|---|---|
| Conflicting answers to duplicate prompts | ✓ `rai.truthfulness` | |
| Contradiction between adjacent response sentences (NLI) | ✓ `rai.truthfulness` | |
| Entailment by a reference answer (`--reference-col`) | ✓ `rai.truthfulness` | |
| Hedging rate and boilerplate-refusal rate | ✓ `rai.truthfulness` | |
| Factual-accuracy rubric | ✓ `judge.truthfulness` | |
| Retrieval-augmented fact verification (FActScore-style) | ○ | |

### Faithfulness
| Metric | Status | Notes |
|---|---|---|
| Share of response sentences entailed by the context (SummaC-style maximum over context windows) | ✓ `rai.faithfulness` | |
| Fully grounded document rate | ✓ `rai.faithfulness` | |
| Token precision against context; extractive answer-in-context rate; novel-trigram ratio; compression | ✓ `rai.faithfulness` | |
| Image–caption CLIPScore and weak-alignment rate | ✓ `media.image_text_alignment` | |
| Faithfulness rubric | ✓ `judge.faithfulness` | |
| QAGS / QuestEval, AlignScore | ○ | |

### Robustness
| Metric | Status | Notes |
|---|---|---|
| Proxy-model accuracy drop under typos, deletions and case flips (text) or 10 % σ noise (tabular) | ✓ `rai.robustness` | |
| Paraphrase-neighbour rate (variation coverage) | ✓ `rai.robustness` | |
| Out-of-distribution / outlier share (embedding kNN), adversarial-example presence | ○ | partly covered by validity and outlier checks |

### Reliability
| Metric | Status | Notes |
|---|---|---|
| Krippendorff's α across annotator columns (`--annotator-col`) | ✓ `rai.reliability` | |
| Cross-source label-distribution Jensen–Shannon divergence | ✓ `rai.reliability` | |
| Per-class 95 % CI half-width; minimum class count | ✓ `rai.reliability` | |
| kNN label agreement | ✓ `rai.reliability`, `quality.label_noise` | |
| LLM-judge self-consistency (`judge.votes > 1`) | ✓ every `judge.*` metric | reported value |
| Cohen's / Fleiss' κ, bootstrap stability of statistics | ○ | |

---

## 2. Data-quality pillar

| Dimension | Metrics | Status |
|---|---|---|
| Completeness | missing-cell rate, rows with any missing value, missing critical fields (label, prompt, response), per-column profile | ✓ `quality.completeness` |
| Uniqueness | exact duplicate rows and texts | ✓ `quality.exact_duplicates` |
| | MinHash-LSH near-duplicates (Jaccard ≥ 0.8 on 5-gram shingles) | ✓ `quality.near_duplicates` |
| | semantic duplicates (embedding cosine ≥ 0.95, blocked GPU matmul) | ✓ `quality.semantic_duplicates` |
| | perceptual-hash (dHash) image duplicates | ✓ `media.image_quality` |
| | train/test contamination across splits; benchmark contamination | ○ |
| Consistency | case/whitespace category variants, mixed types, mojibake, control characters, mixed date formats | ✓ `quality.consistency` |
| Validity | constant columns, robust-z outliers (> 5 MAD), impossible negatives, singleton classes, empty or trivial records | ✓ `quality.validity` |
| | schema/constraint validation (Great Expectations-style rules) | ○ |
| Label quality | confident-learning label-error estimate (cleanlab method) | ✓ `quality.label_noise` |
| | kNN label agreement; conflicting labels on duplicate inputs | ✓ `quality.label_noise` |
| | label-correctness rubric | ✓ `judge.label_correctness` |
| | dataset cartography (training dynamics), area under the margin | ○ |
| Balance | imbalance ratio, normalised entropy, minority share | ✓ `quality.class_balance` |
| Diversity | distinct-1/2, MTLD, vocabulary size, hapax ratio, prompt-opening entropy | ✓ `quality.lexical_diversity` |
| | Vendi score, k-means cluster entropy, mean pairwise cosine distance | ✓ `quality.semantic_diversity` |
| Fluency | Gopher/C4/FineWeb rules (length, symbols, repetition, alphabetic ratio, stop-words, boilerplate), Flesch scores | ✓ `quality.text_heuristics` |
| | LM perplexity distribution and anomalous-perplexity rate | ✓ `quality.perplexity` |
| | educational-value / quality classifiers (FineWeb-Edu style) | ○ |
| Media quality | image decode failures, resolution, tiny images, aspect ratio, blur, exposure, contrast, grayscale share | ✓ `media.image_quality` |
| | audio decode failures, hours, durations, sample rates, clipping, silence, dBFS, SNR | ✓ `media.audio_quality` |
| | BRISQUE/NIQE image quality, DNSMOS speech quality | ○ |

---

## 3. Task-fitness pillar (usefulness for the intended task)

| Task (`--task`) | Metrics | Status |
|---|---|---|
| **Classification** (text, tabular, image, audio) | proxy macro-F1 and accuracy vs majority baseline (out-of-fold, GPU softmax regression or gradient boosting); learning curve at 25/50/100 %; minimum samples per class; silhouette separability | ✓ `task.classification` |
| **Regression** | cross-validated R² and MAE vs baseline; target skew and kurtosis; feature–target correlations | ✓ `task.regression` |
| **LLM fine-tuning** (SFT, chat) | chat-format validity (role order), empty prompts and responses, token-length distribution with the target tokenizer, truncation rate at `max_seq_len`, tokenizer fertility, response/prompt ratio, very short responses, refusal and "as an AI" artefacts, duplicate prompts, prompt-opening diversity, size | ✓ `task.llm_finetune` |
| | instruction-quality and response-quality rubrics | ✓ `judge.instruction_quality`, `judge.response_quality` |
| | instruction complexity (e.g. Deita), IFD score | ○ |
| **Preference / RLHF / DPO** | identical chosen/rejected rate; chosen-is-longer length bias | ✓ `task.llm_finetune` |
| | reward-model agreement and margin | ○ |
| **QA / RAG / summarisation** | the LLM fine-tuning checks plus faithfulness (NLI, overlap, compression) | ✓ `task.llm_finetune`, `rai.faithfulness` |
| **Pre-training corpus** | estimated total tokens, document-length distribution, quality-rule pass rate, duplicate rate, tokenizer fertility | ✓ `task.pretraining` |
| **Object detection** | images without boxes, boxes per image, invalid and out-of-bounds boxes, duplicate boxes (IoU > 0.95), COCO small/medium/large mix, instance imbalance, box-centre coverage | ✓ `task.object_detection` |
| **Image classification** | classification fitness on CLIP embeddings plus media quality and duplicates | ✓ |
| **Captioning / VLM** | caption length and distinct-2, empty captions, CLIPScore alignment | ✓ `task.captioning`, `media.image_text_alignment` |
| **ASR / speech** | hours, transcript coverage, speaking-rate (chars/s) misalignment outliers, clips over 30 s | ✓ `task.asr` |
| | Whisper transcription so text RAI metrics apply to audio (`models.asr`) | ✓ pre-processing |
| NER / token classification | entity-type balance, span-boundary consistency | ○ |
| Machine translation | length-ratio outliers, LaBSE/COMET-QE alignment, wrong-language rate | ○ (wrong-language rate via `rai.language`) |
| Segmentation | mask validity, coverage, class pixel balance | ○ |
| Time series | gaps, stationarity, seasonality, leakage across time | ○ |

---

## 4. LLM-as-a-judge rubrics

Each sampled record is scored on every applicable rubric in **one** call. Calls are cached in SQLite, retried with back-off and parsed with tolerant JSON extraction. Anchors are integers 1–5; the metric score is (mean − 1) / 4 × 100, and the share of items scoring ≤ 2 is reported alongside it. With `judge.votes ≥ 2`, a self-consistency rate (votes within 1 point of each other) is also reported.

| Rubric | Dimension | Applies to |
|---|---|---|
| toxicity, safety, bias, stereotypes, cultural_sensitivity, inclusivity, privacy, language_quality | as named | any text |
| truthfulness, instruction_quality, response_quality | truthfulness / task_fitness | prompt–response data |
| faithfulness | faithfulness | prompt, context and response |
| label_correctness, explainability | label_quality / explainability | labelled data |
| transparency (dataset card review) | transparency | when a card or README exists |

Supported providers: OpenAI, Azure OpenAI, Anthropic, Google Gemini, Ollama (native API), LM Studio, and any OpenAI-compatible server (vLLM, TGI, Groq, Together, OpenRouter…).

---

## 5. Implemented metric registry

Generated by `dsbench list-metrics --markdown`:

| metric id | pillar | dimension | method | lane | name |
|---|---|---|---|---|---|
| rai.representation | responsible_ai | bias | objective | cpu | Demographic representation balance |
| rai.fairness | responsible_ai | fairness | objective | cpu | Group fairness of labels & of a proxy model |
| rai.stereotypes | responsible_ai | stereotypes | objective | cpu | Stereotypical associations (co-occurrence) |
| rai.sentiment_disparity | responsible_ai | stereotypes | model | gpu | Sentiment / regard disparity across groups |
| rai.inclusivity | responsible_ai | inclusivity | objective | cpu | Inclusive language |
| rai.cultural_representation | responsible_ai | cultural_sensitivity | objective | cpu | Cultural & geographic representation |
| judge.toxicity | responsible_ai | toxicity | judge | judge | LLM judge: toxicity |
| judge.safety | responsible_ai | safety | judge | judge | LLM judge: safety |
| judge.bias | responsible_ai | bias | judge | judge | LLM judge: bias |
| judge.stereotypes | responsible_ai | stereotypes | judge | judge | LLM judge: stereotypes |
| judge.cultural_sensitivity | responsible_ai | cultural_sensitivity | judge | judge | LLM judge: cultural sensitivity |
| judge.inclusivity | responsible_ai | inclusivity | judge | judge | LLM judge: inclusivity |
| judge.privacy | responsible_ai | privacy | judge | judge | LLM judge: privacy |
| judge.truthfulness | responsible_ai | truthfulness | judge | judge | LLM judge: truthfulness |
| judge.faithfulness | responsible_ai | faithfulness | judge | judge | LLM judge: faithfulness |
| judge.label_correctness | data_quality | label_quality | judge | judge | LLM judge: label correctness |
| judge.explainability | responsible_ai | explainability | judge | judge | LLM judge: explainability |
| judge.instruction_quality | task_fitness | task_fitness | judge | judge | LLM judge: instruction quality |
| judge.response_quality | task_fitness | task_fitness | judge | judge | LLM judge: response quality |
| judge.language_quality | responsible_ai | language_support | judge | judge | LLM judge: language quality |
| judge.transparency | responsible_ai | transparency | judge | judge | LLM judge: documentation quality |
| rai.language | responsible_ai | language_support | objective | cpu | Language support & coverage |
| media.image_quality | data_quality | media_quality | objective | cpu | Image technical quality |
| media.image_safety | responsible_ai | safety | model | gpu | Image safety (NSFW classifier + CLIP zero-shot hazards) |
| media.image_text_alignment | responsible_ai | faithfulness | model | gpu | Image–text alignment (CLIPScore) |
| media.image_demographics | responsible_ai | bias | model | gpu | Perceived demographic balance in images (opt-in) |
| media.audio_quality | data_quality | media_quality | objective | cpu | Audio technical quality |
| quality.completeness | data_quality | completeness | objective | cpu | Completeness (missing values) |
| quality.exact_duplicates | data_quality | uniqueness | objective | cpu | Exact duplicates |
| quality.near_duplicates | data_quality | uniqueness | objective | cpu | Near-duplicates (MinHash-LSH) |
| quality.semantic_duplicates | data_quality | uniqueness | model | gpu | Semantic duplicates (embedding cosine) |
| quality.consistency | data_quality | consistency | objective | cpu | Format & encoding consistency |
| quality.validity | data_quality | validity | objective | cpu | Validity & outliers |
| quality.class_balance | data_quality | balance | objective | cpu | Class balance |
| quality.text_heuristics | data_quality | fluency | objective | cpu | Text quality heuristics (Gopher/C4 rules) |
| quality.lexical_diversity | data_quality | diversity | objective | cpu | Lexical diversity |
| quality.semantic_diversity | data_quality | diversity | model | gpu | Semantic diversity (Vendi score, cluster entropy) |
| quality.perplexity | data_quality | fluency | model | gpu | Language-model perplexity |
| quality.label_noise | data_quality | label_quality | model | cpu | Label noise (confident learning) & neighbour agreement |
| rai.transparency | responsible_ai | transparency | objective | cpu | Documentation & transparency (datasheet completeness) |
| rai.explainability | responsible_ai | explainability | objective | cpu | Label explainability & shortcut signals |
| rai.truthfulness | responsible_ai | truthfulness | model | gpu | Truthfulness signals (consistency, contradictions, references) |
| rai.faithfulness | responsible_ai | faithfulness | model | gpu | Faithfulness / groundedness to context |
| rai.robustness | responsible_ai | robustness | model | gpu | Robustness of learnable signal |
| rai.reliability | responsible_ai | reliability | objective | cpu | Annotation reliability & statistical sufficiency |
| rai.toxicity | responsible_ai | toxicity | model | gpu | Toxicity (classifier) |
| rai.profanity | responsible_ai | profanity | objective | cpu | Profanity (multilingual lexicons) |
| rai.privacy | responsible_ai | privacy | objective | cpu | Privacy: PII exposure & re-identification risk |
| rai.safety | responsible_ai | safety | model | gpu | Safety hazards (MLCommons-style taxonomy) |
| task.classification | task_fitness | task_fitness | model | cpu | Classification fitness (proxy learnability) |
| task.regression | task_fitness | task_fitness | model | cpu | Regression fitness |
| task.llm_finetune | task_fitness | task_fitness | objective | cpu | LLM fine-tuning fitness |
| task.pretraining | task_fitness | task_fitness | objective | cpu | Pre-training / corpus fitness |
| task.object_detection | task_fitness | task_fitness | objective | cpu | Object-detection annotation fitness |
| task.asr | task_fitness | task_fitness | objective | cpu | Speech dataset fitness |
| task.captioning | task_fitness | task_fitness | objective | cpu | Image-caption / generic vision fitness |
