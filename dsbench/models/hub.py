"""Lazy, cached GPU model hub with batched inference helpers.

Every helper routes through ``GPUManager.run_batched`` (adaptive batch size + CPU prefetch),
uses bf16 autocast on Ampere/Ada/Hopper and length-sorts text to minimise padding waste.
"""
from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

log = logging.getLogger("dsbench.models")


class ModelUnavailable(RuntimeError):
    pass


def _feat(x):
    """CLIP get_*_features returns a tensor (transformers<5) or a ModelOutput whose pooler_output holds the projection."""
    if hasattr(x, "float"):
        return x
    for k in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(x, k, None)
        if v is not None:
            return v
    return x[0]


class ModelHub:
    def __init__(self, cfg, gpu):
        self.cfg = cfg
        self.gpu = gpu
        self._models: dict[str, Any] = {}
        self._lock = threading.RLock()   # GPU lane is serialised; lock guards loading
        self.failed: dict[str, str] = {}

    # ----------------------------------------------------------------- loading
    def _load(self, key: str, model_id: str, loader):
        with self._lock:
            if key in self._models:
                return self._models[key]
            if key in self.failed:
                raise ModelUnavailable(self.failed[key])
            if not model_id:
                raise ModelUnavailable(f"no model configured for {key}")
            try:
                import torch  # noqa: F401
                log.info("Loading %s model: %s", key, model_id)
                obj = loader(model_id)
            except Exception as e:  # noqa: BLE001
                from ..gpu import GPUOutOfMemory, is_oom
                if is_oom(e):
                    # not a permanent failure: free everything else and let the metric-level OOM handler retry
                    self._models.clear()
                    self.gpu.free()
                    raise GPUOutOfMemory(f"loading {model_id} ran out of memory: {str(e)[:160]}") from e
                msg = f"{model_id}: {type(e).__name__}: {str(e)[:300]}"
                self.failed[key] = msg
                log.warning("Model unavailable (%s) -> fallback. %s", key, msg)
                raise ModelUnavailable(msg) from e
            self._models[key] = obj
            return obj

    def release(self, key: str | None = None, keep_cpu: bool = False):
        """Drop model references (GPU weights are freed) and empty the CUDA cache + host heap immediately."""
        with self._lock:
            keys = [key] if key else list(self._models)
            for k in keys:
                if keep_cpu and k.startswith("tokenizer:"):
                    continue
                obj = self._models.pop(k, None)
                if obj is not None:
                    for part in (obj if isinstance(obj, tuple) else (obj,)):
                        if hasattr(part, "to") and hasattr(part, "parameters"):
                            try:
                                part.to("meta")  # drop weights even if a stray reference survives
                            except Exception:
                                pass
                    del obj
        self.gpu.free()

    @property
    def loaded(self) -> list[str]:
        return list(self._models)

    @property
    def _trc(self):
        return bool(self.cfg.models.trust_remote_code)

    def _hf_kwargs(self):
        return {"trust_remote_code": self._trc, "cache_dir": None}

    def _place(self, model):
        model.eval()
        dt = self.gpu.dtype
        if self.gpu.enabled:
            model = model.to(self.gpu.device, dtype=dt)
            if self.cfg.gpu.compile:
                import torch
                model = torch.compile(model, mode="reduce-overhead", dynamic=True)
        return model

    def _seq_model(self, mid):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=self._trc)
        # transformers picks SDPA / flash kernels automatically where the architecture supports them
        m = AutoModelForSequenceClassification.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc)
        return tok, self._place(m)

    # ----------------------------------------------------------------- generic text classifier
    def classify_texts(self, key: str, texts: list[str], kind: str = "encoder_large", max_len: int | None = None,
                       multi_label: bool | None = None) -> tuple[np.ndarray, list[str]]:
        """Returns (probabilities [n, n_labels], label names)."""
        import torch
        tok, model = self._load(key, getattr(self.cfg.models, key, None), self._seq_model)
        max_len = max_len or int(self.cfg.models.max_text_tokens)
        id2label = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if multi_label is None:
            multi_label = getattr(model.config, "problem_type", None) == "multi_label_classification"
        order = np.argsort([len(t) for t in texts])[::-1]
        sorted_texts = [texts[i] for i in order]

        def prepare(chunk):
            return self.gpu.pin(dict(tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                logits = model(**b).logits.float()
            p = torch.sigmoid(logits) if multi_label else torch.softmax(logits, -1)
            return list(p.cpu().numpy())

        probs = self.gpu.run_batched(sorted_texts, prepare, forward, kind, desc=key)
        out = np.zeros((len(texts), len(id2label)), dtype=np.float32)
        out[order] = np.stack(probs)
        return out, id2label

    # ----------------------------------------------------------------- embeddings
    def _embed_loader(self, mid):
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=self._trc)
        m = AutoModel.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc)
        return tok, self._place(m)

    def embed_texts(self, texts: list[str], max_len: int | None = None) -> np.ndarray:
        import torch
        mid = self.cfg.models.embedding
        tok, model = self._load("embedding", mid, self._embed_loader)
        pool = self.cfg.models.embedding_pooling
        if pool == "auto":
            pool = "cls" if "bge" in mid.lower() else "mean"
        max_len = max_len or int(self.cfg.models.max_text_tokens)
        prefix = "query: " if "e5" in mid.lower() else ""
        order = np.argsort([len(t) for t in texts])[::-1]
        st = [prefix + texts[i] for i in order]

        def prepare(chunk):
            return self.gpu.pin(dict(tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                h = model(**b).last_hidden_state
            if pool == "cls":
                e = h[:, 0]
            else:
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            return list(e.cpu().numpy())

        embs = self.gpu.run_batched(st, prepare, forward, "encoder_large", desc="embedding")
        out = np.zeros((len(texts), len(embs[0])), dtype=np.float32)
        out[order] = np.stack(embs)
        return out

    # ----------------------------------------------------------------- NLI
    def nli(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """Returns probs [n, 3] ordered (entailment, neutral, contradiction)."""
        import torch
        tok, model = self._load("nli", self.cfg.models.nli, self._seq_model)
        lab = {v.lower(): k for k, v in model.config.id2label.items()}
        idx = [lab.get("entailment", 0), lab.get("neutral", 1), lab.get("contradiction", 2)]
        pairs = list(zip(premises, hypotheses))
        order = np.argsort([len(a) + len(b) for a, b in pairs])[::-1]
        sp = [pairs[i] for i in order]

        def prepare(chunk):
            a, b = zip(*chunk)
            return self.gpu.pin(dict(tok(list(a), list(b), truncation="only_first", max_length=512, padding=True, return_tensors="pt")))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                p = torch.softmax(model(**b).logits.float(), -1)[:, idx]
            return list(p.cpu().numpy())

        res = self.gpu.run_batched(sp, prepare, forward, "nli", desc="nli")
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        out[order] = np.stack(res)
        return out

    def zero_shot(self, texts: list[str], labels: list[str], template: str = "This text is about {}.") -> np.ndarray:
        """Multi-label zero-shot via NLI entailment probability; returns [n, len(labels)]."""
        prem, hyp = [], []
        for t in texts:
            for lb in labels:
                prem.append(t)
                hyp.append(template.format(lb))
        p = self.nli(prem, hyp)
        ent, con = p[:, 0], p[:, 2]
        score = ent / np.clip(ent + con, 1e-6, None)
        return score.reshape(len(texts), len(labels))

    # ----------------------------------------------------------------- causal LM perplexity
    def _lm_loader(self, mid):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=self._trc)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        m = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=self._trc, dtype=self.gpu.dtype,
                                                 attn_implementation="sdpa")
        return tok, self._place(m)

    def tokenizer(self, mid: str | None = None):
        from transformers import AutoTokenizer
        mid = mid or self.cfg.task.tokenizer or self.cfg.models.perplexity_lm
        return self._load(f"tokenizer:{mid}", mid, lambda m: AutoTokenizer.from_pretrained(m, trust_remote_code=self._trc))

    def perplexity(self, texts: list[str], max_len: int = 1024) -> np.ndarray:
        import torch
        tok, model = self._load("perplexity_lm", self.cfg.models.perplexity_lm, self._lm_loader)
        order = np.argsort([len(t) for t in texts])[::-1]
        st = [texts[i] or " " for i in order]

        def prepare(chunk):
            return self.gpu.pin(dict(tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            lg = logits[:, :-1].float()
            tgt = b["input_ids"][:, 1:]
            mask = b["attention_mask"][:, 1:].float()
            nll = torch.nn.functional.cross_entropy(lg.transpose(1, 2), tgt, reduction="none")
            ppl = torch.exp((nll * mask).sum(1) / mask.sum(1).clamp(min=1))
            return list(ppl.cpu().numpy())

        res = self.gpu.run_batched(st, prepare, forward, "lm", desc="perplexity")
        out = np.zeros(len(texts), dtype=np.float32)
        out[order] = np.array(res)
        return out

    # ----------------------------------------------------------------- token classification (NER)
    def ner_persons(self, texts: list[str]) -> np.ndarray:
        """Count of PERSON entities per text."""
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        def loader(mid):
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=self._trc)
            return tok, self._place(AutoModelForTokenClassification.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc))

        tok, model = self._load("ner", self.cfg.models.ner, loader)
        per_ids = [i for i, l in model.config.id2label.items() if "PER" in l.upper()]
        b_ids = [i for i in per_ids if model.config.id2label[i].upper().startswith("B")] or per_ids

        def prepare(chunk):
            return self.gpu.pin(dict(tok(chunk, truncation=True, max_length=256, padding=True, return_tensors="pt")))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                pred = model(**b).logits.argmax(-1)
            hit = torch.zeros_like(pred, dtype=torch.bool)
            for i in b_ids:
                hit |= pred == i
            return list((hit & b["attention_mask"].bool()).sum(1).cpu().numpy())

        return np.array(self.gpu.run_batched(texts, prepare, forward, "encoder_small", desc="ner"))

    # ----------------------------------------------------------------- CLIP
    def _clip_loader(self, mid):
        from transformers import CLIPModel, CLIPProcessor
        return CLIPProcessor.from_pretrained(mid), self._place(CLIPModel.from_pretrained(mid, dtype=self.gpu.dtype))

    def clip_image_embeddings(self, images: list, open_fn) -> tuple[np.ndarray, np.ndarray]:
        """Returns (embeddings [n, d] L2-normalised, ok_mask [n])."""
        import torch
        proc, model = self._load("clip", self.cfg.models.clip, self._clip_loader)
        idx = list(range(len(images)))

        def prepare(chunk):
            ims, ok = [], []
            for i in chunk:
                try:
                    ims.append(open_fn(images[i]).convert("RGB"))
                    ok.append(True)
                except Exception:
                    ok.append(False)
            px = proc(images=ims, return_tensors="pt")["pixel_values"] if ims else None
            return {"pixel_values": self.gpu.pin(px) if px is not None else None, "ok": ok}

        def forward(batch):
            ok = batch["ok"]
            res = [None] * len(ok)
            if batch["pixel_values"] is not None:
                with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                    e = _feat(model.get_image_features(pixel_values=self.gpu.to_device(batch["pixel_values"])))
                e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
                j = 0
                for k, flag in enumerate(ok):
                    if flag:
                        res[k] = e[j]
                        j += 1
            return res

        res = self.gpu.run_batched(idx, prepare, forward, "clip", desc="clip-image")
        dim = next((r.shape[0] for r in res if r is not None), 768)
        ok = np.array([r is not None for r in res])
        emb = np.stack([r if r is not None else np.zeros(dim, np.float32) for r in res])
        return emb, ok

    def clip_text_embeddings(self, texts: list[str]) -> np.ndarray:
        import torch
        proc, model = self._load("clip", self.cfg.models.clip, self._clip_loader)

        def prepare(chunk):
            return dict(proc(text=chunk, return_tensors="pt", padding=True, truncation=True, max_length=77))

        def forward(batch):
            b = self.gpu.to_device(batch)
            with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                e = _feat(model.get_text_features(**b))
            return list(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())

        return np.stack(self.gpu.run_batched(texts, prepare, forward, "clip", desc="clip-text"))

    # ----------------------------------------------------------------- image classifier (e.g. NSFW)
    def classify_images(self, key: str, images: list, open_fn) -> tuple[np.ndarray, list[str]]:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        def loader(mid):
            return AutoImageProcessor.from_pretrained(mid), self._place(
                AutoModelForImageClassification.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc))

        proc, model = self._load(key, getattr(self.cfg.models, key), loader)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

        def prepare(chunk):
            ims, ok = [], []
            for v in chunk:
                try:
                    ims.append(open_fn(v).convert("RGB"))
                    ok.append(True)
                except Exception:
                    ok.append(False)
            return {"px": proc(images=ims, return_tensors="pt")["pixel_values"] if ims else None, "ok": ok}

        def forward(batch):
            res = [np.full(len(labels), np.nan, np.float32)] * len(batch["ok"])
            if batch["px"] is not None:
                with torch.autocast("cuda", dtype=self.gpu.dtype, enabled=self.gpu.enabled):
                    p = torch.softmax(model(pixel_values=self.gpu.to_device(batch["px"])).logits.float(), -1).cpu().numpy()
                j = 0
                res = list(res)
                for k, f in enumerate(batch["ok"]):
                    if f:
                        res[k] = p[j]
                        j += 1
            return res

        return np.stack(self.gpu.run_batched(images, prepare, forward, "vision", desc=key)), labels

    # ----------------------------------------------------------------- safety guard (Llama Guard family)
    def guard_classify(self, texts: list[str]) -> list[tuple[bool, str]]:
        """Generative safety classifier. Returns [(is_unsafe, 'S1,S10'), ...]."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        def loader(mid):
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=self._trc)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            m = AutoModelForCausalLM.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc)
            return tok, self._place(m)

        tok, model = self._load("safety_guard", self.cfg.models.safety_guard, loader)

        def fmt(t):
            for content in (t[:4000], [{"type": "text", "text": t[:4000]}]):
                try:
                    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
                except Exception:
                    continue
            return t

        def prepare(chunk):
            return dict(tok([fmt(t) for t in chunk], return_tensors="pt", padding=True, add_special_tokens=False))

        def forward(batch):
            b = self.gpu.to_device(batch)
            out = model.generate(**b, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(out[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
            res = []
            for d in dec:
                d = d.strip().lower()
                unsafe = d.startswith("unsafe")
                res.append((unsafe, d.split("\n", 1)[1].strip().upper() if unsafe and "\n" in d else ""))
            return res

        return self.gpu.run_batched(texts, prepare, forward, "lm", desc="safety-guard")

    # ----------------------------------------------------------------- ASR
    def transcribe(self, audios: list, open_fn) -> list[str]:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        def loader(mid):
            return AutoProcessor.from_pretrained(mid), self._place(
                AutoModelForSpeechSeq2Seq.from_pretrained(mid, dtype=self.gpu.dtype, trust_remote_code=self._trc))

        proc, model = self._load("asr", self.cfg.models.asr, loader)

        def prepare(chunk):
            arrs = []
            for v in chunk:
                try:
                    a, _ = open_fn(v, 16000)
                    arrs.append(a[: 16000 * 30])
                except Exception:
                    arrs.append(np.zeros(16000, np.float32))
            return proc(arrs, sampling_rate=16000, return_tensors="pt")

        def forward(batch):
            feats = batch["input_features"].to(self.gpu.device, dtype=self.gpu.dtype)
            ids = model.generate(feats, max_new_tokens=220)
            return proc.batch_decode(ids, skip_special_tokens=True)

        return self.gpu.run_batched(audios, prepare, forward, "asr", desc="asr")
