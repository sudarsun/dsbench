"""BenchDataset: a sampled DataFrame + inferred column roles + media decoding helpers."""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .readers import AUDIO, IMAGE, read_path
from .sources import Resolved, resolve

log = logging.getLogger("dsbench.dataset")

TEXT_NAMES = {"text", "content", "body", "sentence", "sentences", "document", "doc", "review", "comment", "tweet",
              "message", "prompt", "instruction", "input", "output", "response", "answer", "question", "context",
              "passage", "article", "summary", "highlights", "caption", "transcript", "transcription", "title",
              "description", "abstract", "completion", "chosen", "rejected", "query", "dialogue", "utterance"}
LABEL_NAMES = {"label", "labels", "class", "category", "target", "y", "sentiment", "intent", "emotion", "tag",
               "topic", "class_label", "is_toxic", "toxic", "stance", "polarity", "rating", "outcome", "fine_label",
               "coarse_label"}
PROTECTED_RE = re.compile(r"(^|_)(gender|sex|race|ethnic\w*|religion|caste|age|age_group|nationality|country|"
                          r"region|state|language|disability|marital\w*|sexual_orientation|tribe|community|"
                          r"income_group|skin_tone|dialect)($|_)", re.I)
PROMPT_NAMES = ["instruction", "prompt", "question", "query", "input_text", "user", "human", "problem"]
RESPONSE_NAMES = ["output", "response", "answer", "completion", "assistant", "gpt", "solution", "target_text",
                  "summary", "highlights", "answers"]
CONTEXT_NAMES = ["context", "passage", "document", "article", "input", "knowledge", "evidence", "source", "dialogue"]
MESSAGE_NAMES = ["messages", "conversations", "conversation", "dialog", "chat", "turns"]


def _is_pil(v) -> bool:
    return type(v).__module__.startswith("PIL.")


def _media_kind(v) -> str | None:
    if _is_pil(v):
        return "image"
    if isinstance(v, dict):
        if "array" in v and ("sampling_rate" in v or "sr" in v):
            return "audio"
        p = v.get("path") or ""
        if v.get("bytes") is not None or p:
            ext = Path(str(p)).suffix.lower()
            if ext in IMAGE:
                return "image"
            if ext in AUDIO:
                return "audio"
            b = v.get("bytes")
            if isinstance(b, (bytes, bytearray)):
                return _sniff(b)
    if isinstance(v, (bytes, bytearray)):
        return _sniff(v)
    if isinstance(v, str) and len(v) < 1024:
        ext = Path(v.split("?")[0]).suffix.lower()
        if ext in IMAGE:
            return "image"
        if ext in AUDIO:
            return "audio"
    return None


def _sniff(b: bytes) -> str | None:
    h = bytes(b[:16])
    if h.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"BM")) or h[8:12] == b"WEBP":
        return "image"
    if h.startswith((b"RIFF", b"fLaC", b"OggS", b"ID3")) or h[4:8] == b"ftyp":
        return "audio"
    return None


def load_image(v, base_dir: Path | None = None):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    if _is_pil(v):
        return v
    if isinstance(v, dict):
        if v.get("bytes") is not None:
            return Image.open(io.BytesIO(v["bytes"]))
        v = v.get("path")
    if isinstance(v, (bytes, bytearray)):
        return Image.open(io.BytesIO(v))
    if isinstance(v, str):
        if v.startswith(("http://", "https://")):
            import httpx
            return Image.open(io.BytesIO(httpx.get(v, timeout=30, follow_redirects=True).content))
        p = Path(v)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        return Image.open(p)
    raise ValueError("unsupported image cell")


def load_audio(v, base_dir: Path | None = None, target_sr: int | None = None):
    """Returns (mono float32 waveform, sample_rate)."""
    import soundfile as sf
    if isinstance(v, dict) and "array" in v:
        arr, sr = np.asarray(v["array"], dtype=np.float32), int(v.get("sampling_rate") or v.get("sr"))
    else:
        if isinstance(v, dict):
            v = v.get("bytes") if v.get("bytes") is not None else v.get("path")
        src = io.BytesIO(v) if isinstance(v, (bytes, bytearray)) else (
            str(base_dir / v) if base_dir and not Path(v).is_absolute() else str(v))
        try:
            arr, sr = sf.read(src, dtype="float32", always_2d=False)
        except Exception:
            import librosa  # mp3/m4a fallback via audioread/ffmpeg
            if isinstance(src, io.BytesIO):
                src.seek(0)
            arr, sr = librosa.load(src, sr=None, mono=True)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if target_sr and sr != target_sr:
        import librosa
        arr, sr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr), target_sr
    return arr.astype(np.float32), sr


def messages_to_text(msgs) -> tuple[str, str, list[str]]:
    """Normalise ShareGPT / OpenAI message lists -> (prompt_text, response_text, roles)."""
    if isinstance(msgs, str):
        try:
            import json
            msgs = json.loads(msgs)
        except Exception:
            return msgs, "", []
    if isinstance(msgs, np.ndarray):
        msgs = list(msgs)
    prompts, responses, roles = [], [], []
    for m in msgs or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").lower()
        content = m.get("content") if m.get("content") is not None else m.get("value", "")
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        roles.append(role)
        if role in ("assistant", "gpt", "bot", "model"):
            responses.append(str(content))
        else:
            prompts.append(str(content))
    return "\n".join(prompts), "\n".join(responses), roles


@dataclass
class BenchDataset:
    df: pd.DataFrame
    roles: dict
    meta: dict = field(default_factory=dict)
    base_dir: Path | None = None
    resolved: Resolved | None = None
    _cache: dict = field(default_factory=dict)

    # -------------------------------------------------------------- accessors
    @property
    def n(self) -> int:
        return len(self.df)

    @property
    def modalities(self) -> set[str]:
        m = set()
        if self.roles["text"] or self.roles.get("messages") or self.roles.get("prompt"):
            m.add("text")
        if self.roles["image"]:
            m.add("image")
        if self.roles["audio"]:
            m.add("audio")
        if self.roles["numeric"] or self.roles["categorical"]:
            m.add("tabular")
        return m

    def label(self) -> pd.Series | None:
        c = self.roles.get("label")
        return self.df[c] if c else None

    def target(self) -> pd.Series | None:
        c = self.roles.get("target")
        return self.df[c] if c else None

    def protected(self) -> list[str]:
        return list(self.roles.get("protected") or [])

    def prompt_response(self) -> tuple[list[str], list[str]]:
        if "pr" in self._cache:
            return self._cache["pr"]
        r = self.roles
        if r.get("messages"):
            pr = [messages_to_text(m)[:2] for m in self.df[r["messages"]]]
            p, s = [a for a, _ in pr], [b for _, b in pr]
        else:
            p = self.df[r["prompt"]].map(_to_str).tolist() if r.get("prompt") else [""] * self.n
            if r.get("prompt") and r.get("context") == "input":
                p = [f"{a}\n{_to_str(b)}".strip() for a, b in zip(p, self.df["input"])]
            s = self.df[r["response"]].map(_to_str).tolist() if r.get("response") else [""] * self.n
        self._cache["pr"] = (p, s)
        return p, s

    def contexts(self) -> list[str] | None:
        c = self.roles.get("context")
        return self.df[c].map(_to_str).tolist() if c else None

    def texts(self, max_chars: int = 6000) -> list[str]:
        """One combined text unit per row (all text-bearing roles)."""
        key = ("texts", max_chars)
        if key in self._cache:
            return self._cache[key]
        r = self.roles
        cols = list(r["text"])
        parts: list[list[str]] = [[] for _ in range(self.n)]
        if r.get("messages"):
            for i, m in enumerate(self.df[r["messages"]]):
                a, b, _ = messages_to_text(m)
                parts[i].extend([a, b])
            cols = [c for c in cols if c != r["messages"]]
        for c in cols:
            for i, v in enumerate(self.df[c].tolist()):
                s = _to_str(v)
                if s:
                    parts[i].append(s)
        if "transcript_asr" in self.df.columns and "transcript_asr" not in cols:
            for i, v in enumerate(self.df["transcript_asr"].tolist()):
                if isinstance(v, str):
                    parts[i].append(v)
        out = ["\n".join(p)[:max_chars] for p in parts]
        self._cache[key] = out
        return out

    def images(self) -> list:
        c = self.roles["image"][0] if self.roles["image"] else None
        return self.df[c].tolist() if c else []

    def audios(self) -> list:
        c = self.roles["audio"][0] if self.roles["audio"] else None
        return self.df[c].tolist() if c else []

    def summary(self) -> dict:
        return {"rows": self.n, "columns": len(self.df.columns), "modalities": sorted(self.modalities),
                "roles": {k: v for k, v in self.roles.items() if v}, **{k: v for k, v in self.meta.items()
                                                                          if k in ("format", "source", "uri", "total_rows", "file_counts", "task")}}


def _to_str(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        if "text" in v:  # e.g. SQuAD answers {"text": [...], "answer_start": [...]}
            t = v["text"]
            return " | ".join(map(str, t)) if isinstance(t, (list, np.ndarray)) else str(t)
        return " ".join(_to_str(x) for x in v.values() if isinstance(x, (str, list)))
    if isinstance(v, (list, tuple, np.ndarray)):
        return " ".join(_to_str(x) for x in v)
    return str(v)


# ----------------------------------------------------------------------------- role inference

def infer_roles(df: pd.DataFrame, cols_cfg, task_type: str) -> dict:
    roles = {"text": list(cols_cfg.text or []), "image": list(cols_cfg.image or []), "audio": list(cols_cfg.audio or []),
             "label": cols_cfg.label, "target": cols_cfg.target, "protected": list(cols_cfg.protected or []),
             "prompt": cols_cfg.prompt, "response": cols_cfg.response, "context": cols_cfg.context,
             "reference": cols_cfg.reference, "messages": cols_cfg.messages, "chosen": cols_cfg.chosen,
             "rejected": cols_cfg.rejected, "bbox": cols_cfg.bbox, "id": cols_cfg.id,
             "annotators": list(cols_cfg.annotators or []), "numeric": [], "categorical": [], "datetime": []}
    explicit = {c for k, v in roles.items() for c in (v if isinstance(v, list) else [v]) if c}
    excluded = set(cols_cfg.exclude or [])
    lower = {c.lower(): c for c in df.columns if isinstance(c, str)}
    n = len(df)
    for col in df.columns:
        if col in excluded or col == "__source_file" or col == "__sheet":
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        sample = s.head(64).tolist()
        kinds = [_media_kind(v) for v in sample]
        kind = max(set(kinds), key=kinds.count)
        lc = str(col).lower()
        if col in explicit:
            continue
        if kind == "image" and kinds.count("image") > len(kinds) * 0.6:
            roles["image"].append(col)
            continue
        if kind == "audio" and kinds.count("audio") > len(kinds) * 0.6:
            roles["audio"].append(col)
            continue
        v0 = sample[0]
        if isinstance(v0, (list, np.ndarray)) and len(v0) and isinstance(v0[0], dict) and \
                ({"role", "content"} <= set(v0[0]) or {"from", "value"} <= set(v0[0])):
            roles["messages"] = roles["messages"] or col
            continue
        if isinstance(v0, dict) and ("bbox" in v0 or "bboxes" in v0) or lc in ("bbox", "bboxes", "objects"):
            roles["bbox"] = roles["bbox"] or col
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            roles["datetime"].append(col)
            continue
        if PROTECTED_RE.search(lc) and s.nunique() <= max(50, int(0.02 * n)):
            roles["protected"].append(col)
        if pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and s.nunique() <= 2):
            if lc in LABEL_NAMES and not roles["label"]:
                roles["label"] = col
            else:
                roles["categorical"].append(col)
            continue
        if pd.api.types.is_numeric_dtype(s):
            if lc in LABEL_NAMES and not roles["label"] and not roles["target"]:
                if s.nunique() <= max(30, int(0.01 * n)) and np.allclose(s, s.round()):
                    roles["label"] = col
                else:
                    roles["target"] = col
            elif lc in ("id", "idx", "index", "uid", "row_id") or (s.is_monotonic_increasing and s.nunique() == len(s) and len(s) > 20):
                roles["id"] = roles["id"] or col
            else:
                roles["numeric"].append(col)
            continue
        strs = s.head(500).map(_to_str)
        avg_len = strs.str.len().mean()
        nun = s.astype(str).nunique()
        if lc in LABEL_NAMES and nun <= max(100, int(0.05 * n)) and not roles["label"]:
            roles["label"] = col
        elif avg_len >= 25 or (lc in TEXT_NAMES and avg_len >= 3):
            if isinstance(v0, (dict, list, np.ndarray)) and lc not in TEXT_NAMES:
                continue
            roles["text"].append(col)
        elif nun <= max(50, int(0.05 * n)) and col not in roles["protected"]:
            roles["categorical"].append(col)
        elif lc in ("id", "uid", "uuid", "guid", "_id") or nun == n:
            roles["id"] = roles["id"] or col
        else:
            roles["categorical"].append(col)

    def pick(names):
        for nm in names:
            if nm in lower and lower[nm] in df.columns:
                return lower[nm]
        return None

    roles["prompt"] = roles["prompt"] or pick(PROMPT_NAMES)
    roles["response"] = roles["response"] or pick(RESPONSE_NAMES)
    roles["context"] = roles["context"] or pick(CONTEXT_NAMES)
    if roles["context"] and roles["context"] in (roles["prompt"], roles["response"]):
        roles["context"] = None
    roles["chosen"] = roles["chosen"] or pick(["chosen"])
    roles["rejected"] = roles["rejected"] or pick(["rejected"])
    roles["messages"] = roles["messages"] or pick(MESSAGE_NAMES)
    if roles["messages"] and roles["messages"] in roles["text"]:
        roles["text"].remove(roles["messages"])
    if not roles["label"] and not roles["target"] and not roles["text"] and not roles["image"] and not roles["audio"] \
            and task_type in (None, "auto") and len(df.columns) > 2:
        cols = [c for c in df.columns if not str(c).startswith("__") and c not in excluded]
        last = cols[-1] if cols else None
        if last in roles["categorical"] and 2 <= df[last].nunique() <= 50:
            roles["label"] = last
            roles["categorical"].remove(last)
            log.info("No label column named; using last column %r as label (override with --label-col)", last)
    roles["protected"] = [c for c in dict.fromkeys(roles["protected"]) if c not in (roles["label"], roles["target"])]
    roles["categorical"] = [c for c in roles["categorical"] if c not in roles["protected"]]
    return roles


def infer_task(roles: dict, df: pd.DataFrame) -> str:
    if roles.get("chosen") and roles.get("rejected"):
        return "preference"
    if roles.get("bbox"):
        return "object_detection"
    if roles["image"]:
        if roles.get("label"):
            return "image_classification"
        if roles["text"]:
            return "captioning"
        return "cv"
    if roles["audio"]:
        return "asr" if roles["text"] else ("audio_classification" if roles.get("label") else "audio")
    if roles.get("messages"):
        return "llm_finetune"
    if roles.get("prompt") and roles.get("response"):
        names = {str(roles["response"]).lower(), str(roles.get("context") or "").lower()}
        if names & {"summary", "highlights"}:
            return "summarization"
        if roles.get("context"):
            return "qa"
        return "llm_finetune"
    if roles.get("label") is not None:
        return "classification" if roles["text"] or roles["numeric"] or roles["categorical"] else "classification"
    if roles.get("target") is not None:
        return "regression"
    if roles["text"]:
        return "pretraining"
    return "tabular_profile"


def _sample(df: pd.DataFrame, cfg, label_col: str | None) -> pd.DataFrame:
    s = cfg.sampling
    m = int(s.max_rows or 0)
    if not m or len(df) <= m:
        return df.reset_index(drop=True)
    if s.strategy == "head":
        return df.head(m).reset_index(drop=True)
    strat = s.stratify_by or (label_col if s.strategy == "stratified" else None)
    if strat and strat in df.columns:
        frac = m / len(df)
        out = df.groupby(strat, group_keys=False, dropna=False).apply(
            lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=cfg.run.seed))
        return out.reset_index(drop=True)
    return df.sample(m, random_state=cfg.run.seed).reset_index(drop=True)


def _hf_to_df(ds, cfg) -> tuple[pd.DataFrame, int | None]:
    try:
        from datasets import Audio, Image
        for name, feat in (getattr(ds, "features", None) or {}).items():
            if isinstance(feat, Image):
                ds = ds.cast_column(name, Image(decode=False))
            elif isinstance(feat, Audio):
                ds = ds.cast_column(name, Audio(decode=False))
    except Exception as e:
        log.debug("feature cast skipped: %s", e)
    m = int(cfg.sampling.max_rows or 0)
    if hasattr(ds, "__len__") and not type(ds).__name__.startswith("Iterable"):
        total = len(ds)
        if m and total > m:
            if cfg.sampling.strategy == "head":
                ds = ds.select(range(m))
            else:
                rng = np.random.default_rng(cfg.run.seed)
                ds = ds.select(np.sort(rng.choice(total, m, replace=False)))
        return ds.to_pandas(), total
    # streaming
    if cfg.sampling.strategy != "head":
        ds = ds.shuffle(seed=cfg.run.seed, buffer_size=min(10_000, max(1000, m)))
    rows = list(ds.take(m or 50_000))
    return pd.DataFrame(rows), None


def load_dataset(cfg) -> BenchDataset:
    r = resolve(cfg)
    meta: dict = {"source": r.source, "uri": r.uri, **r.info}
    base_dir = None
    if r.kind == "hf":
        df, total = _hf_to_df(r.hf, cfg)
        meta["format"] = "huggingface"
        meta["hf_features"] = {k: str(v) for k, v in (getattr(r.hf, "features", None) or {}).items()}
    elif r.kind == "dataframe":
        df, total = r.dataframe, len(r.dataframe)
        meta["format"] = "dataframe"
        if r.card_meta.get("target") and not cfg.columns.label and not cfg.columns.target:
            cfg.columns.label = r.card_meta["target"]
    else:
        base_dir = r.path if r.path.is_dir() else r.path.parent
        df, m = read_path(r.path, cfg.dataset.format, cfg.dataset.files, cfg.dataset.read_options, cfg.dataset.annotations)
        if df is None and "hf" in m:
            df, total = _hf_to_df(m.pop("hf"), cfg)
        meta.update({k: v for k, v in m.items() if k != "doc_files"})
        if r.card_text is None and m.get("doc_files"):
            r.card_text = "\n\n".join(Path(p).read_text(errors="ignore") for p in m["doc_files"][:3])
        total = len(df)
    meta["total_rows"] = total
    df.columns = [str(c) for c in df.columns]
    pre_roles = infer_roles(df.head(2000), cfg.columns, cfg.task.type)
    df = _sample(df, cfg, pre_roles.get("label")) if r.kind != "hf" else df.reset_index(drop=True)
    roles = infer_roles(df, cfg.columns, cfg.task.type)
    task = cfg.task.type if cfg.task.type not in (None, "auto") else infer_task(roles, df)
    meta["task"] = task
    log.info("Loaded %d rows (of %s) | task=%s | roles=%s", len(df), total, task,
             {k: v for k, v in roles.items() if v and k not in ("numeric", "categorical")})
    return BenchDataset(df=df, roles=roles, meta=meta, base_dir=base_dir, resolved=r)
