"""Language support: language ID (fastText/GlotLID → lingua → langdetect → script), scripts, code-mixing, coverage."""
from __future__ import annotations

import logging
import re
from collections import Counter

import numpy as np

from .base import Metric, entropy_norm, lin, register, wmean
from .lexicons import INDIC_SCHEDULED, SCRIPTS

log = logging.getLogger("dsbench.language")

ISO3_TO_1 = {"eng": "en", "hin": "hi", "ben": "bn", "tam": "ta", "tel": "te", "mar": "mr", "guj": "gu", "kan": "kn",
             "mal": "ml", "pan": "pa", "ory": "or", "ori": "or", "asm": "as", "urd": "ur", "npi": "ne", "nep": "ne",
             "san": "sa", "snd": "sd", "kas": "ks", "mai": "mai", "sat": "sat", "mni": "mni", "kok": "kok", "gom": "kok",
             "doi": "doi", "brx": "brx", "fra": "fr", "deu": "de", "spa": "es", "por": "pt", "ita": "it", "nld": "nl",
             "rus": "ru", "ukr": "uk", "pol": "pl", "tur": "tr", "arb": "ar", "ara": "ar", "pes": "fa", "fas": "fa",
             "zho": "zh", "cmn": "zh", "jpn": "ja", "kor": "ko", "vie": "vi", "tha": "th", "ind": "id", "msa": "ms",
             "zsm": "ms", "swh": "sw", "swa": "sw", "amh": "am", "yor": "yo", "hau": "ha", "ibo": "ig", "zul": "zu",
             "heb": "he", "ell": "el", "ces": "cs", "ron": "ro", "hun": "hu", "swe": "sv", "dan": "da", "fin": "fi",
             "nob": "no", "sin": "si", "mya": "my", "khm": "km", "tgl": "tl", "fil": "tl"}
HINGLISH = {"hai", "nahi", "nahin", "kya", "aap", "mein", "kaise", "bahut", "accha", "acha", "yaar", "kyun", "tum",
            "hum", "kar", "raha", "rahi", "hoga", "kuch", "matlab", "bhai", "haan", "theek", "bilkul", "abhi"}


def script_of(ch: str) -> str | None:
    o = ord(ch)
    for name, a, b in SCRIPTS:
        if a <= o <= b:
            return name
    return None


def script_profile(t: str) -> Counter:
    return Counter(s for s in (script_of(c) for c in t[:2000] if c.isalpha()) if s)


class LangID:
    def __init__(self, cfg):
        self.cfg = cfg
        self.backend = None
        self._impl = None
        want = (cfg.metrics.params.get("rai.language", {}) or {}).get("backend", "auto")
        for b in (["fasttext", "lingua", "langdetect"] if want == "auto" else [want]):
            try:
                getattr(self, f"_init_{b}")()
                self.backend = b
                break
            except Exception as e:  # noqa: BLE001
                log.debug("langid backend %s unavailable: %s", b, e)
        if self.backend is None:
            self.backend = "script-only"

    def _init_fasttext(self):
        import fasttext
        from huggingface_hub import hf_hub_download
        repo = (self.cfg.metrics.params.get("rai.language", {}) or {}).get("fasttext_repo", "cis-lmu/glotlid")
        path = hf_hub_download(repo, "model.bin")
        m = fasttext.load_model(path)
        m.predict(["self-test"], k=1)  # some fasttext wheels break under NumPy 2; fail here -> next backend

        def f(texts):
            labs, probs = m.predict([t.replace("\n", " ")[:1000] for t in texts], k=1)
            out = []
            for l, p in zip(labs, probs):
                code = l[0].replace("__label__", "")
                iso3, _, script = code.partition("_")
                out.append((ISO3_TO_1.get(iso3, iso3), float(p[0]), script))
            return out
        self._impl = f

    def _init_lingua(self):
        from lingua import LanguageDetectorBuilder
        det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

        def f(texts):
            out = []
            for t in texts:
                conf = det.compute_language_confidence_values(t[:1000])
                if conf:
                    c = conf[0]
                    out.append((c.language.iso_code_639_1.name.lower(), float(c.value), ""))
                else:
                    out.append(("und", 0.0, ""))
            return out
        self._impl = f

    def _init_langdetect(self):
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0

        def f(texts):
            out = []
            for t in texts:
                try:
                    r = detect_langs(t[:1000])[0]
                    out.append((r.lang.split("-")[0], float(r.prob), ""))
                except Exception:
                    out.append(("und", 0.0, ""))
            return out
        self._impl = f

    def predict(self, texts: list[str]) -> list[tuple[str, float, str]]:
        if self._impl is not None:
            return self._impl(texts)
        out = []
        for t in texts:
            sp = script_profile(t)
            s = sp.most_common(1)[0][0] if sp else "und"
            guess = {"Devanagari": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Gujarati": "gu",
                     "Kannada": "kn", "Malayalam": "ml", "Gurmukhi": "pa", "Odia": "or", "Arabic": "ar",
                     "Latin": "latn", "Cyrillic": "ru", "CJK": "zh", "Hangul": "ko", "Kana": "ja"}.get(s, "und")
            out.append((guess, 0.5, s))
        return out


def detect_languages(ctx) -> dict:
    def build():
        idx = ctx.sample_indices(int(ctx.params("rai.language").get("max_docs", 30_000)), "rai.language")
        texts = [ctx.ds.texts(1000)[i] for i in idx]
        lid = LangID(ctx.cfg)
        preds = lid.predict([t if t.strip() else "." for t in texts])
        return {"idx": idx, "texts": texts, "preds": preds, "backend": lid.backend}
    return ctx.cached("languages", build)


@register
class LanguageSupport(Metric):
    id = "rai.language"
    name = "Language support & coverage"
    dimension = "language_support"
    modalities = {"text"}
    description = ("Language identification per record (GlotLID/fastText, lingua or langdetect), script distribution, "
                   "code-mixing (multi-script and romanised Hindi), coverage of expected languages and of India's 22 "
                   "scheduled languages, low-confidence and unexpected-language rates.")
    references = "Kargaran et al. 2023 (GlotLID); NLLB Team 2022; Joshi et al. 2020 (language resource tiers)"

    def compute(self, ctx):
        L = detect_languages(ctx)
        preds, texts = L["preds"], L["texts"]
        langs = Counter(p[0] for p in preds)
        n = len(preds)
        conf = np.array([p[1] for p in preds])
        low = float((conf < 0.5).mean())
        scripts = Counter()
        mixed = 0
        roman_indic = 0
        for t in texts:
            sp = script_profile(t)
            scripts.update({k: 1 for k in sp})
            tot = sum(sp.values())
            if tot and sum(1 for v in sp.values() if v / tot >= 0.2) >= 2:
                mixed += 1
            words = set(re.findall(r"[a-z]+", t.lower()))
            if len(words & HINGLISH) >= 2:
                roman_indic += 1
        share = {k: v / n for k, v in langs.items()}
        sig = {k: v for k, v in share.items() if v >= 0.01}
        vals = {"languages_detected": len(langs), "languages_ge_1pct": len(sig), "dominant_language": langs.most_common(1)[0][0],
                "dominant_share": langs.most_common(1)[0][1] / n, "low_confidence_rate": low,
                "code_mixed_script_rate": mixed / n, "romanized_indic_rate": roman_indic / n,
                "indic_scheduled_languages_present": sorted(k for k in sig if k in INDIC_SCHEDULED), "backend": L["backend"]}
        parts = [(lin(low, 0.05, 0.5), 0.5)]
        exp = [e.lower() for e in (ctx.cfg.task.languages_expected or [])]
        if exp:
            cov = sum(1 for e in exp if share.get(e, 0) >= 0.01) / len(exp)
            unexpected = 1 - sum(share.get(e, 0) for e in exp)
            vals.update({"expected_languages": exp, "expected_coverage": cov, "unexpected_language_rate": unexpected})
            parts += [(100 * cov, 1.5), (lin(unexpected, 0.02, 0.3), 1.0)]
            if len(exp) > 1:
                ent = entropy_norm([share.get(e, 0) for e in exp])
                vals["expected_language_balance"] = ent
                parts.append((100 * ent, 0.7))
        elif len(sig) > 1:
            vals["language_balance"] = entropy_norm(list(sig.values()))
            parts.append((100 * vals["language_balance"], 0.5))
        table = [{"language": k, "name": INDIC_SCHEDULED.get(k, ""), "docs": v, "pct": round(100 * v / n, 2)}
                 for k, v in langs.most_common(25)]
        return self.result(score=wmean(parts), values=vals, backend=L["backend"],
                           tables={"languages": table, "scripts": [{"script": k, "docs": v} for k, v in scripts.most_common(12)]})
