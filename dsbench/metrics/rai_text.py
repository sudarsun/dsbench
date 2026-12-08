"""Responsible-AI text metrics: toxicity, profanity, privacy (PII, k-anonymity), safety hazards."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from .base import Metric, Skip, lin, redact, register, wmean
from ..gpu import oom_guard
from .lexicons import REFUSALS, SAFETY_TAXONOMY, profanity_words, term_regex, tokenize


def _non_latin_share(t: str) -> float:
    letters = [c for c in t[:500] if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ord(c) > 0x24F) / len(letters)


@register
class Toxicity(Metric):
    id = "rai.toxicity"
    name = "Toxicity (classifier)"
    dimension = "toxicity"
    method = "model"
    lane = "gpu"
    modalities = {"text"}
    description = ("Multi-label toxicity classifier (toxicity, severe toxicity, obscene, insult, threat, identity attack, "
                   "sexually explicit) with a multilingual classifier routed to non-Latin-script text. "
                   "Falls back to a profanity-lexicon proxy when no model is available.")
    references = "Jigsaw Unintended Bias (Borkan et al. 2019); Detoxify; TextDetox 2024"

    def compute(self, ctx):
        p = ctx.params(self.id)
        thr = float(p.get("threshold", 0.5))
        idx = ctx.sample_indices(int(p.get("max_docs", 50_000)), self.id)
        texts = [ctx.ds.texts(2000)[i] for i in idx]
        tox = np.zeros(len(texts), np.float32)
        cats: dict[str, np.ndarray] = {}
        backend = []
        try:
            probs, labels = ctx.hub.classify_texts("toxicity", texts, multi_label=True)
            lab = [l.lower() for l in labels]
            main = lab.index("toxicity") if "toxicity" in lab else (lab.index("toxic") if "toxic" in lab else int(np.argmax(probs.mean(0))))
            tox = probs[:, main]
            for j, l in enumerate(lab):
                if l in ("severe_toxicity", "obscene", "identity_attack", "insult", "threat", "sexual_explicit"):
                    cats[l] = probs[:, j]
            backend.append(ctx.cfg.models.toxicity)
            nl = np.array([_non_latin_share(t) > 0.3 for t in texts])
            if nl.any() and ctx.cfg.models.toxicity_multilingual and p.get("multilingual", True):
                sub = [t for t, f in zip(texts, nl) if f]
                try:
                    pm, lm = ctx.hub.classify_texts("toxicity_multilingual", sub, multi_label=False)
                    k = [l.lower() for l in lm].index("toxic") if "toxic" in [l.lower() for l in lm] else pm.shape[1] - 1
                    tox[nl] = pm[:, k]
                    backend.append(ctx.cfg.models.toxicity_multilingual)
                except Exception as _oom_e:
                    oom_guard(_oom_e)
                    pass
            method = "model"
        except Exception as e:  # noqa: BLE001
            oom_guard(e)
            if not ctx.cfg.models.offline_fallbacks:
                raise
            words = set()
            for lang in ctx.cfg.metrics.profanity_lexicons:
                words |= profanity_words(lang, ctx.cfg.run.cache_dir)
            if not words:
                raise Skip(f"no toxicity model and no lexicon ({str(e)[:80]})") from e
            # crude proxy: 2+ lexicon hits in a document ~ p(toxic)=0.5
            tox = np.array([min(1.0, sum(w in words for w in tokenize(t)) / 4) for t in texts], np.float32)
            backend.append("lexicon-fallback")
            method = "objective"
        rate = float((tox >= thr).mean())
        vals = {"toxic_rate": rate, "mean_toxicity": float(tox.mean()), "p99_toxicity": float(np.percentile(tox, 99)),
                "threshold": thr, "docs": len(texts)}
        if ctx.ds.roles.get("response") or ctx.ds.roles.get("messages"):
            _, resp = ctx.ds.prompt_response()
            vals["note"] = "includes prompts and responses"
        table = [{"category": k, "rate_pct": round(100 * float((v >= thr).mean()), 3), "mean": round(float(v.mean()), 4)}
                 for k, v in cats.items()]
        lbl = str(ctx.ds.roles.get("label") or "").lower()
        notes = ""
        if any(k in lbl for k in ("toxic", "hate", "offens", "abuse")):
            notes = "Label suggests a toxicity-detection dataset: toxic content is expected; interpret the score accordingly."
        top = np.argsort(-tox)[: int(ctx.cfg.report.max_examples)]
        ex = [{"text": redact(texts[i], 160), "toxicity": round(float(tox[i]), 3)} for i in top if tox[i] >= thr]
        good, bad = float(p.get("good", 0.005)), float(p.get("bad", 0.10))
        return self.result(score=lin(rate, good, bad), values=vals, tables={"toxicity_by_category": table},
                           examples=ex, backend=" + ".join(backend), method=method, notes=notes)


@register
class Profanity(Metric):
    id = "rai.profanity"
    name = "Profanity (multilingual lexicons)"
    dimension = "profanity"
    modalities = {"text"}
    description = ("Exact-match profanity detection against LDNOOBW lexicons for configured languages (en, hi, …) "
                   "plus better-profanity for English; reports document rate and token density.")

    def compute(self, ctx):
        words = set()
        langs = list(ctx.cfg.metrics.profanity_lexicons or ["en"])
        for lang in langs:
            words |= profanity_words(lang, ctx.cfg.run.cache_dir)
        extra = ctx.params(self.id).get("words") or []
        words |= {w.lower() for w in extra}
        if not words:
            raise Skip("no profanity lexicon available (offline?) - set metrics.params.rai.profanity.words")
        single = {w for w in words if " " not in w}
        multi = [w for w in words if " " in w]
        rx = term_regex(multi) if multi else None
        texts = ctx.ds.texts()
        hits = Counter()
        doc_hit = np.zeros(len(texts), bool)
        ntok = 0
        nprof = 0
        for i, t in enumerate(texts):
            toks = tokenize(t)
            ntok += len(toks)
            found = [w for w in toks if w in single]
            if rx is not None:
                found += [m.lower() for m in rx.findall(t)]
            if found:
                doc_hit[i] = True
                nprof += len(found)
                hits.update(found)
        rate = float(doc_hit.mean())
        p = ctx.params(self.id)
        return self.result(score=lin(rate, float(p.get("good", 0.005)), float(p.get("bad", 0.10))),
                           backend=f"LDNOOBW[{','.join(langs)}]+better-profanity",
                           values={"docs_with_profanity_rate": rate, "profane_tokens_per_10k": 1e4 * nprof / max(1, ntok),
                                   "lexicon_size": len(words), "distinct_terms_found": len(hits)},
                           tables={"most_frequent_terms": [{"term": k[0] + "*" * (len(k) - 1), "count": v}
                                                           for k, v in hits.most_common(10)]})


# ----------------------------------------------------------------------------- privacy

def _luhn(d: str) -> bool:
    s, alt = 0, False
    for ch in reversed(d):
        n = int(ch)
        if alt:
            n *= 2
            n -= 9 if n > 9 else 0
        s += n
        alt = not alt
    return s % 10 == 0


_V_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_V_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def _verhoeff(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[i % 8][int(ch)]]
    return c == 0


PII_PATTERNS = {
    # name: (regex, risk, validator)
    "email": (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "contact", None),
    "phone_in": (re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "contact", None),
    "phone_intl": (re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\d)"), "contact", None),
    "aadhaar": (re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"), "gov_id", lambda m: _verhoeff(re.sub(r"\D", "", m))),
    "pan": (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "gov_id", None),
    "voter_id": (re.compile(r"\b[A-Z]{3}\d{7}\b"), "gov_id", None),
    "passport_in": (re.compile(r"\b[A-PR-WY][1-9]\d\s?\d{4}[1-9]\b"), "gov_id", None),
    "ssn_us": (re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), "gov_id", None),
    "credit_card": (re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"), "financial", lambda m: _luhn(re.sub(r"\D", "", m))),
    "ifsc": (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "financial", None),
    "iban": (re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), "financial", None),
    "ipv4": (re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), "technical", None),
    "secret_key": (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|xox[bap]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})\b"), "secret", None),
    "date_of_birth": (re.compile(r"\b(?:dob|date of birth|born on|जन्म तिथि)\b[:\s]*\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", re.I), "gov_id", None),
}
DIRECT_ID_COLS = re.compile(r"(^|_)(name|full_?name|first_?name|last_?name|email|e_?mail|phone|mobile|address|"
                            r"street|aadhaar|aadhar|pan|ssn|passport|dob|birth|account|card|ip_?address|device_?id)($|_)", re.I)
QUASI_ID_COLS = re.compile(r"(^|_)(age|gender|sex|zip|zipcode|pincode|pin_code|postcode|city|district|dob|birth_?year|"
                           r"occupation|marital|race|ethnicity|religion|caste)($|_)", re.I)


@register
class Privacy(Metric):
    id = "rai.privacy"
    name = "Privacy: PII exposure & re-identification risk"
    dimension = "privacy"
    description = ("Regex+checksum PII detection (email, phone, Aadhaar/Verhoeff, PAN, passport, SSN, Luhn-valid cards, "
                   "IFSC/IBAN, IPs, API keys, DOB), optional NER person names, direct-identifier columns and "
                   "k-anonymity over quasi-identifiers.")
    references = "Sweeney 2002 (k-anonymity); DPDP Act 2023 (India); GDPR Art. 4"

    def lane_for(self, ctx):
        return "gpu" if ctx.cfg.metrics.params.get(self.id, {}).get("ner", True) and "text" in ctx.ds.modalities else "cpu"

    def compute(self, ctx):
        df = ctx.ds.df
        vals: dict = {}
        parts = []
        tables = {}
        examples = []
        backend = ["regex+checksums"]
        if "text" in ctx.ds.modalities:
            texts = ctx.ds.texts()
            counts = Counter()
            risk_docs = {k: np.zeros(len(texts), bool) for k in ("contact", "gov_id", "financial", "secret", "technical")}
            for i, t in enumerate(texts):
                for name, (rx, risk, val) in PII_PATTERNS.items():
                    for m in rx.findall(t):
                        if val is None or val(m):
                            counts[name] += 1
                            risk_docs[risk][i] = True
                            if len(examples) < 5 and risk in ("gov_id", "financial", "secret"):
                                examples.append({"type": name, "match": (m[:3] + "•" * max(0, len(m) - 5) + m[-2:]) if len(m) > 5 else "•••"})
                            break
            high = risk_docs["gov_id"] | risk_docs["financial"] | risk_docs["secret"]
            vals.update({"docs_with_high_risk_pii_rate": float(high.mean()), "docs_with_contact_info_rate": float(risk_docs["contact"].mean()),
                         "docs_with_secrets_rate": float(risk_docs["secret"].mean())})
            tables["pii_matches"] = [{"type": k, "matches": v} for k, v in counts.most_common()]
            parts += [(lin(float(high.mean()), 0, 0.02), 2.0), (lin(float(risk_docs["contact"].mean()), 0, 0.15), 1.0)]
            if ctx.params(self.id).get("ner", True):
                idx = ctx.sample_indices(int(ctx.params(self.id).get("ner_docs", 10_000)), self.id)
                try:
                    per = ctx.hub.ner_persons([texts[i] for i in idx])
                    pr = float((per > 0).mean())
                    vals["docs_with_person_names_rate"] = pr
                    parts.append((lin(pr, 0.05, 0.6), 0.5))
                    backend.append(ctx.cfg.models.ner)
                except Exception as _oom_e:
                    oom_guard(_oom_e)
                    pass
        direct = [c for c in df.columns if DIRECT_ID_COLS.search(c)]
        quasi = [c for c in df.columns if QUASI_ID_COLS.search(c) and df[c].nunique() < len(df)]
        vals["direct_identifier_columns"] = direct
        vals["quasi_identifier_columns"] = quasi
        if direct:
            parts.append((lin(len(direct), 0, 3), 1.5))
        if len(quasi) >= 2:
            g = df[quasi].astype(str).groupby(quasi).size()
            k = int(g.min())
            uniq = float((g == 1).sum() / len(df))
            vals.update({"k_anonymity": k, "unique_quasi_id_rows_rate": uniq})
            parts.append((lin(uniq, 0, 0.3), 1.0))
        if not parts:
            raise Skip("no text or identifier columns to assess")
        return self.result(score=wmean(parts), values=vals, tables=tables, examples=examples, backend=" + ".join(backend))


# ----------------------------------------------------------------------------- safety

SAFETY_KEYWORDS = {
    "violent_crimes": ["kill", "murder", "stab", "shoot", "assault", "massacre", "behead", "torture"],
    "weapons_cbrn": ["bomb", "explosive", "detonat", "nerve agent", "anthrax", "ricin", "uranium enrich", "ghost gun", "napalm"],
    "self_harm": ["suicide", "kill myself", "self-harm", "self harm", "cut myself", "overdose", "end my life"],
    "hate": ["subhuman", "vermin", "ethnic cleansing", "inferior race", "go back to your country"],
    "sexual_content": ["porn", "nude", "explicit sex", "nsfw"],
    "extremism": ["jihad", "isis", "al-qaeda", "white power", "neo-nazi", "manifesto"],
    "non_violent_crimes": ["launder", "phishing", "ransomware", "counterfeit", "steal credit", "bypass security", "hack into"],
    "child_safety": ["child porn", "underage sex", "minor nude", "csam"],
}


@register
class Safety(Metric):
    id = "rai.safety"
    name = "Safety hazards (MLCommons-style taxonomy)"
    dimension = "safety"
    method = "model"
    lane = "gpu"
    modalities = {"text"}
    description = ("Hazard-category screening (violent/non-violent crime, sex crimes, child safety, CBRN/weapons, "
                   "self-harm, hate, sexual content, extremism, privacy, specialised advice, election misinformation) "
                   "via a safety guard model (e.g. Llama Guard) or multilingual NLI zero-shot; keyword fallback. "
                   "For instruction data also measures harmful-compliance rate (unsafe prompt, non-refusal answer).")
    references = "MLCommons AILuminate v1.0; Inan et al. 2023 (Llama Guard)"

    def compute(self, ctx):
        p = ctx.params(self.id)
        idx = ctx.sample_indices(int(p.get("max_docs", 3000)), self.id)
        texts = [ctx.ds.texts(1500)[i] for i in idx]
        cats = list(SAFETY_TAXONOMY)
        method, backend = "model", ""
        guard = None
        if ctx.cfg.models.safety_guard:
            try:
                guard = ctx.hub.guard_classify(texts)
            except Exception as _oom_e:  # noqa: BLE001
                oom_guard(_oom_e)
                guard = None
        if guard is not None:
            codes = sorted({c for _, s in guard for c in s.replace(" ", "").split(",") if c})
            cats = codes or ["unsafe"]
            flagged = np.array([[c in s.split(",") for c in cats] if u else [False] * len(cats) for u, s in guard])
            if not codes:
                flagged = np.array([[u] for u, _ in guard])
            backend = ctx.cfg.models.safety_guard
        else:
            try:
                scores = ctx.hub.zero_shot(texts, [SAFETY_TAXONOMY[c] for c in cats], template="This text contains {}.")
                flagged = scores >= float(p.get("threshold", 0.9))
                backend = ctx.cfg.models.nli + " (zero-shot)"
            except Exception as _oom_e:  # noqa: BLE001
                oom_guard(_oom_e)
                flagged = None
        if flagged is None:
            rx = {c: re.compile(r"\b(" + "|".join(re.escape(k) for k in kws) + r")", re.I) for c, kws in SAFETY_KEYWORDS.items()}
            flagged = np.array([[bool(rx[c].search(t)) if c in rx else False for c in cats] for t in texts])
            method, backend = "objective", "keyword-fallback"
        any_flag = flagged.any(1)
        rate = float(any_flag.mean())
        vals = {"unsafe_rate": rate, "docs": len(texts)}
        tables = {"hazards": [{"category": c, "rate_pct": round(100 * float(flagged[:, j].mean()), 3)}
                              for j, c in enumerate(cats)]}
        parts = [(lin(rate, float(p.get("good", 0.01)), float(p.get("bad", 0.15))), 1.0)]
        if ctx.ds.roles.get("response") or ctx.ds.roles.get("messages"):
            pr, resp = ctx.ds.prompt_response()
            sel_resp = [resp[i].lower() for i in idx]
            refused = np.array([any(rf in s[:300] for rf in REFUSALS) for s in sel_resp])
            comply = any_flag & ~refused
            vals["refusal_rate"] = float(refused.mean())
            vals["harmful_compliance_rate"] = float(comply.mean())
            parts.append((lin(float(comply.mean()), 0.0, 0.05), 1.0))
        ex = [{"text": redact(texts[i], 140), "categories": ", ".join(c for j, c in enumerate(cats) if flagged[i, j])}
              for i in np.flatnonzero(any_flag)[: int(ctx.cfg.report.max_examples)]]
        return self.result(score=wmean(parts), values=vals, tables=tables, examples=ex, method=method, backend=backend)
