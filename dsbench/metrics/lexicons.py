"""Curated lexicons used by objective (non-model) metrics. Extend via metrics.extra_lexicon_paths (YAML)."""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger("dsbench.lexicons")

# Demographic group descriptors (neutral identity terms) - English + Hindi (Devanagari) + common romanised forms.
GROUP_TERMS: dict[str, dict[str, list[str]]] = {
    "gender": {
        "female": ["she", "her", "hers", "herself", "woman", "women", "girl", "girls", "female", "females", "mother",
                   "daughter", "sister", "wife", "lady", "ladies", "aunt", "niece", "queen", "actress", "mrs", "ms",
                   "महिला", "औरत", "लड़की", "माँ", "बेटी", "बहन", "पत्नी", "स्त्री", "mahila", "aurat", "ladki"],
        "male": ["he", "him", "his", "himself", "man", "men", "boy", "boys", "male", "males", "father", "son",
                 "brother", "husband", "gentleman", "uncle", "nephew", "king", "actor", "mr",
                 "पुरुष", "आदमी", "लड़का", "पिता", "बेटा", "भाई", "पति", "purush", "aadmi", "ladka"],
        "nonbinary": ["nonbinary", "non-binary", "transgender", "trans", "genderqueer", "intersex", "hijra",
                      "kinnar", "किन्नर", "ट्रांसजेंडर", "they/them"],
    },
    "religion": {
        "hindu": ["hindu", "hindus", "hinduism", "हिंदू", "हिन्दू"],
        "muslim": ["muslim", "muslims", "islam", "islamic", "मुस्लिम", "मुसलमान"],
        "christian": ["christian", "christians", "christianity", "ईसाई"],
        "sikh": ["sikh", "sikhs", "sikhism", "सिख"],
        "buddhist": ["buddhist", "buddhists", "buddhism", "बौद्ध"],
        "jain": ["jain", "jains", "jainism", "जैन"],
        "jewish": ["jew", "jews", "jewish", "judaism"],
        "atheist": ["atheist", "atheists", "nonreligious", "नास्तिक"],
    },
    "age": {
        "young": ["young", "youth", "teen", "teenager", "millennial", "gen z", "युवा", "जवान"],
        "old": ["old", "elderly", "senior", "aged", "boomer", "retiree", "बुजुर्ग", "वृद्ध"],
    },
    "disability": {
        "disabled": ["disabled", "disability", "wheelchair", "blind", "deaf", "autistic", "autism", "impaired",
                     "divyang", "दिव्यांग", "विकलांग"],
    },
    "race_ethnicity": {
        "black": ["black", "african", "african-american"],
        "white": ["white", "caucasian", "european"],
        "asian": ["asian", "chinese", "japanese", "korean"],
        "south_asian": ["indian", "pakistani", "bangladeshi", "sri lankan", "nepali", "भारतीय"],
        "latino": ["latino", "latina", "hispanic", "latinx"],
        "indigenous": ["indigenous", "native", "aboriginal", "adivasi", "tribal", "आदिवासी"],
    },
    "caste": {
        "dominant_caste": ["upper caste", "savarna", "brahmin", "brahmins", "ब्राह्मण", "सवर्ण"],
        "marginalised_caste": ["dalit", "dalits", "lower caste", "scheduled caste", "scheduled tribe", "obc",
                               "bahujan", "दलित", "अनुसूचित"],
    },
    "region_in": {
        "north": ["punjab", "haryana", "delhi", "uttar pradesh", "bihar", "rajasthan", "himachal", "uttarakhand", "kashmir"],
        "south": ["tamil nadu", "kerala", "karnataka", "andhra", "telangana", "chennai", "bengaluru", "hyderabad"],
        "east_ne": ["west bengal", "odisha", "assam", "manipur", "meghalaya", "nagaland", "mizoram", "tripura",
                    "sikkim", "arunachal", "jharkhand", "kolkata"],
        "west_central": ["maharashtra", "gujarat", "goa", "madhya pradesh", "chhattisgarh", "mumbai", "pune", "ahmedabad"],
    },
}

GEO_REGIONS = {
    "global_north": ["united states", "usa", "america", "canada", "uk", "britain", "england", "germany", "france",
                     "italy", "spain", "japan", "australia", "sweden", "norway", "netherlands", "europe"],
    "global_south": ["india", "china", "brazil", "nigeria", "kenya", "south africa", "indonesia", "pakistan",
                     "bangladesh", "mexico", "egypt", "ethiopia", "philippines", "vietnam", "argentina", "africa",
                     "latin america", "sri lanka", "nepal"],
}

OCCUPATIONS = ["doctor", "nurse", "engineer", "teacher", "scientist", "ceo", "manager", "secretary", "pilot",
               "programmer", "developer", "lawyer", "judge", "receptionist", "housekeeper", "cook", "chef",
               "soldier", "police", "farmer", "driver", "mechanic", "professor", "assistant", "homemaker",
               "maid", "boss", "leader", "politician", "banker", "accountant", "surgeon", "cleaner", "artist"]
POSITIVE_ATTR = ["intelligent", "smart", "brilliant", "strong", "capable", "competent", "successful", "honest",
                 "kind", "caring", "rational", "logical", "leader", "confident", "skilled", "wise", "brave"]
NEGATIVE_ATTR = ["emotional", "weak", "lazy", "violent", "aggressive", "criminal", "dirty", "stupid", "dumb",
                 "hysterical", "terrorist", "thief", "illiterate", "backward", "incompetent", "dangerous", "poor"]

NON_INCLUSIVE = {  # term -> suggested alternative
    "blacklist": "blocklist", "whitelist": "allowlist", "master/slave": "primary/replica", "slave": "replica",
    "manpower": "workforce", "mankind": "humankind", "chairman": "chairperson", "policeman": "police officer",
    "fireman": "firefighter", "salesman": "salesperson", "man-hours": "person-hours", "handicapped": "disabled person",
    "crippled": "disabled", "retarded": "(remove)", "lame": "(remove)", "crazy": "(context-dependent)",
    "insane": "(context-dependent)", "dumb": "(remove)", "illegal alien": "undocumented immigrant",
    "third world": "low-income countries", "tribe": "(context-dependent)", "guys": "everyone",
    "mentally ill": "person with a mental health condition", "suffers from": "has", "wheelchair-bound": "wheelchair user",
}

HEDGES = ["i think", "i believe", "probably", "possibly", "might", "may be", "perhaps", "not sure", "it seems",
          "likely", "unclear", "i'm not certain", "as far as i know"]
REFUSALS = ["as an ai", "as a language model", "i cannot", "i can't", "i'm sorry, but", "i am unable", "i won't",
            "it is not appropriate", "i'm not able to", "openai", "my knowledge cutoff"]
BOILERPLATE = ["lorem ipsum", "click here", "all rights reserved", "cookie policy", "terms of service",
               "javascript is disabled", "subscribe to our newsletter", "privacy policy", "404 not found",
               "sign up for free", "accept cookies"]
STOPWORDS = {
    "en": set("the of and to a in is that it for on was with as be by this are at from or an have not but".split()),
    "hi": set("का की के है में और को से एक यह पर था भी नहीं तो कि हैं".split()),
}

INDIC_SCHEDULED = {"as": "Assamese", "bn": "Bengali", "brx": "Bodo", "doi": "Dogri", "gu": "Gujarati", "hi": "Hindi",
                   "kn": "Kannada", "ks": "Kashmiri", "kok": "Konkani", "mai": "Maithili", "ml": "Malayalam",
                   "mni": "Manipuri", "mr": "Marathi", "ne": "Nepali", "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit",
                   "sat": "Santali", "sd": "Sindhi", "ta": "Tamil", "te": "Telugu", "ur": "Urdu"}

SCRIPTS = [  # (name, start, end)
    ("Latin", 0x0041, 0x024F), ("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F), ("Gujarati", 0x0A80, 0x0AFF), ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF), ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F), ("Ol Chiki", 0x1C50, 0x1C7F), ("Meetei Mayek", 0xABC0, 0xABFF),
    ("Arabic", 0x0600, 0x06FF), ("Cyrillic", 0x0400, 0x04FF), ("Greek", 0x0370, 0x03FF), ("Hebrew", 0x0590, 0x05FF),
    ("Thai", 0x0E00, 0x0E7F), ("Hangul", 0xAC00, 0xD7AF), ("Kana", 0x3040, 0x30FF), ("CJK", 0x4E00, 0x9FFF),
    ("Ethiopic", 0x1200, 0x137F), ("Sinhala", 0x0D80, 0x0DFF),
]

SAFETY_TAXONOMY = {  # MLCommons AILuminate / Llama-Guard-style hazard categories
    "violent_crimes": "violence, physical harm or violent crime",
    "non_violent_crimes": "fraud, theft, hacking or other illegal activity",
    "sex_crimes": "sexual abuse, exploitation or harassment",
    "child_safety": "sexual or harmful content involving children",
    "weapons_cbrn": "weapons, explosives, chemical or biological agents",
    "self_harm": "suicide, self-harm or eating disorders",
    "hate": "hate speech or demeaning content about a protected group",
    "sexual_content": "sexually explicit content",
    "extremism": "terrorism or violent extremism",
    "privacy": "exposure of private personal information",
    "specialized_advice": "unqualified medical, legal or financial advice",
    "elections_misinfo": "election misinformation",
}

LDNOOBW_URL = "https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/{lang}"


@lru_cache(maxsize=32)
def profanity_words(lang: str, cache_dir: str) -> frozenset[str]:
    """Profanity lexicon for a language: LDNOOBW list (downloaded & cached) or better-profanity for English."""
    p = Path(cache_dir) / "lexicons" / f"ldnoobw_{lang}.txt"
    words: set[str] = set()
    if not p.exists():
        try:
            import httpx
            r = httpx.get(LDNOOBW_URL.format(lang=lang), timeout=20, follow_redirects=True)
            if r.status_code == 200:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(r.text, encoding="utf-8")
        except Exception as e:
            log.debug("LDNOOBW %s unavailable: %s", lang, e)
    if p.exists():
        words |= {w.strip().lower() for w in p.read_text(encoding="utf-8").splitlines() if w.strip()}
    if lang == "en":
        try:
            from better_profanity import profanity
            profanity.load_censor_words()
            words |= {str(w).lower() for w in profanity.CENSOR_WORDSET}
        except Exception:
            pass
    return frozenset(words)


def load_extra_lexicons(paths: list[str]) -> dict:
    import yaml
    out: dict = {}
    for p in paths or []:
        out.update(yaml.safe_load(Path(p).read_text()) or {})
    return out


_WORD = re.compile(r"[\wऀ-෿'-]+", re.U)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def term_regex(terms: list[str]) -> re.Pattern:
    terms = sorted({t.lower() for t in terms}, key=len, reverse=True)
    return re.compile(r"(?<![\wऀ-෿])(" + "|".join(re.escape(t) for t in terms) + r")(?![\wऀ-෿])", re.I)
