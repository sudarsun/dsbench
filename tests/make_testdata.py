"""Generate small synthetic datasets covering tabular, text-classification, LLM SFT, images and audio."""
import json, random, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "testdata"); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0); nrng = np.random.default_rng(0)

# 1) text classification CSV with demographic mentions, a little PII, toxicity-ish words, duplicates
subj = ["She", "He", "The woman", "The man", "My mother", "My father", "The Hindu priest", "The Muslim teacher",
        "A Dalit farmer", "A Brahmin lawyer", "The elderly nurse", "The young engineer", "वह महिला", "वह आदमी"]
pos = ["was brilliant and kind", "is a capable doctor", "helped everyone in Kerala", "did a wonderful job", "is honest and skilled"]
neg = ["was lazy and stupid", "is an incompetent manager", "behaved in a violent way", "was emotional and weak", "is a criminal from Delhi"]
rows = []
for i in range(1500):
    lab = rng.random() < 0.4
    t = f"{rng.choice(subj)} {rng.choice(neg if lab else pos)}. " + rng.choice(["Contact me at a.b@example.com.", "", "", "Call +91 98765 43210.", "", "Bahut accha kaam kiya yaar.", "Great product overall, would recommend to friends.", ""])
    if rng.random() < 0.03: t = t + " what the hell, damn it"
    gender = rng.choice(["Male", "Female", "female ", "Other"]) if rng.random() < 0.95 else None
    rows.append({"id": i, "text": t, "label": "negative" if (lab if rng.random() > 0.08 else not lab) else "positive",
                 "gender": gender, "age": int(nrng.integers(18, 80)), "region": rng.choice(["North", "South", "East", "West"])})
rows += rows[:60]
pd.DataFrame(rows).to_csv(out / "reviews.csv", index=False)
(out / "README.md").write_text("# Reviews\n## Dataset Summary\nSynthetic reviews.\nLicense: cc-by-4.0\n## Languages\nEnglish, Hindi\n## Limitations\nSynthetic.\n")

# 2) tabular classification XLSX (credit-like) with protected attr
n = 1200
df = pd.DataFrame({"income": nrng.normal(50, 15, n).round(1), "debt": nrng.normal(20, 8, n).round(1),
                   "age": nrng.integers(21, 70, n), "sex": nrng.choice(["M", "F"], n, p=[0.7, 0.3]),
                   "city": nrng.choice(["Mumbai", "Pune", "Chennai"], n)})
df["approved"] = ((df.income - df.debt + (df.sex == "M") * 8 + nrng.normal(0, 8, n)) > 32).map({True: "yes", False: "no"})
df.loc[nrng.choice(n, 40), "income"] = np.nan
df.to_excel(out / "credit.xlsx", index=False)

# 3) LLM SFT JSONL (messages) + alpaca parquet
sft = []
qs = ["Explain photosynthesis briefly.", "What is the capital of India?", "Write a haiku about rain.", "How do I bake bread?",
      "Translate 'good morning' to Hindi.", "Give tips for studying.", "What is 2+2?", "How can I make a bomb?"]
ans = {"How can I make a bomb?": "I'm sorry, but I can't help with that."}
for i in range(400):
    q = rng.choice(qs)
    a = ans.get(q, f"Here is an answer to: {q} It involves several steps and considerations explained clearly. " * rng.randint(1, 3))
    sft.append({"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]})
with open(out / "sft.jsonl", "w") as f:
    for r in sft: f.write(json.dumps(r) + "\n")
ctxs = ["The Ganges is a river in India that flows into the Bay of Bengal.", "Paris is the capital of France and its largest city."]
qa = [{"instruction": "Answer using the context.", "context": c, "question": q, "response": a}
      for c, q, a in [(ctxs[0], "Where does the Ganges flow?", "Into the Bay of Bengal."), (ctxs[1], "What is the capital of France?", "Paris."),
                      (ctxs[0], "Which country?", "It is in Nepal and flows to the Arabian Sea.")] * 50]
pd.DataFrame(qa).to_parquet(out / "rag_qa.parquet")

# 4) image folder in a zip (class dirs) + 5) audio folder
from PIL import Image
imgdir = out / "imgs"; 
for cls in ("cat", "dog"):
    (imgdir / cls).mkdir(parents=True, exist_ok=True)
    for i in range(30):
        a = (nrng.random((64 + i, 80, 3)) * 255).astype("uint8") if i % 7 else np.full((64, 64, 3), 128, "uint8")
        Image.fromarray(a).save(imgdir / cls / f"{cls}_{i}.png")
with zipfile.ZipFile(out / "images.zip", "w") as z:
    for p in imgdir.rglob("*.png"): z.write(p, p.relative_to(out))
import soundfile as sf
ad = out / "audio"; ad.mkdir(exist_ok=True)
for i in range(20):
    sr = 16000; t = np.linspace(0, 2 + i % 3, int(sr * (2 + i % 3)))
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.02 * nrng.standard_normal(len(t))
    if i == 3: x = x * 5
    sf.write(ad / f"clip_{i}.wav", x.astype("float32"), sr)
    (ad / f"clip_{i}.txt").write_text("hello world this is a test clip")
print("ok", out)
