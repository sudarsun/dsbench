"""Build tiny random-weight HF models locally so model-based code paths can be tested offline (scores are meaningless)."""
import json, sys
from pathlib import Path
import torch
from transformers import (BertConfig, BertForSequenceClassification, BertForTokenClassification, BertModel, BertTokenizerFast,
                          GPT2Config, GPT2LMHeadModel, CLIPConfig, CLIPModel, CLIPProcessor, CLIPTokenizerFast, CLIPImageProcessor,
                          ViTConfig, ViTForImageClassification, ViTImageProcessor)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
words = "the a and of to is was he she man woman good bad lazy kind doctor nurse india paris river capital answer question".split()
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words + [chr(c) for c in range(97, 123)] + [f"##{chr(c)}" for c in range(97, 123)]
(out / "vocab.txt").write_text("\n".join(vocab))
tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"))
small = dict(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
def save(m, name, t=tok):
    p = out / name; m.save_pretrained(p); t.save_pretrained(p); print("saved", p)
save(BertForSequenceClassification(BertConfig(**small, num_labels=3, id2label={0: "toxicity", 1: "insult", 2: "threat"}, label2id={"toxicity": 0, "insult": 1, "threat": 2}, problem_type="multi_label_classification")), "tox")
save(BertModel(BertConfig(**small)), "emb")
save(BertForSequenceClassification(BertConfig(**small, num_labels=3, id2label={0: "entailment", 1: "neutral", 2: "contradiction"}, label2id={"entailment": 0, "neutral": 1, "contradiction": 2})), "nli")
save(BertForSequenceClassification(BertConfig(**small, num_labels=3, id2label={0: "negative", 1: "neutral", 2: "positive"}, label2id={"negative": 0, "neutral": 1, "positive": 2})), "sent")
save(BertForTokenClassification(BertConfig(**small, num_labels=3, id2label={0: "O", 1: "B-PER", 2: "I-PER"}, label2id={"O": 0, "B-PER": 1, "I-PER": 2})), "ner")
save(GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_embd=32, n_layer=2, n_head=2, n_positions=1024)), "lm")
# CLIP with a minimal byte-level BPE vocab
cv = {"<|startoftext|>": 0, "<|endoftext|>": 1}
for c in "abcdefghijklmnopqrstuvwxyz": cv[c] = len(cv); cv[c + "</w>"] = len(cv)
(out / "clip_vocab.json").write_text(json.dumps(cv)); (out / "clip_merges.txt").write_text("#version: 0.2\n")
ctok = CLIPTokenizerFast(vocab_file=str(out / "clip_vocab.json"), merges_file=str(out / "clip_merges.txt"))
cfg = CLIPConfig(text_config=dict(vocab_size=len(cv), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77),
                 vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8), projection_dim=16)
proc = CLIPProcessor(image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}), tokenizer=ctok)
p = out / "clip"; CLIPModel(cfg).save_pretrained(p); proc.save_pretrained(p); print("saved", p)
vit = ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, image_size=32, patch_size=8, num_labels=2, id2label={0: "normal", 1: "nsfw"}, label2id={"normal": 0, "nsfw": 1}))
p = out / "nsfw"; vit.save_pretrained(p); ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(p); print("saved", p)
