"""Format readers: tabular, semi-structured, documents, media folders, archives, COCO / YOLO."""
from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import tarfile
import zipfile
from pathlib import Path

import pandas as pd


def _is_textlike(s) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s.dtype)

log = logging.getLogger("dsbench.readers")

TABULAR = {".csv", ".tsv", ".tab", ".parquet", ".pq", ".json", ".jsonl", ".ndjson", ".xlsx", ".xlsm", ".xls",
           ".feather", ".arrow", ".ipc", ".orc", ".avro", ".xml", ".pkl", ".pickle", ".sav", ".dta", ".sas7bdat"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff", ".jfif", ".ppm", ".pgm"}
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".aiff", ".aif"}
DOCS = {".txt", ".md", ".rst", ".pdf", ".docx", ".html", ".htm", ".tex", ".srt", ".vtt"}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".7z")
COMPRESSED = {".gz", ".bz2", ".xz", ".zst"}
SKIP_DIRS = {".git", "__MACOSX", ".ipynb_checkpoints", "__pycache__", ".cache"}


def _ext(p: Path) -> str:
    suf = [s.lower() for s in p.suffixes]
    if len(suf) >= 2 and suf[-1] in COMPRESSED:
        return suf[-2]
    return suf[-1] if suf else ""


def is_archive(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith(ARCHIVES)


def extract_archive(p: Path) -> Path:
    out = p.parent / (p.name.split(".")[0] + "__extracted")
    if out.exists() and any(out.iterdir()):
        return out
    out.mkdir(parents=True, exist_ok=True)
    n = p.name.lower()
    base = out.resolve()

    def safe(target: Path):
        t = (out / target).resolve()
        if not str(t).startswith(str(base)):
            raise ValueError(f"Unsafe path in archive: {target}")

    if n.endswith(".zip"):
        with zipfile.ZipFile(p) as z:
            for m in z.namelist():
                safe(Path(m))
            z.extractall(out)
    elif n.endswith(".7z"):
        import py7zr  # optional
        with py7zr.SevenZipFile(p) as z:
            z.extractall(out)
    else:
        with tarfile.open(p) as t:
            for m in t.getmembers():
                safe(Path(m.name))
            try:
                t.extractall(out, filter="data")
            except TypeError:
                t.extractall(out)
    log.info("Extracted %s -> %s", p.name, out)
    return out


# ----------------------------------------------------------------------------- single-file readers

def _read_json_any(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_json(path, **kw)
    except ValueError:
        pass
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return pd.json_normalize(obj, max_level=1)
    if isinstance(obj, dict):
        # SQuAD-like or {"data": [...]} wrappers: take the largest list of records
        best = None
        for k, v in obj.items():
            if isinstance(v, list) and v and isinstance(v[0], dict) and (best is None or len(v) > len(best)):
                best = v
        if best is not None:
            return pd.json_normalize(best, max_level=1)
        return pd.json_normalize(obj)
    raise ValueError(f"Unsupported JSON layout in {path}")


def read_table(path: Path, fmt: str = "auto", read_options: dict | None = None) -> pd.DataFrame:
    ro = dict(read_options or {})
    e = fmt if fmt not in (None, "auto") else _ext(path)
    e = e if e.startswith(".") else "." + e
    if e in (".csv",):
        return pd.read_csv(path, low_memory=False, **({"on_bad_lines": "warn"} | ro))
    if e in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t", low_memory=False, **({"on_bad_lines": "warn"} | ro))
    if e in (".parquet", ".pq"):
        return pd.read_parquet(path, **ro)
    if e in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, **ro)
    if e == ".json":
        with open(path, "rb") as fh:
            head = fh.read(4096).lstrip()
        if head.startswith(b"["):
            return _read_json_any(path, **ro)
        try:
            return pd.read_json(path, lines=True, **ro)
        except ValueError:
            return _read_json_any(path, **ro)
    if e in (".xlsx", ".xlsm", ".xls"):
        sheets = pd.read_excel(path, sheet_name=ro.pop("sheet_name", None), **ro)
        if isinstance(sheets, dict):
            frames = [d for d in sheets.values() if len(d)]
            if len(frames) == 1:
                return frames[0]
            return pd.concat([d.assign(__sheet=n) for n, d in sheets.items() if len(d)], ignore_index=True)
        return sheets
    if e in (".feather",):
        return pd.read_feather(path, **ro)
    if e in (".arrow", ".ipc"):
        import pyarrow as pa
        try:
            return pa.ipc.open_file(path).read_all().to_pandas()
        except Exception:
            return pa.ipc.open_stream(path).read_all().to_pandas()
    if e == ".orc":
        return pd.read_orc(path, **ro)
    if e == ".avro":
        import fastavro
        with open(path, "rb") as f:
            return pd.DataFrame(list(fastavro.reader(f)))
    if e == ".xml":
        return pd.read_xml(path, **ro)
    if e in (".pkl", ".pickle"):
        raise ValueError("Refusing to unpickle untrusted data; convert to parquet first")
    if e == ".sav":
        return pd.read_spss(path)
    if e == ".dta":
        return pd.read_stata(path)
    if e == ".sas7bdat":
        return pd.read_sas(path)
    raise ValueError(f"Unsupported tabular format: {e}")


def read_document(path: Path) -> list[dict]:
    e = _ext(path)
    rows: list[dict] = []
    if e == ".pdf":
        from pypdf import PdfReader
        for i, page in enumerate(PdfReader(str(path)).pages):
            t = page.extract_text() or ""
            if t.strip():
                rows.append({"text": t, "__source_file": path.name, "page": i + 1})
        return rows
    if e == ".docx":
        import docx
        t = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        return [{"text": t, "__source_file": path.name}]
    t = path.read_text(encoding="utf-8", errors="replace")
    if e in (".html", ".htm"):
        t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
        t = re.sub(r"<[^>]+>", " ", t)
    return [{"text": t, "__source_file": path.name}]


def _split_single_text(rows: list[dict]) -> list[dict]:
    """A single big text file -> paragraphs (or lines if paragraphs are tiny)."""
    if len(rows) != 1:
        return rows
    t = rows[0]["text"]
    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    if len(paras) < 5:
        paras = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return [{"text": p, "__source_file": rows[0]["__source_file"]} for p in paras]


# ----------------------------------------------------------------------------- detection formats

def read_coco(ann_path: Path, image_root: Path | None) -> pd.DataFrame:
    coco = json.loads(Path(ann_path).read_text())
    cats = {c["id"]: c.get("name", str(c["id"])) for c in coco.get("categories", [])}
    by_img: dict = {}
    for a in coco.get("annotations", []):
        by_img.setdefault(a["image_id"], []).append(a)
    rows = []
    root = image_root or Path(ann_path).parent
    for im in coco.get("images", []):
        anns = by_img.get(im["id"], [])
        fp = root / im["file_name"]
        if not fp.exists():
            cands = list(root.rglob(Path(im["file_name"]).name))[:1]
            fp = cands[0] if cands else fp
        rows.append({
            "image": str(fp), "width": im.get("width"), "height": im.get("height"),
            "objects": {"bbox": [a["bbox"] for a in anns],  # xywh
                        "category": [cats.get(a["category_id"], str(a["category_id"])) for a in anns],
                        "iscrowd": [a.get("iscrowd", 0) for a in anns], "format": "xywh"},
        })
    return pd.DataFrame(rows)


def read_yolo(root: Path) -> pd.DataFrame:
    names = {}
    for y in list(root.glob("*.yaml")) + list(root.glob("*.yml")):
        try:
            import yaml
            meta = yaml.safe_load(y.read_text())
            n = meta.get("names", {})
            names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
            break
        except Exception:
            pass
    rows = []
    for img in root.rglob("*"):
        if img.suffix.lower() not in IMAGE:
            continue
        parts = list(img.parts)
        lab = None
        if "images" in parts:
            i = len(parts) - 1 - parts[::-1].index("images")
            lab = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if lab is None or not lab.exists():
            lab = img.with_suffix(".txt")
        bbox, cat = [], []
        if lab.exists():
            for ln in lab.read_text().splitlines():
                v = ln.split()
                if len(v) >= 5:
                    c = int(float(v[0]))
                    bbox.append([float(x) for x in v[1:5]])  # normalised cx, cy, w, h
                    cat.append(names.get(c, str(c)))
        rows.append({"image": str(img), "objects": {"bbox": bbox, "category": cat, "format": "yolo"},
                     "split": next((p for p in parts if p in ("train", "val", "valid", "test")), None)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- directory reader

def _walk(root: Path, pattern: str | None):
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in fns:
            if fn.startswith("."):
                continue
            p = Path(dp) / fn
            if pattern and not (fnmatch.fnmatch(str(p.relative_to(root)), pattern) or fnmatch.fnmatch(fn, pattern)):
                continue
            yield p


def _link_media(df: pd.DataFrame, media: dict[str, Path]) -> pd.DataFrame:
    """Turn columns that reference media files (by name, stem or relative path) into absolute paths."""
    if not media:
        return df
    by_name = {}
    for rel, p in media.items():
        by_name.setdefault(rel, p)
        by_name.setdefault(p.name, p)
        by_name.setdefault(p.stem, p)
    for col in df.columns:
        if not _is_textlike(df[col]):
            continue
        s = df[col].dropna().astype(str).head(200)
        if s.empty:
            continue
        hits = s.map(lambda v: v in by_name or v.lstrip("./") in by_name).mean()
        if hits > 0.6:
            df[col] = df[col].map(lambda v: str(by_name.get(str(v), by_name.get(str(v).lstrip("./"), v))) if pd.notna(v) else v)
            log.info("Linked media column %r to local files", col)
    return df


def read_directory(root: Path, fmt: str = "auto", pattern: str | None = None, read_options: dict | None = None,
                   annotations: str | None = None, max_files: int | None = None) -> tuple[pd.DataFrame, dict]:
    meta: dict = {"root": str(root)}
    if (root / "dataset_info.json").exists() and (root / "state.json").exists() or fmt == "hf_disk":
        from datasets import load_from_disk
        ds = load_from_disk(str(root))
        if hasattr(ds, "keys") and not hasattr(ds, "features"):
            ds = ds[list(ds.keys())[0]]
        meta["format"] = "hf_disk"
        return None, {**meta, "hf": ds}
    if annotations or fmt == "coco":
        ann = Path(annotations) if annotations else next(root.rglob("*instances*.json"), None) or next(root.rglob("*.json"))
        meta["format"] = "coco"
        return read_coco(ann, root), meta
    if fmt == "yolo" or ((root / "labels").is_dir() and (root / "images").is_dir()):
        meta["format"] = "yolo"
        return read_yolo(root), meta

    # expand nested archives once
    for p in list(_walk(root, None)):
        if is_archive(p):
            extract_archive(p)

    groups: dict[str, list[Path]] = {"tabular": [], "image": [], "audio": [], "doc": []}
    for p in _walk(root, pattern):
        e = _ext(p)
        if p.name.lower() in ("readme.md", "license", "license.txt", "license.md", "datasheet.md", "citation.cff"):
            meta.setdefault("doc_files", []).append(str(p))
            continue
        if e in TABULAR:
            groups["tabular"].append(p)
        elif e in IMAGE:
            groups["image"].append(p)
        elif e in AUDIO:
            groups["audio"].append(p)
        elif e in DOCS:
            groups["doc"].append(p)
    meta["file_counts"] = {k: len(v) for k, v in groups.items()}
    media = {str(p.relative_to(root)): p for p in groups["image"] + groups["audio"]}

    # COCO auto-detect among json files
    for p in groups["tabular"]:
        if p.suffix == ".json" and p.stat().st_size < 2e9:
            try:
                head = p.open("rb").read(4096).decode(errors="ignore")
                if '"images"' in head and ('"annotations"' in head or '"categories"' in head):
                    meta["format"] = "coco"
                    return read_coco(p, root), meta
            except Exception:
                pass

    if groups["tabular"]:
        frames = []
        for p in sorted(groups["tabular"])[: max_files or None]:
            try:
                d = read_table(p, fmt, read_options)
                d["__source_file"] = str(p.relative_to(root))
                frames.append(d)
            except Exception as e:
                log.warning("Skipping %s: %s", p, e)
        if frames:
            df = pd.concat(frames, ignore_index=True, sort=False)
            meta["format"] = "tabular"
            return _link_media(df, media), meta

    if groups["image"]:
        rows = []
        parents = {p.parent for p in groups["image"]}
        class_dirs = len(parents) > 1
        for p in sorted(groups["image"])[: max_files or None]:
            r = {"image": str(p)}
            if class_dirs and p.parent != root:
                r["label"] = p.parent.name
            cap = p.with_suffix(".txt")
            if cap.exists():
                r["caption"] = cap.read_text(errors="ignore").strip()
            rows.append(r)
        meta["format"] = "imagefolder"
        return pd.DataFrame(rows), meta

    if groups["audio"]:
        rows = []
        parents = {p.parent for p in groups["audio"]}
        for p in sorted(groups["audio"])[: max_files or None]:
            r = {"audio": str(p)}
            if len(parents) > 1 and p.parent != root:
                r["label"] = p.parent.name
            for sc in (".txt", ".lab", ".normalized.txt"):
                t = p.with_suffix(sc)
                if t.exists():
                    r["transcript"] = t.read_text(errors="ignore").strip()
                    break
            rows.append(r)
        meta["format"] = "audiofolder"
        return pd.DataFrame(rows), meta

    if groups["doc"]:
        rows = []
        for p in sorted(groups["doc"])[: max_files or None]:
            try:
                rows.extend(read_document(p))
            except Exception as e:
                log.warning("Skipping %s: %s", p, e)
        meta["format"] = "documents"
        return pd.DataFrame(_split_single_text(rows)), meta

    raise ValueError(f"No readable data files found under {root}")


def read_path(path: Path, fmt: str = "auto", pattern: str | None = None, read_options: dict | None = None,
              annotations: str | None = None) -> tuple[pd.DataFrame | None, dict]:
    path = Path(path)
    if path.is_file() and is_archive(path):
        return read_directory(extract_archive(path), fmt, pattern, read_options, annotations)
    if path.is_dir():
        return read_directory(path, fmt, pattern, read_options, annotations)
    e = _ext(path)
    if annotations or (e == ".json" and fmt == "coco"):
        return read_coco(Path(annotations) if annotations else path, path.parent), {"format": "coco"}
    if e in DOCS and fmt in ("auto", "txt", "doc"):
        return pd.DataFrame(_split_single_text(read_document(path))), {"format": "documents"}
    if e in IMAGE:
        return pd.DataFrame([{"image": str(path)}]), {"format": "image"}
    if e in AUDIO:
        return pd.DataFrame([{"audio": str(path)}]), {"format": "audio"}
    return read_table(path, fmt, read_options), {"format": e.lstrip(".")}
