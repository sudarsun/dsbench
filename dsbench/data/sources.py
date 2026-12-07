"""Resolve a dataset reference to local files, an HF dataset or an in-memory DataFrame."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

log = logging.getLogger("dsbench.sources")

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


@dataclass
class Resolved:
    kind: str                       # path | hf | dataframe
    source: str
    uri: str
    path: Path | None = None
    hf: Any = None
    dataframe: Any = None
    card_text: str | None = None
    card_meta: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def detect_source(uri: str) -> str:
    u = (uri or "").strip()
    low = u.lower()
    if low.startswith(("hf://", "hf:")) or "huggingface.co/datasets/" in low:
        return "hf"
    if low.startswith("aikosh:") or "aikosh" in low and "indiaai.gov.in" in low:
        return "aikosh"
    if low.startswith(("gh:", "github:")) or "github.com/" in low or "raw.githubusercontent.com" in low:
        return "github"
    if low.startswith("kaggle:") or "kaggle.com/datasets/" in low:
        return "kaggle"
    if low.startswith("openml:") or "openml.org" in low:
        return "openml"
    if "zenodo.org/record" in low or low.startswith("zenodo:"):
        return "zenodo"
    if low.startswith(("s3://", "gs://", "gcs://", "az://", "abfs://")):
        return "fsspec"
    if low.startswith(("http://", "https://", "ftp://")):
        return "url"
    if os.path.exists(os.path.expanduser(u)):
        return "local"
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", u) or re.fullmatch(r"[\w.\-]+", u):
        return "hf"
    raise ValueError(f"Cannot infer source for {uri!r}; set dataset.source explicitly")


def _cache_dir(cfg, key: str) -> Path:
    d = Path(cfg.run.cache_dir) / "downloads" / hashlib.sha1(key.encode()).hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _http_download(url: str, dest_dir: Path, headers: dict | None = None) -> Path:
    import httpx
    name = Path(unquote(urlparse(url).path)).name or "download.bin"
    with httpx.stream("GET", url, follow_redirects=True, timeout=600, headers=headers or {}) as r:
        r.raise_for_status()
        cd = r.headers.get("content-disposition", "")
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd)
        if m:
            name = unquote(m.group(1))
        dest = dest_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        tmp = dest.with_suffix(dest.suffix + ".part")
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
        tmp.rename(dest)
        log.info("Downloaded %s (%.1f MB%s)", name, done / 1e6, f" of {total / 1e6:.1f}" if total else "")
    return dest


# ----------------------------------------------------------------------------- Hugging Face

def _hf_card(repo_id: str, token: str | None) -> tuple[str | None, dict]:
    try:
        from huggingface_hub import DatasetCard
        card = DatasetCard.load(repo_id, token=token)
        meta = card.data.to_dict() if card.data else {}
        return card.text, meta
    except Exception as e:
        log.debug("No HF dataset card for %s: %s", repo_id, e)
        return None, {}


def resolve_hf(cfg) -> Resolved:
    from datasets import load_dataset, load_dataset_builder  # noqa: F401
    d = cfg.dataset
    uri = d.uri
    for p in ("hf://datasets/", "hf://", "hf:", "https://huggingface.co/datasets/"):
        if uri.startswith(p):
            uri = uri[len(p):]
    uri = uri.strip("/")
    token = os.environ.get(d.token_env) if d.token_env else None
    kwargs = dict(path=uri, name=d.name, split=d.split, revision=d.revision, token=token,
                  streaming=bool(d.streaming), cache_dir=str(Path(cfg.run.cache_dir) / "hf"))
    if d.files:
        kwargs["data_files"] = d.files
    trc = bool(d.trust_remote_code)
    try:
        ds = load_dataset(**kwargs, trust_remote_code=trc)
    except Exception as e:  # datasets>=4 dropped loading scripts / the kwarg
        if "trust_remote_code" in str(e) or isinstance(e, TypeError):
            log.info("datasets library does not accept trust_remote_code; retrying without it")
            ds = load_dataset(**kwargs)
        elif "split" in str(e).lower() and d.split:
            log.warning("Split %r unavailable (%s); loading all splits", d.split, e)
            kwargs["split"] = None
            dd = load_dataset(**kwargs)
            first = list(dd.keys())[0]
            log.warning("Using split %r", first)
            ds = dd[first]
        else:
            raise
    if hasattr(ds, "keys") and not hasattr(ds, "features"):
        first = list(ds.keys())[0]
        ds = ds[first]
    card, meta = _hf_card(uri, token)
    return Resolved(kind="hf", source="hf", uri=uri, hf=ds, card_text=card, card_meta=meta,
                    info={"split": d.split, "config": d.name, "trust_remote_code": trc})


# ----------------------------------------------------------------------------- GitHub

def resolve_github(cfg) -> Resolved:
    d = cfg.dataset
    uri = d.uri.strip()
    dest = _cache_dir(cfg, uri)
    if "raw.githubusercontent.com" in uri or "/blob/" in uri:
        raw = uri.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/") if "/blob/" in uri else uri
        p = _http_download(raw, dest)
        return Resolved(kind="path", source="github", uri=uri, path=p)
    ref = d.revision
    sub = ""
    if uri.startswith(("gh:", "github:")):
        spec = uri.split(":", 1)[1]
        if ":" in spec:
            spec, sub = spec.split(":", 1)
        if "@" in spec:
            spec, ref = spec.split("@", 1)
        owner_repo = spec
    else:
        parts = urlparse(uri).path.strip("/").split("/")
        owner_repo = "/".join(parts[:2]).removesuffix(".git")
        if len(parts) > 3 and parts[2] == "tree":
            ref = ref or parts[3]
            sub = "/".join(parts[4:])
    repo_dir = dest / owner_repo.replace("/", "__")
    if not repo_dir.exists():
        url = f"https://github.com/{owner_repo}.git"
        if shutil.which("git"):
            cmd = ["git", "clone", "--depth", "1"] + (["--branch", ref] if ref else []) + [url, str(repo_dir)]
            log.info("Cloning %s", url)
            env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="0")
            subprocess.run(cmd, check=True, env=env)
            if shutil.which("git-lfs"):
                subprocess.run(["git", "-C", str(repo_dir), "lfs", "pull"], check=False)
        else:
            z = _http_download(f"https://codeload.github.com/{owner_repo}/zip/{'refs/heads/' + ref if ref else 'HEAD'}", dest)
            from .readers import extract_archive
            ex = extract_archive(z)
            inner = [p for p in ex.iterdir() if p.is_dir()]
            shutil.move(str(inner[0] if len(inner) == 1 else ex), repo_dir)
    path = repo_dir / sub if sub else repo_dir
    card = None
    for c in ("README.md", "README.rst", "README.txt", "DATASHEET.md", "datasheet.md"):
        if (repo_dir / c).exists():
            card = (repo_dir / c).read_text(errors="ignore")
            break
    return Resolved(kind="path", source="github", uri=uri, path=path, card_text=card,
                    info={"repo": owner_repo, "ref": ref or "default", "subpath": sub})


# ----------------------------------------------------------------------------- AIKosh (IndiaAI)

def resolve_aikosh(cfg) -> Resolved:
    """AIKosh (aikosh.indiaai.gov.in) via the official ``aikosh`` SDK.

    uri forms: ``aikosh:<dataset-uuid>`` or any AIKosh URL containing the dataset UUID.
    Requires an API key created in the AIKosh portal, exported as AIKOSH_API_KEY.
    """
    d = cfg.dataset
    m = UUID_RE.search(d.uri)
    if not m:
        raise ValueError("AIKosh uri must contain the dataset UUID, e.g. aikosh:1a2b3c4d-....")
    ds_id = m.group(0)
    try:
        import aikosh
    except ImportError as e:
        raise RuntimeError("pip install aikosh  (AIKosh SDK) and export AIKOSH_API_KEY=<key from your AIKosh profile>") from e
    key = os.environ.get("AIKOSH_API_KEY") or os.environ.get("AIKOSH_ACCESS_KEY")
    if not key:
        raise RuntimeError("Set AIKOSH_API_KEY (AIKosh portal -> Profile -> API Key)")
    aikosh.set_api_key(key)
    dest = _cache_dir(cfg, "aikosh:" + ds_id)
    if not any(dest.iterdir()):
        log.info("Downloading AIKosh dataset %s", ds_id)
        aikosh.download({"identifier": ds_id, "type": "dataset", "destination_path": str(dest)})
    meta: dict = {}
    card = None
    try:
        from aikosh.datasets import api as ak_api  # metadata is best-effort; API shape may evolve
        md = ak_api.get_dataset_metadata(ds_id)
        meta = md.get("data", md) if isinstance(md, dict) else {}
        card = "\n".join(f"{k}: {v}" for k, v in meta.items() if isinstance(v, (str, int, float)))
    except Exception as e:
        log.debug("AIKosh metadata unavailable: %s", e)
    return Resolved(kind="path", source="aikosh", uri=d.uri, path=dest, card_text=card, card_meta=meta,
                    info={"dataset_id": ds_id})


# ----------------------------------------------------------------------------- Kaggle / OpenML / Zenodo

def resolve_kaggle(cfg) -> Resolved:
    uri = cfg.dataset.uri
    ref = uri.split(":", 1)[1] if uri.startswith("kaggle:") else urlparse(uri).path.split("/datasets/")[-1]
    ref = ref.strip("/")
    try:
        import kagglehub
        path = Path(kagglehub.dataset_download(ref))
    except ImportError:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        path = _cache_dir(cfg, "kaggle:" + ref)
        api.dataset_download_files(ref, path=str(path), unzip=True)
    return Resolved(kind="path", source="kaggle", uri=uri, path=path, info={"ref": ref})


def resolve_openml(cfg) -> Resolved:
    from sklearn.datasets import fetch_openml
    uri = cfg.dataset.uri
    m = re.search(r"(\d+)", uri.split(":", 1)[-1])
    kw = {"data_id": int(m.group(1))} if m else {"name": uri.split(":", 1)[-1]}
    bunch = fetch_openml(**kw, as_frame=True, data_home=str(Path(cfg.run.cache_dir) / "openml"), parser="auto")
    df = bunch.frame
    tgt = bunch.target_names[0] if getattr(bunch, "target_names", None) else None
    return Resolved(kind="dataframe", source="openml", uri=uri, dataframe=df, card_text=bunch.DESCR,
                    card_meta={"target": tgt, "url": bunch.details.get("url") if hasattr(bunch, "details") else None,
                               "license": bunch.details.get("licence") if hasattr(bunch, "details") else None})


def resolve_zenodo(cfg) -> Resolved:
    import fnmatch

    import httpx
    uri = cfg.dataset.uri
    rec = re.search(r"(\d{4,})", uri).group(1)
    meta = httpx.get(f"https://zenodo.org/api/records/{rec}", timeout=60, follow_redirects=True).json()
    dest = _cache_dir(cfg, "zenodo:" + rec)
    for f in meta.get("files", []):
        key = f.get("key") or f.get("filename")
        if cfg.dataset.files and not fnmatch.fnmatch(key, cfg.dataset.files):
            continue
        link = f["links"].get("self") or f["links"].get("download")
        _http_download(link, dest)
    md = meta.get("metadata", {})
    card = f"{md.get('title', '')}\n\n{re.sub('<[^>]+>', ' ', md.get('description', ''))}"
    return Resolved(kind="path", source="zenodo", uri=uri, path=dest, card_text=card,
                    card_meta={"license": (md.get("license") or {}).get("id"), "doi": meta.get("doi"),
                               "creators": [c.get("name") for c in md.get("creators", [])]})


def resolve_fsspec(cfg) -> Resolved:
    import fsspec
    uri = cfg.dataset.uri
    dest = _cache_dir(cfg, uri)
    fs, path = fsspec.core.url_to_fs(uri)
    if fs.isdir(path):
        fs.get(path, str(dest), recursive=True)
        return Resolved(kind="path", source="fsspec", uri=uri, path=dest)
    local = dest / Path(path).name
    if not local.exists():
        fs.get(path, str(local))
    return Resolved(kind="path", source="fsspec", uri=uri, path=local)


def resolve_url(cfg) -> Resolved:
    uri = cfg.dataset.uri
    return Resolved(kind="path", source="url", uri=uri, path=_http_download(uri, _cache_dir(cfg, uri)))


def resolve_local(cfg) -> Resolved:
    p = Path(os.path.expanduser(cfg.dataset.uri)).resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    return Resolved(kind="path", source="local", uri=str(p), path=p)


RESOLVERS = {"hf": resolve_hf, "huggingface": resolve_hf, "github": resolve_github, "aikosh": resolve_aikosh,
             "kaggle": resolve_kaggle, "openml": resolve_openml, "zenodo": resolve_zenodo, "fsspec": resolve_fsspec,
             "s3": resolve_fsspec, "gcs": resolve_fsspec, "url": resolve_url, "http": resolve_url, "local": resolve_local}


def resolve(cfg) -> Resolved:
    if not cfg.dataset.uri:
        raise ValueError("dataset.uri is required (use --uri or the YAML config)")
    src = cfg.dataset.source
    if src in (None, "auto"):
        src = detect_source(cfg.dataset.uri)
    log.info("Resolving dataset %s via %s", cfg.dataset.uri, src)
    r = RESOLVERS[src](cfg)
    if r.card_text is None and cfg.dataset.card_path:
        r.card_text = Path(cfg.dataset.card_path).read_text(errors="ignore")
    return r
