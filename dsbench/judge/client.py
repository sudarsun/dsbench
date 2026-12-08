"""Provider-agnostic LLM client (httpx, no vendor SDKs) with retries, JSON extraction and a SQLite cache.

Providers: openai, azure_openai, anthropic, gemini, ollama, lmstudio, openai_compatible (vLLM, TGI, Groq,
Together, OpenRouter, Fireworks, DeepSeek, Mistral, …).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import httpx

log = logging.getLogger("dsbench.llm")

DEFAULT_BASE = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "ollama": "http://localhost:11434",
    "lmstudio": "http://localhost:1234/v1",
}
DEFAULT_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
                   "azure_openai": "AZURE_OPENAI_API_KEY", "openai_compatible": "OPENAI_API_KEY", "lmstudio": None, "ollama": None}


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    # take the largest balanced {...} block
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    raise LLMError(f"no JSON object in response: {text[:200]!r}")


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            r = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return r[0] if r else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.db.commit()


class LLMClient:
    def __init__(self, conf, cache_dir: str | None = None):
        self.c = conf
        self.provider = conf.provider
        self.model = conf.model
        self.base = (conf.get("base_url") or DEFAULT_BASE.get(self.provider) or "").rstrip("/")
        key_env = conf.get("api_key_env") or DEFAULT_KEY_ENV.get(self.provider)
        self.key = os.environ.get(key_env) if key_env else None
        if self.provider in ("openai", "anthropic", "gemini", "azure_openai") and not self.key:
            raise LLMError(f"{self.provider}: set ${key_env}")
        if self.provider in ("azure_openai", "openai_compatible") and not self.base:
            raise LLMError(f"{self.provider}: base_url is required")
        local = any(h in self.base for h in ("://localhost", "://127.0.0.1", "://0.0.0.0", "://[::1]"))
        # local servers (Ollama / LM Studio / vLLM) must not be routed through corporate HTTP proxies
        self.http = httpx.Client(timeout=float(conf.get("timeout_s", 180)), trust_env=not local)
        self.cache = _Cache(Path(cache_dir) / "llm_cache.sqlite") if cache_dir and conf.get("cache", True) else None
        self._drop: set[str] = set()   # request params rejected by the server (e.g. temperature on reasoning models)
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "errors": 0}
        self._ulock = threading.Lock()

    # ------------------------------------------------------------------ local model lifecycle (Ollama / LM Studio)
    @property
    def _server_root(self) -> str:
        b = self.base
        return b[:-3] if b.endswith("/v1") else b

    def _loaded_instances(self) -> set[str] | None:
        """Model instances currently resident in the local server (None if it cannot be determined)."""
        try:
            if self.provider == "ollama":
                j = self.http.get(f"{self._server_root}/api/ps", timeout=10).json()
                return {m.get("name") or m.get("model") for m in j.get("models", [])}
            if self.provider == "lmstudio":
                h = {"Authorization": f"Bearer {self.key}"} if self.key else {}
                r = self.http.get(f"{self._server_root}/api/v1/models", headers=h, timeout=10)
                if r.status_code == 200:
                    out = set()
                    for m in r.json().get("models", []):
                        for inst in m.get("loaded_instances") or []:
                            out.add(inst.get("id") if isinstance(inst, dict) else str(inst))
                    return out
                r = self.http.get(f"{self._server_root}/api/v0/models", headers=h, timeout=10)  # LM Studio < 0.4
                return {m["id"] for m in r.json().get("data", []) if m.get("state") == "loaded"}
        except Exception as e:  # noqa: BLE001
            log.debug("cannot list loaded models on %s: %s", self.provider, e)
        return None

    def _matches(self, inst: str) -> bool:
        a, b = (inst or "").lower(), self.model.lower()
        strip = lambda s: s[:-7] if s.endswith(":latest") else s  # noqa: E731
        return strip(a) == strip(b) or strip(a).split(":")[0] == strip(b) or a.startswith(b + ":")

    def snapshot_loaded(self):
        """Call before first use: remember whether the model was already loaded by someone else."""
        self.preloaded = self._loaded_instances()
        self.was_loaded = bool(self.preloaded and any(self._matches(i) for i in self.preloaded))
        if self.provider in ("ollama", "lmstudio"):
            log.info("%s model %s was %s before this run", self.provider, self.model, "already loaded" if self.was_loaded else "NOT loaded")

    def release(self):
        """Unload the model from Ollama / LM Studio if (and only if) this tool caused it to be loaded."""
        if self.provider not in ("ollama", "lmstudio") or getattr(self, "_released", False):
            return
        self._released = True
        if not self.c.get("unload_after", True):
            return
        if getattr(self, "preloaded", None) is None or self.was_loaded:
            if getattr(self, "preloaded", None) is None:
                log.info("Loaded-model state unknown for %s; leaving %s loaded", self.provider, self.model)
            return
        try:
            if self.provider == "ollama":
                now = self._loaded_instances()
                if now is not None and not any(self._matches(i) for i in now):
                    return   # not resident (e.g. all answers came from the cache) - an unload call could trigger a load
                self.http.post(f"{self._server_root}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)
                log.info("Unloaded Ollama model %s", self.model)
                return
            now = self._loaded_instances() or set()
            ours = [i for i in now if i not in self.preloaded and self._matches(i)] or [i for i in now if i not in self.preloaded]
            h = {"Authorization": f"Bearer {self.key}"} if self.key else {}
            for inst in ours:
                r = self.http.post(f"{self._server_root}/api/v1/models/unload", json={"instance_id": inst}, headers=h, timeout=60)
                if r.status_code >= 400:
                    import shutil
                    import subprocess
                    if shutil.which("lms"):
                        subprocess.run(["lms", "unload", inst], check=False, capture_output=True, timeout=60)
                log.info("Unloaded LM Studio instance %s", inst)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not unload %s model %s: %s", self.provider, self.model, e)

    def describe(self) -> str:
        return f"{self.provider}:{self.model}"

    # ------------------------------------------------------------------ public
    def complete(self, system: str, user: str, json_mode: bool = True, salt: str = "") -> str:
        key = hashlib.sha256(json.dumps([self.provider, self.model, system, user, self.c.get("temperature"), salt]).encode()).hexdigest()
        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                with self._ulock:
                    self.usage["cached"] += 1
                return hit
        last = None
        for attempt in range(int(self.c.get("retries", 3)) + 1):
            try:
                out = getattr(self, f"_{self.provider}")(system, user, json_mode)
                if self.cache:
                    self.cache.put(key, out)
                with self._ulock:
                    self.usage["calls"] += 1
                return out
            except httpx.HTTPStatusError as e:
                last = e
                code = e.response.status_code
                body = e.response.text[:400]
                if code == 400 and self._adapt(body):
                    continue
                if code in (429, 500, 502, 503, 504, 529):
                    wait = float(e.response.headers.get("retry-after", 0) or 2 ** attempt + 0.5)
                    time.sleep(min(wait, 60))
                    continue
                raise LLMError(f"{self.provider} HTTP {code}: {body}") from e
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = e
                time.sleep(2 ** attempt)
        with self._ulock:
            self.usage["errors"] += 1
        raise LLMError(f"{self.provider} failed after retries: {last}")

    def complete_json(self, system: str, user: str, salt: str = "") -> dict:
        txt = self.complete(system, user, json_mode=True, salt=salt)
        try:
            return extract_json(txt)
        except LLMError:
            fix = self.complete(system, user + "\n\nReturn ONLY a valid JSON object.", json_mode=True, salt=salt + "#retry")
            return extract_json(fix)

    def _adapt(self, body: str) -> bool:
        b = body.lower()
        changed = False
        for p in ("temperature", "response_format", "max_tokens"):
            if p in b and p not in self._drop and ("unsupported" in b or "not support" in b or "invalid" in b or "does not" in b):
                self._drop.add(p)
                changed = True
        return changed

    def _count(self, inp, out):
        with self._ulock:
            self.usage["input_tokens"] += int(inp or 0)
            self.usage["output_tokens"] += int(out or 0)

    # ------------------------------------------------------------------ providers
    def _openai_body(self, system, user, json_mode, allow_json_format=True):
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "temperature" not in self._drop:
            body["temperature"] = float(self.c.get("temperature", 0))
        mt = int(self.c.get("max_tokens", 600))
        body["max_completion_tokens" if "max_tokens" in self._drop else "max_tokens"] = mt
        if json_mode and allow_json_format and "response_format" not in self._drop:
            body["response_format"] = {"type": "json_object"}
        return body

    def _post_openai(self, url, body, headers):
        r = self.http.post(url, json=body, headers=headers)
        r.raise_for_status()
        j = r.json()
        u = j.get("usage") or {}
        self._count(u.get("prompt_tokens"), u.get("completion_tokens"))
        return j["choices"][0]["message"]["content"] or ""

    def _openai(self, system, user, json_mode):
        return self._post_openai(f"{self.base}/chat/completions", self._openai_body(system, user, json_mode),
                                 {"Authorization": f"Bearer {self.key}"})

    def _openai_compatible(self, system, user, json_mode):
        h = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        return self._post_openai(f"{self.base}/chat/completions", self._openai_body(system, user, json_mode), h)

    def _lmstudio(self, system, user, json_mode):
        # LM Studio's OpenAI-compatible server; json_object response_format is not universally supported
        h = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        body = self._openai_body(system, user, json_mode, allow_json_format=False)
        if not getattr(self, "was_loaded", True):
            body["ttl"] = int(self.c.get("idle_ttl_s", 600))  # JIT-loaded model auto-evicts even if this process dies
        return self._post_openai(f"{self.base}/chat/completions", body, h)

    def _azure_openai(self, system, user, json_mode):
        url = f"{self.base}/openai/deployments/{self.model}/chat/completions?api-version={self.c.get('api_version', '2024-10-21')}"
        body = self._openai_body(system, user, json_mode)
        body.pop("model", None)
        return self._post_openai(url, body, {"api-key": self.key})

    def _anthropic(self, system, user, json_mode):
        body = {"model": self.model, "system": system, "max_tokens": int(self.c.get("max_tokens", 600)),
                "messages": [{"role": "user", "content": user}]}
        if "temperature" not in self._drop:
            body["temperature"] = float(self.c.get("temperature", 0))
        r = self.http.post(f"{self.base}/messages", json=body,
                           headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        j = r.json()
        u = j.get("usage") or {}
        self._count(u.get("input_tokens"), u.get("output_tokens"))
        return "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")

    def _gemini(self, system, user, json_mode):
        gc = {"maxOutputTokens": int(self.c.get("max_tokens", 600))}
        if "temperature" not in self._drop:
            gc["temperature"] = float(self.c.get("temperature", 0))
        if json_mode:
            gc["responseMimeType"] = "application/json"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gc}
        r = self.http.post(f"{self.base}/models/{self.model}:generateContent", json=body, headers={"x-goog-api-key": self.key})
        r.raise_for_status()
        j = r.json()
        u = j.get("usageMetadata") or {}
        self._count(u.get("promptTokenCount"), u.get("candidatesTokenCount"))
        return "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"])

    def _ollama(self, system, user, json_mode):
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": float(self.c.get("temperature", 0)), "num_predict": int(self.c.get("max_tokens", 600)),
                            "num_ctx": int(self.c.get("num_ctx", 8192))}}
        if json_mode:
            body["format"] = "json"
        if not getattr(self, "was_loaded", True):
            body["keep_alive"] = f"{int(self.c.get('idle_ttl_s', 600))}s"
        r = self.http.post(f"{self.base}/api/chat", json=body)
        r.raise_for_status()
        j = r.json()
        self._count(j.get("prompt_eval_count"), j.get("eval_count"))
        return j["message"]["content"]

    def ping(self) -> bool:
        try:
            out = self.complete_json("Reply with JSON.", 'Return {"ok": true}', salt=str(time.time()))
            return bool(out.get("ok", True))
        except Exception as e:  # noqa: BLE001
            log.warning("LLM %s unreachable: %s", self.describe(), e)
            return False


def make_client(conf, cache_dir=None) -> LLMClient | None:
    if not conf or not conf.get("enabled"):
        return None
    try:
        c = LLMClient(conf, cache_dir)
        c.snapshot_loaded()
        return c
    except LLMError as e:
        log.warning("LLM disabled: %s", e)
        return None
