"""Mock of OpenAI-compatible, LM Studio (/api/v1/models, /unload) and Ollama (/api/chat, /api/ps, keep_alive=0) endpoints.
Tracks which models are 'loaded' so tests can verify that dsbench unloads only the models it caused to load.
Events are appended to the file given as argv[2]."""
import json, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

LOADED: set = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else set()
LOG = sys.argv[2] if len(sys.argv) > 2 else "/tmp/mock_llm_events.log"

def event(s):
    with open(LOG, "a") as f: f.write(s + "\n")

def answer(user: str) -> str:
    if "dimension_commentary" in user:
        return json.dumps({"headline": "Mock LLM headline.", "executive_summary": "Mock narrative.", "key_findings": ["Mock finding."],
                           "risks": ["Mock risk."], "recommendations": ["Mock recommendation."], "dimension_commentary": {}})
    m = re.search(r"with exactly these keys: ([^\n]+)\.", user)
    if m:
        return json.dumps({k.strip(): {"score": 4, "rationale": "mock"} for k in m.group(1).split(",")})
    if "documentation" in user:
        return json.dumps({"score": 3, "strengths": ["licence"], "gaps": ["collection"], "rationale": "mock"})
    return json.dumps({"ok": True})

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/api/ps"):
            return self._send({"models": [{"name": m, "model": m} for m in sorted(LOADED)]})
        if self.path.startswith("/api/v1/models"):
            return self._send({"models": [{"key": m, "type": "llm", "loaded_instances": [{"id": m, "config": {}}]} for m in sorted(LOADED)]})
        self._send({}, 404)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0)) or b"{}"))
        if self.path.startswith("/api/generate") and body.get("keep_alive") in (0, "0"):
            LOADED.discard(body["model"]); event(f"unload-ollama {body['model']}")
            return self._send({"model": body["model"], "done": True, "done_reason": "unload"})
        if self.path.startswith("/api/v1/models/unload"):
            LOADED.discard(body["instance_id"]); event(f"unload-lmstudio {body['instance_id']}")
            return self._send({"instance_id": body["instance_id"]})
        model = body.get("model", "")
        if model not in LOADED:
            LOADED.add(model); event(f"load {model} ttl={body.get('ttl')} keep_alive={body.get('keep_alive')}")
        content = answer(body["messages"][-1]["content"])
        if self.path.startswith("/api/chat"):
            return self._send({"message": {"role": "assistant", "content": content}, "prompt_eval_count": 100, "eval_count": 50})
        self._send({"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}})

HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
