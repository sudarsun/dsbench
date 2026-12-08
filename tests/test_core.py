"""Offline tests: config, readers, role inference, metrics, adaptive batching, judge parsing, reporting.
Run:  python tests/make_testdata.py /tmp/dsb_testdata && DSB_TESTDATA=/tmp/dsb_testdata pytest -q tests"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsbench.config import load_config

DATA = Path(os.environ.get("DSB_TESTDATA", "/tmp/dsb_testdata"))


@pytest.fixture(scope="session", autouse=True)
def testdata():
    if not (DATA / "reviews.csv").exists():
        import subprocess
        import sys
        subprocess.check_call([sys.executable, str(Path(__file__).parent / "make_testdata.py"), str(DATA)])


def cfg_for(uri, **over):
    c = load_config(None, {"dataset": {"uri": str(uri)}, "run": {"output_dir": "/tmp/dsb_runs", "cache_dir": "/tmp/dsb_cache"},
                           "gpu": {"enabled": False}, "report": {"mode": "none"}, **over})
    return c


def test_config_set_and_trust_remote_code():
    c = load_config(None, {"trust_remote_code": True}, ["models.dtype=fp16", "judge.samples=10"])
    assert c.dataset.trust_remote_code and c.models.trust_remote_code
    assert c.models.dtype == "fp16" and c.judge.samples == 10


@pytest.mark.parametrize("name,task", [("reviews.csv", "classification"), ("credit.xlsx", "classification"),
                                       ("sft.jsonl", "llm_finetune"), ("images.zip", "image_classification"), ("audio", "asr")])
def test_loaders_and_task_inference(name, task):
    from dsbench.data import load_dataset
    ds = load_dataset(cfg_for(DATA / name))
    assert ds.n > 0
    assert ds.meta["task"] == task


def test_rag_roles():
    from dsbench.data import load_dataset
    ds = load_dataset(cfg_for(DATA / "rag_qa.parquet"))
    assert ds.roles["context"] == "context" and ds.roles["response"] == "response"


def test_aadhaar_and_luhn():
    from dsbench.metrics.rai_text import _luhn, _verhoeff
    assert _luhn("4111111111111111") and not _luhn("4111111111111112")
    assert _verhoeff("2363") and not _verhoeff("2364")


def test_lin_and_entropy():
    from dsbench.metrics.base import entropy_norm, lin
    assert lin(0, 0, 1) == 100 and lin(1, 0, 1) == 0 and lin(0.5, 0, 1) == 50
    assert lin(0.9, 1.0, 0.6) == pytest.approx(75)
    assert entropy_norm([5, 5]) == pytest.approx(1.0)


def test_krippendorff():
    from dsbench.metrics.rai_misc import krippendorff_alpha_nominal
    perfect = np.array([["a", "a"], ["b", "b"], ["a", "a"], ["b", "b"]], dtype=object)
    assert krippendorff_alpha_nominal(perfect) == pytest.approx(1.0)


def test_adaptive_batching_backs_off_on_oom():
    torch = pytest.importorskip("torch")
    from dsbench.gpu import GPUManager
    c = load_config(None, {"gpu": {"enabled": False, "batch_size_overrides": {}}})
    g = GPUManager(c)
    calls = []

    def forward(batch):
        calls.append(len(batch))
        if len(batch) > 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return [x * 2 for x in batch]

    out = g.run_batched(list(range(50)), lambda chunk: chunk, forward, kind="encoder_small")
    assert out == [x * 2 for x in range(50)]
    assert max(c for c in calls if c <= 4) <= 4 and g._learned["encoder_small"] <= 4


def test_extract_json():
    from dsbench.judge import extract_json
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"x": {"score": 4}} thanks') == {"x": {"score": 4}}


def test_end_to_end_with_reports(tmp_path):
    from dsbench.report import build_reports
    from dsbench.runner import run_benchmark
    c = cfg_for(DATA / "reviews.csv", task={"languages_expected": ["en"]}, report={"mode": "both", "formats": ["pdf"]},
                dataset={"uri": str(DATA / "reviews.csv"), "card_path": str(DATA / "README.md")})
    c.run.output_dir = str(tmp_path)
    out = run_benchmark(c)
    res = json.loads((out / "results.json").read_text())
    assert res["scores"]["overall"] is not None
    assert any(t["name"] == "benchmark" for t in res["timings"])
    files = build_reports(out / "results.json", c)
    from pypdf import PdfReader
    exec_pdf = [f for f in files if f.name == "executive_summary.pdf"][0]
    assert len(PdfReader(str(exec_pdf)).pages) == 1
    assert len(PdfReader(str(out / "detailed_report.pdf")).pages) > 5


# ----------------------------------------------------------------------------- run folders, resume, OOM, CLI help

def _cli(*args, env=None):
    import subprocess
    import sys
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, "-m", "dsbench", *args], capture_output=True, text=True, env=e)


def test_run_folder_naming_and_rerun_suffix(tmp_path):
    from dsbench.runstate import allocate
    c = cfg_for(DATA / "reviews.csv", task={"type": "classification"}, sampling={"max_rows": 2000})
    c.run.output_dir = str(tmp_path)
    d1, _ = allocate(c, None)
    d2, _ = allocate(c, None)
    assert d1.name.startswith("reviews_classification_n2k_cfg-")
    assert d2.name == d1.name + "__rerun-02"
    c.sampling.max_rows = 3000                      # significant change -> different fingerprint/folder
    d3, _ = allocate(c, None)
    assert d3.name.split("_cfg-")[1] != d1.name.split("_cfg-")[1]


def test_resume_refuses_significant_change_and_recovers_oom(tmp_path):
    base = ["run", "-u", str(DATA / "reviews.csv"), "-r", "none", "-o", str(tmp_path), "-G", "-q", "WARNING",
            "-D", f"run.cache_dir={tmp_path}/cache"]
    p = _cli(*base, env={"DSBENCH_INJECT_FAULT": "quality.validity=oom"})
    assert p.returncode == 0, p.stderr
    run_dir = Path(p.stdout.strip().splitlines()[-1])
    st = json.loads((run_dir / "state.json").read_text())
    assert st["status"] == "completed_with_failures" and st["incomplete_metrics"] == ["quality.validity"]
    res = json.loads((run_dir / "results.json").read_text())
    assert [r for r in res["results"] if r["metric_id"] == "quality.validity"][0]["status"] == "oom"
    p = _cli(*base, "-m", "500", "--resume", str(run_dir))
    assert p.returncode == 3 and "sampling.max_rows" in p.stderr
    p = _cli(*base, "-b", "encoder_large=4", "--resume", str(run_dir))   # non-significant change is fine
    assert p.returncode == 0, p.stderr
    st = json.loads((run_dir / "state.json").read_text())
    assert st["status"] == "completed" and [a["mode"] for a in st["attempts"]] == ["fresh", "resume"]


def test_abort_is_checkpointed(tmp_path):
    base = ["run", "-u", str(DATA / "reviews.csv"), "-r", "none", "-o", str(tmp_path), "-G", "-q", "WARNING",
            "-D", f"run.cache_dir={tmp_path}/cache"]
    p = _cli(*base, env={"DSBENCH_INJECT_FAULT": "quality.completeness=abort"})
    assert p.returncode == 2 and "--resume" in p.stderr
    run_dir = next(tmp_path.glob("reviews_*"))
    assert json.loads((run_dir / "state.json").read_text())["status"] == "interrupted"
    assert _cli(*base, "--resume").returncode == 0
    assert json.loads((run_dir / "state.json").read_text())["status"] == "completed"


def test_help_shows_defaults_and_short_flags():
    out = _cli("run", "-h").stdout
    assert "-m, --max-rows" in out and "[default: 50000]" in out
    assert "-T, --trust-remote-code" in out and "-U, --resume" in out
    assert out.count("[default:") >= 60
