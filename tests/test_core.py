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
