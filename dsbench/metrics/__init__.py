"""Importing this package registers every metric."""
from . import bias, judge_metrics, language, media, quality, rai_misc, rai_text, tasks  # noqa: F401
from .base import DIMENSION_PILLAR, PILLARS, REGISTRY, BenchContext, Metric, MetricResult  # noqa: F401


def select_metrics(cfg) -> list:
    inc = set(cfg.metrics.include or ["all"])
    exc = set(cfg.metrics.exclude or [])
    out = []
    for cls in REGISTRY:
        m = cls()
        tags = {m.id, m.dimension, m.pillar, m.id.split(".")[0], m.method}
        if "all" not in inc and not (tags & inc):
            continue
        if tags & exc:
            continue
        out.append(m)
    return out
