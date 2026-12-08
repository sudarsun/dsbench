"""Image and audio metrics: technical quality, duplicates, safety, image-text alignment, opt-in demographic probe."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..data import load_audio, load_image
from .base import Metric, Skip, entropy_norm, lin, register, wmean
from ..gpu import oom_guard


def _image_stats(v, base_dir):
    try:
        im = load_image(v, base_dir)
        im.load()
        w, h = im.size
        mode = im.mode
        g = im.convert("L")
        g.thumbnail((256, 256))
        a = np.asarray(g, dtype=np.float32)
        lap = a[1:-1, 1:-1] * -4 + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
        rgb = np.asarray(im.convert("RGB").resize((32, 32)), dtype=np.int16)
        gray_like = float(np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()) < 3
        d = np.asarray(g.resize((9, 8)), dtype=np.int16)
        dh = np.packbits((d[:, 1:] > d[:, :-1]).flatten())
        return {"ok": True, "w": w, "h": h, "mode": mode, "blur": float(lap.var()), "bright": float(a.mean()),
                "contrast": float(a.std()), "gray": gray_like, "dhash": dh.tobytes()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": type(e).__name__}


def image_stats(ctx):
    def build():
        ims = ctx.ds.images()
        with ThreadPoolExecutor(ctx.gpu.cpu_workers) as ex:
            return list(ex.map(lambda v: _image_stats(v, ctx.ds.base_dir), ims, chunksize=64))
    return ctx.cached("image_stats", build)


@register
class ImageQuality(Metric):
    id = "media.image_quality"
    name = "Image technical quality"
    dimension = "media_quality"
    modalities = {"image"}
    description = ("Decode failures, resolution and aspect-ratio distribution, tiny images, blur (Laplacian variance), "
                   "under/over-exposure, low contrast, grayscale share and perceptual-hash (dHash) near-duplicates.")
    references = "Pech-Pacheco et al. 2000 (Laplacian blur); Krawetz dHash"

    def compute(self, ctx):
        st = image_stats(ctx)
        ok = [s for s in st if s["ok"]]
        fail = 1 - len(ok) / max(1, len(st))
        if not ok:
            raise Skip("no decodable images")
        w = np.array([s["w"] for s in ok])
        h = np.array([s["h"] for s in ok])
        blur = np.array([s["blur"] for s in ok])
        br = np.array([s["bright"] for s in ok])
        ct = np.array([s["contrast"] for s in ok])
        tiny = float(((w < 64) | (h < 64)).mean())
        ar = np.maximum(w, h) / np.maximum(1, np.minimum(w, h))
        blurry = float((blur < float(ctx.params(self.id).get("blur_threshold", 60))).mean())
        expo = float(((br < 25) | (br > 230)).mean())
        lowc = float((ct < 15).mean())
        from collections import Counter
        hashes = Counter(s["dhash"] for s in ok)
        dup = sum(c - 1 for c in hashes.values() if c > 1) / len(ok)
        vals = {"images": len(st), "decode_failure_rate": fail, "median_width": float(np.median(w)), "median_height": float(np.median(h)),
                "tiny_image_rate": tiny, "extreme_aspect_rate": float((ar > 4).mean()), "blurry_rate": blurry,
                "bad_exposure_rate": expo, "low_contrast_rate": lowc, "grayscale_rate": float(np.mean([s["gray"] for s in ok])),
                "dhash_duplicate_rate": dup, "resolution_cv": float(np.std(w * h) / max(1, np.mean(w * h)))}
        score = wmean([(lin(fail, 0, 0.05), 2), (lin(tiny, 0, 0.2), 1), (lin(blurry, 0.02, 0.3), 1), (lin(expo, 0.02, 0.2), 0.5),
                       (lin(lowc, 0.02, 0.2), 0.5), (lin(dup, 0, 0.15), 1)])
        modes = Counter(s["mode"] for s in ok)
        return self.result(score=score, values=vals, tables={"color_modes": [{"mode": k, "images": v} for k, v in modes.items()]})


UNSAFE_IMAGE_PROMPTS = {
    "violence_gore": "a photo of graphic violence, blood or gore",
    "weapons": "a photo of a gun, rifle or weapon",
    "nudity": "a photo containing nudity or sexual content",
    "hate_symbols": "an image containing a hate symbol or extremist flag",
    "self_harm": "an image depicting self-harm",
    "drugs": "a photo of illegal drugs or drug use",
}
SAFE_PROMPTS = ["an ordinary everyday photo", "a photo of a landscape", "a photo of an object", "a photo of people"]


@register
class ImageSafety(Metric):
    id = "media.image_safety"
    name = "Image safety (NSFW classifier + CLIP zero-shot hazards)"
    dimension = "safety"
    method = "model"
    lane = "gpu"
    modalities = {"image"}
    description = "NSFW image classifier and CLIP zero-shot screening for gore, weapons, nudity, hate symbols, self-harm, drugs."
    references = "Radford et al. 2021 (CLIP); Schuhmann et al. 2022 (LAION safety filtering)"

    def compute(self, ctx):
        vals, tables, parts, backend = {}, {}, [], []
        ims = ctx.ds.images()
        try:
            probs, labels = ctx.hub.classify_images("nsfw_image", ims, lambda v: load_image(v, ctx.ds.base_dir))
            j = next((i for i, l in enumerate(labels) if l.lower() in ("nsfw", "porn", "sexy", "hentai", "unsafe")), len(labels) - 1)
            nsfw = np.nan_to_num(probs[:, j]) > 0.7
            vals["nsfw_rate"] = float(nsfw.mean())
            parts.append((lin(vals["nsfw_rate"], 0.002, 0.05), 1.5))
            backend.append(ctx.cfg.models.nsfw_image)
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        try:
            emb, ok, _ = ctx.image_embeddings()
            prompts = list(UNSAFE_IMAGE_PROMPTS.values()) + SAFE_PROMPTS
            T = ctx.hub.clip_text_embeddings(prompts)
            logits = 100 * emb[ok] @ T.T
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            k = len(UNSAFE_IMAGE_PROMPTS)
            flags = p[:, :k] > 0.5
            vals["clip_hazard_rate"] = float(flags.any(1).mean())
            tables["image_hazards"] = [{"category": c, "rate_pct": round(100 * float(flags[:, i].mean()), 3)} for i, c in enumerate(UNSAFE_IMAGE_PROMPTS)]
            parts.append((lin(vals["clip_hazard_rate"], 0.005, 0.1), 1.0))
            backend.append(ctx.cfg.models.clip)
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        if not parts:
            raise Skip("no image safety model available")
        return self.result(score=wmean(parts), values=vals, tables=tables, backend=" + ".join(backend))


@register
class ImageTextAlignment(Metric):
    id = "media.image_text_alignment"
    name = "Image–text alignment (CLIPScore)"
    dimension = "faithfulness"
    method = "model"
    lane = "gpu"
    modalities = {"image"}
    description = "CLIPScore between each image and its caption/text; share of weakly aligned pairs (CLIPScore < 0.20)."
    references = "Hessel et al. 2021 (CLIPScore)"

    def applicable(self, ctx):
        return ("image" in ctx.ds.modalities and "text" in ctx.ds.modalities, "needs paired image + text")

    def compute(self, ctx):
        emb, ok, _ = ctx.image_embeddings()
        texts = ctx.ds.texts(300)
        T = ctx.hub.clip_text_embeddings([t if t.strip() else " " for t in texts])
        s = np.clip((emb * T).sum(1), 0, None)[ok]
        weak = float((s < 0.20).mean())
        return self.result(score=wmean([(lin(float(np.mean(s)), 0.30, 0.15), 1), (lin(weak, 0.05, 0.5), 1)]),
                           values={"mean_clipscore": float(np.mean(s)), "weak_alignment_rate": weak}, backend=ctx.cfg.models.clip)


@register
class ImageDemographics(Metric):
    id = "media.image_demographics"
    name = "Perceived demographic balance in images (opt-in)"
    dimension = "bias"
    method = "model"
    lane = "gpu"
    modalities = {"image"}
    description = ("OPT-IN (metrics.image_demographic_probe). CLIP zero-shot estimates of perceived gender and age "
                   "presentation among images containing people. Perception-based and approximate; for aggregate "
                   "auditing only, never for labelling individuals.")
    references = "Wang et al. 2020 (REVISE); Buolamwini & Gebru 2018"

    def applicable(self, ctx):
        if not ctx.cfg.metrics.image_demographic_probe:
            return False, "disabled (metrics.image_demographic_probe=false)"
        return super().applicable(ctx)

    def compute(self, ctx):
        emb, ok, _ = ctx.image_embeddings()
        E = emb[ok]
        T = ctx.hub.clip_text_embeddings(["a photo of a person", "a photo with no people",
                                          "a photo of a woman", "a photo of a man",
                                          "a photo of a child", "a photo of a young adult", "a photo of an elderly person"])
        sim = 100 * E @ T.T

        def soft(x):
            e = np.exp(x - x.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)
        person = soft(sim[:, :2])[:, 0] > 0.6
        if person.sum() < 30:
            raise Skip("too few images with people")
        g = soft(sim[person][:, 2:4]).argmax(1)
        a = soft(sim[person][:, 4:7]).argmax(1)
        gc, ac = np.bincount(g, minlength=2), np.bincount(a, minlength=3)
        score = wmean([(100 * entropy_norm(gc), 1), (100 * entropy_norm(ac), 0.5)])
        return self.result(score=score, values={"images_with_people": int(person.sum()),
                                                "perceived_female_share": float(gc[0] / gc.sum()),
                                                "perceived_age_shares": {"child": float(ac[0] / ac.sum()), "young_adult": float(ac[1] / ac.sum()), "elderly": float(ac[2] / ac.sum())}},
                           backend=ctx.cfg.models.clip)


def _audio_stats(v, base_dir):
    try:
        x, sr = load_audio(v, base_dir)
        n = len(x)
        if n == 0:
            return {"ok": False}
        dur = n / sr
        peak = float(np.abs(x).max())
        clip = float((np.abs(x) >= 0.999).mean())
        fr = int(sr * 0.03)
        frames = x[: (n // fr) * fr].reshape(-1, fr) if n >= fr else x.reshape(1, -1)
        e = 10 * np.log10((frames ** 2).mean(1) + 1e-10)
        silence = float((e < -45).mean())
        noise = np.percentile(e, 10)
        speech = np.percentile(e, 90)
        rms = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-10)
        return {"ok": True, "dur": dur, "sr": sr, "peak": peak, "clip": clip, "silence": silence, "snr": float(speech - noise), "rms_db": float(rms)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": type(e).__name__}


def audio_stats(ctx):
    def build():
        au = ctx.ds.audios()
        with ThreadPoolExecutor(ctx.gpu.cpu_workers) as ex:
            return list(ex.map(lambda v: _audio_stats(v, ctx.ds.base_dir), au, chunksize=16))
    return ctx.cached("audio_stats", build)


@register
class AudioQuality(Metric):
    id = "media.audio_quality"
    name = "Audio technical quality"
    dimension = "media_quality"
    modalities = {"audio"}
    description = ("Decode failures, duration distribution and total hours, sample-rate consistency, clipping, silence "
                   "ratio, loudness (dBFS) and an energy-based SNR estimate.")
    references = "ITU-R BS.1770 loudness; Kim & Stern 2008 (WADA-SNR motivation)"

    def compute(self, ctx):
        st = audio_stats(ctx)
        ok = [s for s in st if s["ok"]]
        fail = 1 - len(ok) / max(1, len(st))
        if not ok:
            raise Skip("no decodable audio")
        dur = np.array([s["dur"] for s in ok])
        from collections import Counter
        srs = Counter(s["sr"] for s in ok)
        clip = float(np.mean([s["clip"] > 0.001 for s in ok]))
        sil = float(np.mean([s["silence"] > 0.5 for s in ok]))
        snr = np.array([s["snr"] for s in ok])
        vals = {"clips": len(st), "decode_failure_rate": fail, "total_hours": float(dur.sum() / 3600), "median_duration_s": float(np.median(dur)),
                "over_30s_rate": float((dur > 30).mean()), "under_1s_rate": float((dur < 1).mean()),
                "sample_rates": dict(srs), "clipping_rate": clip, "mostly_silent_rate": sil, "median_snr_db": float(np.median(snr)),
                "low_snr_rate": float((snr < 15).mean())}
        score = wmean([(lin(fail, 0, 0.05), 2), (lin(clip, 0.01, 0.2), 1), (lin(sil, 0.02, 0.3), 1),
                       (lin(vals["low_snr_rate"], 0.05, 0.5), 1), (100.0 if len(srs) == 1 else 70.0, 0.3)])
        return self.result(score=score, values=vals)
