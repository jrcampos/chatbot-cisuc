"""Shared helpers for the benchmark scripts (loading data, metrics, timing)."""
from __future__ import annotations

import json
import resource
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

PKG = Path(__file__).resolve().parents[1]
RETRIEVAL_INTENTS = {"fact_lookup", "explanation", "navigation", "web_fetch"}


def load_jsonl(name: str) -> list[dict[str, Any]]:
    with (PKG / "eval" / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_inventory() -> dict[str, Any]:
    return json.loads((PKG / "data" / "inventory.json").read_text(encoding="utf-8"))


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def timed(fn: Callable[..., Any], *args: Any, **kw: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, (time.perf_counter() - t0) * 1000


def pct(xs: Iterable[float], p: float) -> float:
    xs = list(xs)
    return float(np.percentile(xs, p)) if xs else float("nan")


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn}


def classification_report(gold: list[str], pred: list[str], labels: list[str]) -> dict[str, Any]:
    per = {}
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        per[lab] = prf(tp, fp, fn) | {"support": sum(g == lab for g in gold)}
        if per[lab]["support"]:
            f1s.append(per[lab]["f1"])
    acc = sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold))
    conf = Counter(f"{g}->{p}" for g, p in zip(gold, pred) if g != p)
    return {"n": len(gold), "accuracy": round(acc, 3), "macro_f1": round(float(np.mean(f1s)), 3) if f1s else 0.0,
            "per_class": per, "top_confusions": dict(conf.most_common(8))}


def multilabel_report(gold: list[list[str]], pred: list[list[str]], labels: list[str]) -> dict[str, Any]:
    tp = fp = fn = 0
    per = {}
    for lab in labels:
        t = sum(lab in g and lab in p for g, p in zip(gold, pred))
        f_p = sum(lab not in g and lab in p for g, p in zip(gold, pred))
        f_n = sum(lab in g and lab not in p for g, p in zip(gold, pred))
        per[lab] = prf(t, f_p, f_n)
        tp, fp, fn = tp + t, fp + f_p, fn + f_n
    exact = sum(set(g) == set(p) for g, p in zip(gold, pred)) / max(1, len(gold))
    macro = np.mean([v["f1"] for k, v in per.items() if any(k in g for g in gold)])
    return {"n": len(gold), "micro": prf(tp, fp, fn), "macro_f1": round(float(macro), 3),
            "exact_set_acc": round(exact, 3), "per_label": per}


def dump(name: str, obj: Any) -> None:
    (PKG / "results" / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def confusion(gold: list[str], pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    return {g: {p: sum(1 for a, b in zip(gold, pred) if a == g and b == p) for p in labels} for g in labels}


def per_class_counts(gold: list[str], pred: list[str], labels: list[str]) -> dict[str, Any]:
    out = {}
    for lab in labels:
        n = sum(g == lab for g in gold)
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        out[lab] = {"support": n, "recall": f"{tp}/{n}", "recall_wilson95": wilson(tp, n),
                    "false_positives": fp, "precision": f"{tp}/{tp + fp}"}
    return out


def code_sha256() -> str:
    import hashlib
    h = hashlib.sha256()
    for p in sorted(list(PKG.glob("*.py")) + list((PKG / "config").glob("*")) + list((PKG / "scripts").glob("*.py"))):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_holdout() -> list[dict[str, Any]]:
    import hashlib
    man = json.loads((PKG / "eval" / "holdout_manifest.json").read_text())
    data = (PKG / "eval" / "holdout.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != man["sha256"]:
        raise SystemExit("holdout.jsonl does not match its frozen manifest hash - refusing to report")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
