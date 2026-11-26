"""Calibration of the embedding intent head + per-class escalation thresholds.

- Brier score (multi-class) and ECE (10 bins, top label) from 5-fold
  cross-validated probabilities on dev, and on the frozen holdout (head trained on all dev).
- Per-class thresholds chosen on dev CV ONLY: the smallest top-probability t such that
  predictions of that class with p >= t reach precision >= target on dev; if none, 1.01
  (= always escalate that class when it comes from the head).
- Writes results/calibration.json and results/head_confidence.json, which the
  LLM-server benchmark uses for the 'LLM only on low-confidence cases' variant.

Usage: python3 -m query_understanding.scripts.calibrate [--target-precision 0.9]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from query_understanding import rules
from query_understanding.classifiers import EmbLogReg, hybrid_intent
from query_understanding.config import load_config
from query_understanding.embed import Embedder
from query_understanding.scripts.common import PKG, dump, load_holdout, load_jsonl


def brier(P: np.ndarray, y: np.ndarray) -> float:
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-precision", type=float, default=0.9)
    args = ap.parse_args()
    cfg = load_config()
    emb = Embedder(PKG / "data" / "embed_cache.npz")
    dev, hold = load_jsonl("dev.jsonl"), load_holdout()
    Xd = emb.embed([it["query"] for it in dev])
    Xh = emb.embed([it["query"] for it in hold])
    yd_lab = [it["intent"] for it in dev]
    head = EmbLogReg().fit(Xd, yd_lab)
    classes, _ = head.predict_proba(Xd[:1])
    idx = {c: i for i, c in enumerate(classes)}
    yd = np.array([idx[c] for c in yd_lab])
    # cross-validated probabilities on dev (fixed C chosen above)
    Pcv = np.zeros((len(dev), len(classes)))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, va in skf.split(Xd, yd):
        h = EmbLogReg(C=head.C).fit(Xd[tr], [yd_lab[i] for i in tr])
        cls, P = h.predict_proba(Xd[va])
        for j, c in enumerate(cls):
            Pcv[va, idx[c]] = P[:, j]
    thresholds = {}
    for c, i in idx.items():
        sel = Pcv.argmax(1) == i
        best = 1.01
        for t in np.linspace(0.2, 0.95, 16):
            m = sel & (Pcv.max(1) >= t)
            if m.sum() >= 3 and (yd[m] == i).mean() >= args.target_precision:
                best = round(float(t), 2)
                break
        thresholds[c] = best
    _, Ph = head.predict_proba(Xh)
    known = [k for k, it in enumerate(hold) if it["intent"] in idx]
    yh = np.array([idx[hold[k]["intent"]] for k in known])
    res = {"C": head.C, "target_precision_on_dev": args.target_precision, "per_class_threshold_dev": thresholds,
           "dev_cv": {"brier": round(brier(Pcv, yd), 4), "ece": round(ece(Pcv, yd), 4),
                      "accuracy": round(float((Pcv.argmax(1) == yd).mean()), 3)},
           "holdout": {"brier": round(brier(Ph[known], yh), 4), "ece": round(ece(Ph[known], yh), 4),
                       "accuracy_head_alone": round(float((Ph[known].argmax(1) == yh).mean()), 3)}}
    rules.use_cues(None)
    conf_rows = {}
    for name, items, P in (("dev", dev, Pcv), ("holdout", hold, Ph)):
        esc = ok_kept = kept = 0
        for it, p in zip(items, P):
            ri, _, m = rules.classify_intent(it["query"], cfg, False)
            gate = m.get(ri, 0) > 0 and ri in ("forbidden", "clarification", "web_fetch", "off_topic", "navigation")
            top = classes[int(p.argmax())]
            intent, _ = hybrid_intent(ri, gate, (top, float(p.max())))
            escalate = (not gate) and float(p.max()) < thresholds[top]
            conf_rows[it["id"]] = {"hybrid_intent": intent, "head_top": top, "head_p": round(float(p.max()), 4),
                                   "rule_gate": bool(gate), "escalate": bool(escalate)}
            esc += escalate
            if not escalate:
                kept += 1
                ok_kept += intent == it["intent"]
        res[f"{name}_escalation"] = {"escalated": f"{esc}/{len(items)}",
                                     "accuracy_on_not_escalated": f"{ok_kept}/{kept}"}
    dump("calibration.json", res)
    (PKG / "results" / "head_confidence.json").write_text(json.dumps(conf_rows, indent=0))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
