"""Embedding-based classifiers that reuse the production embedder
(paraphrase-multilingual-mpnet, 768-d) - no new model to serve.

- EmbLogReg: multinomial logistic-regression head (SetFit-style head without
  the contrastive fine-tuning step, which needs torch).
- EmbMultiLabel: one-vs-rest logistic heads for topics, per-label threshold.
- Prototype: zero-shot nearest-description classifier (no training data).
- hybrid_intent: high-precision rule gates first, learned head otherwise.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class EmbLogReg:
    def __init__(self, C: float | None = None) -> None:
        self.C = C
        self.clf: LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> EmbLogReg:
        X = _l2(X)
        if self.C is None:   # pick C by stratified CV on the training split only
            best = (-1.0, 1.0)
            n_splits = max(2, min(5, min(np.unique(y, return_counts=True)[1])))
            for C in (0.5, 1, 2, 5, 10, 20, 50):
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
                s = cross_val_score(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"), X, y,
                                    cv=cv, scoring="f1_macro").mean()
                best = max(best, (s, C))
            self.C = best[1]
        self.clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> tuple[list[str], np.ndarray]:
        assert self.clf is not None
        return list(self.clf.classes_), self.clf.predict_proba(_l2(X))

    def predict(self, X: np.ndarray) -> list[tuple[str, float]]:
        classes, P = self.predict_proba(X)
        return [(classes[int(i)], float(p[int(i)])) for p, i in zip(P, P.argmax(1))]


class EmbMultiLabel:
    def __init__(self, labels: list[str], C: float = 5.0, threshold: float = 0.4) -> None:
        self.labels = labels
        self.mlb = MultiLabelBinarizer(classes=labels)
        self.C = C
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: list[list[str]]) -> EmbMultiLabel:
        Y = self.mlb.fit_transform(y)
        keep = Y.sum(0) > 0
        self.active = [lab for lab, k in zip(self.labels, keep) if k]
        self.clf = OneVsRestClassifier(LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced"))
        self.clf.fit(_l2(X), Y[:, keep])
        return self

    def predict(self, X: np.ndarray, max_labels: int = 4) -> list[list[str]]:
        P = self.clf.predict_proba(_l2(X))
        out = []
        for p in P:
            idx = [i for i in np.argsort(-p) if p[i] >= self.threshold][:max_labels]
            out.append([self.active[i] for i in idx])
        return out


class Prototype:
    """Zero-shot: cosine to the mean embedding of each label's descriptions."""

    def __init__(self, label_vecs: dict[str, np.ndarray]) -> None:
        self.labels = list(label_vecs)
        self.M = _l2(np.stack([label_vecs[k] for k in self.labels]))

    def predict(self, X: np.ndarray) -> list[tuple[str, float]]:
        S = _l2(X) @ self.M.T
        return [(self.labels[int(i)], float(s[int(i)])) for s, i in zip(S, S.argmax(1))]


GATE_INTENTS = ("forbidden", "clarification", "web_fetch", "off_topic", "navigation")  # default; config: rule_gate


def hybrid_intent(rule_intent: str, rule_hit: bool, learned: tuple[str, float],
                  gates: tuple[str, ...] = GATE_INTENTS) -> tuple[str, float]:
    """Rules decide when a high-precision gate fired; otherwise the learned head."""
    if rule_hit and rule_intent in gates:
        return rule_intent, 0.9
    return learned


def rule_hit(matches: dict[str, Any], intent: str) -> bool:
    return matches.get(intent, 0) > 0


def save_heads(path, intent_head: EmbLogReg, topic_head: EmbMultiLabel | None, meta: dict) -> None:
    """Persist trained heads as plain arrays (npz + json meta; no pickle)."""
    import json
    arrays = {"intent_coef": intent_head.clf.coef_, "intent_intercept": intent_head.clf.intercept_}
    meta = dict(meta, intent_classes=list(intent_head.clf.classes_), C=intent_head.C)
    if topic_head is not None:
        for i, est in enumerate(topic_head.clf.estimators_):
            arrays[f"topic_coef_{i}"] = est.coef_
            arrays[f"topic_intercept_{i}"] = est.intercept_
        meta |= {"topic_labels": topic_head.active, "topic_threshold": topic_head.threshold}
    np.savez(path, **arrays, meta=np.array(json.dumps(meta)))


def load_intent_head(path) -> tuple[EmbLogReg, dict]:
    import json
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    head = EmbLogReg(C=meta["C"])
    clf = LogisticRegression(C=meta["C"])
    clf.coef_, clf.intercept_ = z["intent_coef"], z["intent_intercept"]
    clf.classes_ = np.array(meta["intent_classes"])
    head.clf = clf
    return head, meta
