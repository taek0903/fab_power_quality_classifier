"""RF 모델 — 학습(scripts/train.py)과 읽기.

학습 설정은 연구 실험 스크립트를 그대로 따른다.
  단상 RF : exp_mixed_snr.py — 혼합 SNR 40~15 dB, 클래스당 280개, seed 20(+100+i), adaptive_rule.extract7
  3상 RF  : exp_cause.py      — 혼합 SNR 40~15 dB, 원인당 280개, seed 30(+i), features3 13개
검증: 독립 시험 세트(seed=2, 연구 스크립트와 같음)에서 SNR별 정확도 → metadata.json

서비스는 시작할 때 읽기만 한다. 요청 중에 학습하지 않는다.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
from dataclasses import dataclass

import joblib
import numpy as np

import adaptive_rule as AR
import classifier
import features3 as F3
import pq3_signal as S3
import pq_signal as S1

from . import path as _p

MODEL_DIR = _p("models")
TRAIN_RANGE1 = [40, 30, 26, 24, 23, 22, 20, 18, 15]      # exp_mixed_snr.TRAIN_RANGE
TRAIN_RANGE3 = [40, 30, 25, 22, 20, 18, 15]              # exp_cause.TRAIN_RANGE
N_TRAIN = 280
SEED1, SEED3, SEED_TEST = 20, 30, 2
VALID_SNR = [40, 30, 20, 15, 12]


@dataclass
class Models:
    single: object
    cause: object
    meta: dict

    @property
    def version(self) -> str:
        return self.meta.get("model_version", "?")


def _train_single():
    per = N_TRAIN // len(TRAIN_RANGE1)
    Xs, ys = [], []
    for i, s in enumerate(TRAIN_RANGE1):
        X, y = S1.make_dataset(per, s, seed=SEED1 + 100 + i); Xs.append(X); ys.append(y)
    m = classifier.build(); m.fit(AR.extract7_all(np.vstack(Xs)), np.concatenate(ys))
    return m


def _train_cause():
    per = N_TRAIN // len(TRAIN_RANGE3)
    Fs, ys = [], []
    for i, s in enumerate(TRAIN_RANGE3):
        X, y = S3.make_dataset(per, s, seed=SEED3 + i)
        F, _ = F3.extract3_all(X); Fs.append(F); ys.append(y)
    m = classifier.build(); m.fit(np.vstack(Fs), np.concatenate(ys))
    return m


def _validate(m1, m3, n1=200, n3=100, snrs=VALID_SNR):
    out = {"single": {}, "cause": {}, "test_seed": SEED_TEST, "n_single_per_class": n1, "n_cause_per_class": n3}
    for s in snrs:
        X, y = S1.make_dataset(n1, s, seed=SEED_TEST)
        out["single"][str(s)] = round(float((m1.predict(AR.extract7_all(X)) == y).mean()), 4)
        X, y = S3.make_dataset(n3, s, seed=SEED_TEST)
        out["cause"][str(s)] = round(float((m3.predict(F3.extract3_all(X)[0]) == y).mean()), 4)
    return out


def train(out_dir: str = MODEL_DIR, validate: bool = True, n1: int = 200, n3: int = 100) -> Models:
    import sklearn
    os.makedirs(out_dir, exist_ok=True)
    m1, m3 = _train_single(), _train_cause()
    now = dt.datetime.now().replace(microsecond=0)
    meta = {
        "model_version": now.strftime("%Y%m%d-%H%M%S"),
        "trained_at": now.isoformat(),
        "single": {"file": "single_rf.joblib", "features": "adaptive_rule.extract7 (7개, 반주기 창)",
                   "classes": {int(k): v[0] for k, v in S1.CLASSES.items()},
                   "snr_range_db": TRAIN_RANGE1, "n_per_class": N_TRAIN, "seed": SEED1,
                   "follows": "exp_mixed_snr.py"},
        "cause": {"file": "cause_rf.joblib", "features": F3.FEATURES3,
                  "classes": {int(k): v[0] for k, v in S3.CAUSES.items()},
                  "snr_range_db": TRAIN_RANGE3, "n_per_class": N_TRAIN, "seed": SEED3,
                  "follows": "exp_cause.py"},
        "rf_params": {k: v for k, v in classifier.build().get_params().items() if k in ("n_estimators", "max_depth", "random_state")},
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        "data_note": "합성 파형 (pq_signal, pq3_signal). 실측 데이터 아님",
    }
    if validate:
        meta["validation"] = _validate(m1, m3, n1, n3)
    joblib.dump(m1, os.path.join(out_dir, "single_rf.joblib"))
    joblib.dump(m3, os.path.join(out_dir, "cause_rf.joblib"))
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return Models(m1, m3, meta)


def load(model_dir: str = MODEL_DIR) -> Models:
    mp = os.path.join(model_dir, "metadata.json")
    if not os.path.exists(mp):
        raise FileNotFoundError(f"모델이 없습니다: {model_dir} — 먼저 `python scripts/train.py` 로 학습하세요")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    m1 = joblib.load(os.path.join(model_dir, meta["single"]["file"]))
    m3 = joblib.load(os.path.join(model_dir, meta["cause"]["file"]))
    return Models(m1, m3, meta)
