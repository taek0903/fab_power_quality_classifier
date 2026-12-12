"""
연장 3 실험 — 3상 원인 분류: 규칙(전문가 시스템) vs 랜덤 포레스트

  규칙 : cause_rule.py (잡음 보정 특징 + 보호대 z=3, 학습 없음)
  RF   : features3 특징 13개, 연장 2의 교훈대로 혼합 SNR(40~15 dB)로 한 번 학습
         학습량은 원인당 280개(합계 1,960개)로 고정
  시험 : 독립 세트(seed=2), 원인당 200개, SNR별

결과: results/cause_sweep.csv, results/cause_confusion_15dB.csv, results/cause_importance.csv,
      graphs/04_cause/cause_curve.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from pq3_signal import make_dataset, CAUSES
from features3 import extract3_all, FEATURES3
import cause_rule
import classifier

TEST_SNR = [40, 30, 25, 22, 20, 18, 15, 12, 10]
TRAIN_RANGE = [40, 30, 25, 22, 20, 18, 15]
N_TRAIN = 280
N_TEST = 200
KO = [CAUSES[i][1] for i in sorted(CAUSES)]


def train_mixed(seed=30):
    per = N_TRAIN // len(TRAIN_RANGE)
    Fs, ys = [], []
    for i, s in enumerate(TRAIN_RANGE):
        X, y = make_dataset(per, s, seed=seed + i)
        F, _ = extract3_all(X); Fs.append(F); ys.append(y)
    m = classifier.build(); m.fit(np.vstack(Fs), np.concatenate(ys))
    return m


def run():
    os.makedirs("results", exist_ok=True); os.makedirs("graphs/04_cause", exist_ok=True)
    model = train_mixed()
    rows, per = [], []
    for s in TEST_SNR:
        X, y = make_dataset(N_TEST, s, seed=2)
        F, D = extract3_all(X)
        pr, pm = cause_rule.predict(D), model.predict(F)
        rows.append({"snr": s, "in_train_range": s in TRAIN_RANGE,
                     "rule": float((pr == y).mean()), "rf_mixed": float((pm == y).mean())})
        for c in sorted(CAUSES):
            per.append({"snr": s, "cause": KO[c], "rule": float((pr[y == c] == c).mean()),
                        "rf_mixed": float((pm[y == c] == c).mean())})
        if s == 15:
            for name, p in [("rule", pr), ("rf", pm)]:
                cm = pd.DataFrame(confusion_matrix(y, p, labels=sorted(CAUSES)), index=KO, columns=KO)
                cm.to_csv(f"results/cause_confusion_15dB_{name}.csv")
        print(rows[-1])
    t = pd.DataFrame(rows); t.to_csv("results/cause_sweep.csv", index=False)
    pd.DataFrame(per).to_csv("results/cause_perclass.csv", index=False)
    pd.DataFrame({"feature": FEATURES3, "importance": model.feature_importances_}) \
        .sort_values("importance", ascending=False).to_csv("results/cause_importance.csv", index=False)
    plot(t)
    return t


def plot(t):
    plt.figure(figsize=(8, 5))
    plt.axvspan(min(TRAIN_RANGE), max(TRAIN_RANGE), color="#f47230", alpha=0.06, label="RF training range")
    plt.plot(t.snr, t.rule, "D-", color="#257de0", label="Rule (expert system, noise-adaptive)")
    plt.plot(t.snr, t.rf_mixed, "s-", color="#f47230", label="Random Forest (mixed SNR)")
    plt.gca().invert_xaxis()
    plt.xlabel("SNR [dB]  (right = noisier)"); plt.ylabel("Accuracy (7 classes)")
    plt.title("3-phase cause classification")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("graphs/04_cause/cause_curve.png", dpi=120)


if __name__ == "__main__":
    run()
