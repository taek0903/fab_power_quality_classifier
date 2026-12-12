"""
연장 2 실험 — 한 번 학습한 모델을 여러 잡음 환경에서 쓰면

evaluate.py는 SNR마다 모델을 새로 학습했다(학습·시험 조건 일치 = 낙관적 설정).
실제 배포는 한 번 학습한 모델을 계측 품질이 제각각인 여러 현장에 쓴다.

비교 (시험 데이터는 모두 같은 독립 세트: seed=2, 클래스당 400개 × SNR)
  RF 개별   : 시험 SNR과 같은 SNR로 학습 (evaluate.py 방식, 학습 1,400개)
  RF 깨끗   : 40dB 데이터로만 학습 → 모든 SNR에서 시험 (최악의 배포)
  RF 혼합   : 학습 범위 40~15dB를 섞어 한 번 학습 → 모든 SNR에서 시험
              (12·10·5dB는 학습 범위 밖)
  규칙 고정 / 규칙 적응(z=3) : 같은 시험 세트에서 측정 — "규칙은 전체, RF는 테스트셋" 비교 비대칭도 함께 해소

결과: results/mixed_snr.csv, graphs/03_mixed_snr/mixed_snr_curve.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pq_signal import make_dataset
import adaptive_rule as AR
import baseline
import classifier

TEST_SNR = [40, 30, 26, 24, 23, 22, 20, 18, 15, 12, 10, 5]
TRAIN_RANGE = [40, 30, 26, 24, 23, 22, 20, 18, 15]       # 혼합 학습에 쓰는 SNR
N_TRAIN = 280            # 클래스당 → 1,400개 (evaluate.py의 학습셋 크기와 같음)
N_TEST = 400


def train_set(snr_list, n_per_class_total, seed):
    """여러 SNR을 섞되 전체 학습량은 n_per_class_total로 맞춘다 (학습량을 같게 해야 공정)."""
    per = max(1, n_per_class_total // len(snr_list))
    Xs, ys = [], []
    for i, s in enumerate(snr_list):
        X, y = make_dataset(per, s, seed=seed + 100 + i)
        Xs.append(X); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def fit(X, y):
    m = classifier.build(); m.fit(AR.extract7_all(X), y); return m


def run():
    os.makedirs("results", exist_ok=True); os.makedirs("graphs/03_mixed_snr", exist_ok=True)
    m_clean = fit(*make_dataset(N_TRAIN, 40, seed=11))
    Xm, ym = train_set(TRAIN_RANGE, N_TRAIN, seed=20)
    m_mixed = fit(Xm, ym)
    rows = []
    for s in TEST_SNR:
        Xt, yt = make_dataset(N_TEST, s, seed=2)
        Ft = AR.extract7_all(Xt)
        m_own = fit(*make_dataset(N_TRAIN, s, seed=11))
        A = [AR.extract_adaptive(x) for x in Xt]
        r = {"snr": s, "in_train_range": s in TRAIN_RANGE,
             "rf_matched": (m_own.predict(Ft) == yt).mean(),
             "rf_clean": (m_clean.predict(Ft) == yt).mean(),
             "rf_mixed": (m_mixed.predict(Ft) == yt).mean(),
             "rule_fixed": (baseline.predict(Ft) == yt).mean(),
             "rule_adaptive": np.mean([AR.classify(a, "adaptive", 3)[0] for a in A] == yt)}
        rows.append(r)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    t = pd.DataFrame(rows); t.to_csv("results/mixed_snr.csv", index=False)
    plot(t)
    return t


def plot(t):
    plt.figure(figsize=(8, 5))
    plt.axvspan(min(TRAIN_RANGE), max(TRAIN_RANGE), color="#f47230", alpha=0.06, label="Mixed training range")
    plt.plot(t.snr, t.rule_fixed, "o-", color="#8a8a8a", label="Rule: fixed")
    plt.plot(t.snr, t.rule_adaptive, "D-", color="#257de0", label="Rule: adaptive (z=3)")
    plt.plot(t.snr, t.rf_matched, "s--", color="#f47230", alpha=0.6, label="RF: trained per SNR (optimistic)")
    plt.plot(t.snr, t.rf_mixed, "s-", color="#f47230", label="RF: one model, mixed SNR")
    plt.plot(t.snr, t.rf_clean, "x-", color="#b8480f", label="RF: one model, clean only (40dB)")
    plt.gca().invert_xaxis()
    plt.xlabel("Test SNR [dB]  (right = noisier)"); plt.ylabel("Accuracy (same test set)")
    plt.title("One model across noise levels")
    plt.grid(alpha=0.3); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig("graphs/03_mixed_snr/mixed_snr_curve.png", dpi=120)


if __name__ == "__main__":
    run()
