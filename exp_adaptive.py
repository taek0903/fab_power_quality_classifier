"""
연장 1 실험 — 잡음 적응형 임계값이 규칙 기반의 절벽을 얼마나 뒤로 미는가

비교 대상 (모두 같은 데이터, evaluate.py와 같은 seed=1, 클래스당 400개)
  fixed     : 기존 baseline (고정 임계값)
  thd       : THD만 잡음 보정
  adaptive  : THD 보정 + 실효값 보정 + 보호대 z·s   (z = 2, 3, 4)
  RF        : evaluate.py의 랜덤 포레스트 (SNR별 학습) — 참고선

결과: results/adaptive_sweep.csv, results/adaptive_perclass.csv, graphs/02_adaptive/adaptive_curve.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pq_signal import make_dataset, CLASSES
from features import extract_all, SPC
import adaptive_rule as AR
import classifier

SNR_LEVELS = [40, 30, 26, 24, 23, 22, 20, 18, 15, 12, 10, 5]
Z_LIST = [2, 3, 4]
N_PER_CLASS = 400
NAMES = [CLASSES[i][0] for i in sorted(CLASSES)]


def run():
    os.makedirs("results", exist_ok=True); os.makedirs("graphs/02_adaptive", exist_ok=True)
    rows, per = [], []
    for snr in SNR_LEVELS:
        X, y = make_dataset(N_PER_CLASS, snr, seed=1)
        A = [AR.extract_adaptive(s) for s in X]
        row = {"snr": snr, "snr_est_median": float(np.median([a["snr_est"] for a in A]))}
        preds = {"fixed": None, "thd": None}
        for m in preds:
            preds[m] = np.array([AR.classify(a, m)[0] for a in A])
        for z in Z_LIST:
            preds[f"adaptive_z{z}"] = np.array([AR.classify(a, "adaptive", z)[0] for a in A])
        for k, p in preds.items():
            row[k] = float((p == y).mean())
            for c in sorted(CLASSES):
                per.append({"snr": snr, "method": k, "class": NAMES[c], "acc": float((p[y == c] == c).mean())})
        F = extract_all(X, window=SPC // 2)
        _, _, y_te, p_ml = classifier.train_and_predict(F, y)
        row["rf_per_snr"] = float((p_ml == y_te).mean())
        rows.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    t = pd.DataFrame(rows); t.to_csv("results/adaptive_sweep.csv", index=False)
    pd.DataFrame(per).to_csv("results/adaptive_perclass.csv", index=False)
    plot(t)
    return t


def plot(t):
    plt.figure(figsize=(8, 5))
    plt.plot(t.snr, t.fixed, "o-", color="#8a8a8a", label="Rule: fixed threshold")
    plt.plot(t.snr, t.thd, "^-", color="#7fb3e6", label="Rule: THD noise-corrected")
    plt.plot(t.snr, t.adaptive_z3, "D-", color="#257de0", label="Rule: adaptive (z=3)")
    plt.plot(t.snr, t.rf_per_snr, "s--", color="#f47230", label="Random Forest (per-SNR)")
    plt.gca().invert_xaxis()
    plt.xlabel("SNR [dB]  (right = noisier)"); plt.ylabel("Accuracy")
    plt.title("Noise-adaptive rule vs fixed rule vs RF")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("graphs/02_adaptive/adaptive_curve.png", dpi=120)


if __name__ == "__main__":
    run()
