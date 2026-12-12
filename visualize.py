"""
문서에 사용된 그림 일괄 생성

README와 PROJECT_NOTES에 포함된 그림을 모두 이 스크립트로 재현한다.
난수 시드를 고정하므로 실행할 때마다 같은 결과가 나온다.

실행:
    python visualize.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from pq_signal import CLASSES, make_dataset, t, FS, F0
from features import extract_all, moving_rms, SPC
import baseline
import classifier

SEED = 7
WINDOW = SPC // 2                       # 반주기 창 — 실험 1의 채택 결과
CLASS_NAMES = [CLASSES[i][0] for i in sorted(CLASSES)]


# ──────────────────────────────────────────────
# 1. 이벤트별 파형
# ──────────────────────────────────────────────

def plot_waveforms(path="graphs/01_base/waveforms.png"):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)

    for ax, (label, (name, fn)) in zip(axes, CLASSES.items()):
        ax.plot(t * 1000, fn(rng), lw=1.0)
        ax.set_title(f"{label}: {name}", loc="left", fontsize=11)
        ax.set_ylim(-2.0, 2.0)
        ax.axhline(0, color="gray", lw=0.4)
        ax.grid(alpha=0.3)
        ax.set_ylabel("v [pu]")

    axes[-1].set_xlabel("time [ms]")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


# ──────────────────────────────────────────────
# 2. 이동 실효값 궤적
# ──────────────────────────────────────────────

def plot_rms(path="graphs/01_base/rms.png"):
    """실효값만으로 어디까지 구분되는지 보여준다.
    고조파 왜형은 정상과 궤적이 같아 실효값으로는 갈리지 않는다."""
    X, y = make_dataset(n_per_class=1, snr_db=40, seed=SEED)
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)

    for ax, (label, (name, _)) in zip(axes, CLASSES.items()):
        ax.plot(moving_rms(X[y == label][0], WINDOW), lw=1.2, color="tab:red")
        ax.set_title(f"{name} - moving RMS ({WINDOW} samples)", loc="left", fontsize=10)
        ax.set_ylim(0, 2.0)
        ax.grid(alpha=0.3)
        ax.set_ylabel("V [pu]")

    axes[-1].set_xlabel("sample")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


# ──────────────────────────────────────────────
# 3. 시간 영역과 주파수 영역 비교
# ──────────────────────────────────────────────

def _spectrum(sig):
    """창함수를 적용한 스펙트럼. 최댓값 기준으로 정규화한다."""
    Y = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    f = np.fft.rfftfreq(len(sig), 1 / FS)
    return f, Y / Y.max()


def plot_fft(path="graphs/01_base/fft_demo.png"):
    """고조파는 주파수 영역에서만 드러나고,
    순시전압강하는 진폭 급변 때문에 스펙트럼이 번진다는 점을 함께 보인다."""
    rng = np.random.default_rng(3)
    targets = [("Normal", CLASSES[0][1](rng)),
               ("Harmonic", CLASSES[4][1](rng)),
               ("Sag", CLASSES[1][1](rng))]

    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    for row, (name, sig) in enumerate(targets):
        axes[row, 0].plot(t * 1000, sig, lw=1.0)
        axes[row, 0].set_title(f"{name} - time domain", loc="left")
        axes[row, 0].set_ylim(-1.6, 1.6)
        axes[row, 0].grid(alpha=0.3)
        axes[row, 0].set_ylabel("v [pu]")

        f, mag = _spectrum(sig)
        axes[row, 1].stem(f, mag, basefmt=" ", markerfmt=".")
        axes[row, 1].set_xlim(0, 700)
        axes[row, 1].set_title(f"{name} - FFT spectrum", loc="left")
        axes[row, 1].grid(alpha=0.3)
        for h in [1, 3, 5, 7, 9, 11]:          # 홀수 차수 위치 표시
            axes[row, 1].axvline(h * F0, color="gray", ls=":", lw=0.6)

    axes[2, 0].set_xlabel("time [ms]")
    axes[2, 1].set_xlabel("frequency [Hz]")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


# ──────────────────────────────────────────────
# 4. 혼동행렬
# ──────────────────────────────────────────────

def _draw_cm(ax, cm, title):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    for i in range(5):
        for j in range(5):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
    return im


def plot_confusion(path="graphs/01_base/confusion.png", snr_levels=(40, 20, 5)):
    """잡음 수준을 바꿔가며 두 방식의 혼동행렬을 나란히 놓는다.
    위쪽 줄이 오른쪽으로 갈수록 무너지는 것이 규칙 기반의 한계다."""
    fig, axes = plt.subplots(2, len(snr_levels), figsize=(13.5, 8.5))

    for col, snr in enumerate(snr_levels):
        X, y = make_dataset(n_per_class=400, snr_db=snr, seed=1)
        F = extract_all(X, window=WINDOW)

        pred_rule = baseline.predict(F)
        _, _, y_te, pred_ml = classifier.train_and_predict(F, y)

        _draw_cm(axes[0, col],
                 confusion_matrix(y, pred_rule, labels=sorted(CLASSES)),
                 f"Rule-based | SNR {snr}dB | acc {(pred_rule==y).mean():.3f}")
        im = _draw_cm(axes[1, col],
                      confusion_matrix(y_te, pred_ml, labels=sorted(CLASSES)),
                      f"Random Forest | SNR {snr}dB | acc {(pred_ml==y_te).mean():.3f}")

    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="row-normalized")
    plt.savefig(path, dpi=115, bbox_inches="tight")
    plt.close()


# ──────────────────────────────────────────────
# 5. 잡음 수준별 정확도 곡선
# ──────────────────────────────────────────────

def plot_snr_curve(path="graphs/01_base/snr_curve.png", snr_levels=(40, 30, 26, 24, 23, 22, 20, 15, 10, 5)):
    acc_rule, acc_ml = [], []

    for snr in snr_levels:
        X, y = make_dataset(n_per_class=400, snr_db=snr, seed=1)
        F = extract_all(X, window=WINDOW)
        acc_rule.append((baseline.predict(F) == y).mean())
        _, _, y_te, pred = classifier.train_and_predict(F, y)
        acc_ml.append((pred == y_te).mean())

    plt.figure(figsize=(8, 5))
    plt.plot(snr_levels, acc_rule, "o-", label="Rule-based")
    plt.plot(snr_levels, acc_ml, "s-", label="Random Forest")
    plt.gca().invert_xaxis()                  # 오른쪽으로 갈수록 잡음이 심함
    plt.xlabel("SNR [dB]  (right = noisier)")
    plt.ylabel("Accuracy")
    plt.title("Classification accuracy vs noise level")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("graphs/01_base", exist_ok=True)
    for name, fn in [("waveforms.png", plot_waveforms),
                     ("rms.png", plot_rms),
                     ("fft_demo.png", plot_fft),
                     ("confusion.png", plot_confusion),
                     ("snr_curve.png", plot_snr_curve)]:
        fn()
        print(f"saved: {name}")
