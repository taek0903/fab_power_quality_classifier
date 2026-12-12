"""
연장 1 — 잡음 적응형 규칙 기반 분류기

기존 baseline.py의 약점은 "정상 상태에서 벗어난 정도"만 보고, 그 벗어남이
이벤트 때문인지 잡음 때문인지 구분하지 못한다는 것이었다.
특히 직접 정한 THD 0.05가 22dB에서 먼저 무너졌다.

이 모듈은 임계값 자체는 그대로 두고(0.1 / 0.9 / 1.1 pu는 IEEE 1159, THD 0.05는 기존 값),
파형마다 잡음 바닥을 추정해 특징에서 잡음 몫을 빼거나 보호대를 둔다.
규칙의 근거를 설명할 수 있다는 규칙 기반의 강점은 유지된다.

잡음 바닥 추정
  한 주기 FFT에서 16~31차 칸은 THD 계산(2~15차)에 쓰지 않는다.
  실제 고조파(3·5·7차)는 이 칸에 없고, 백색잡음은 모든 칸에 고르게 퍼진다.
  → 이 칸의 평균 전력이 곧 칸당 잡음 전력이다.
  rfft에 2/N을 곱한 진폭 스펙트럼에서 백색잡음(분산 σ²)의 칸당 기댓값은 E[Y_k²] = 4σ²/N.

보정 1 (THD)     THD_c = sqrt(max(Σ_{k=2..15} Y_k² − 14·p, 0)) / Y_1      p = 칸당 잡음 전력
보정 2 (실효값)   잡음은 실효값을 √(rms² + 2σ²)로 끌어올린다 → 제곱에서 2σ²를 뺀다
보정 3 (보호대)   반주기 창 실효값의 잡음 흔들림 표준편차 s를 계산해, 임계값을 z·s만큼 안쪽으로 옮긴다
                 (관리도의 관리한계선과 같은 발상. z=0이면 보호대 없음)
"""

import numpy as np

from pq_signal import FS, F0
from features import SPC, NOMINAL, EVENT_BAND, transient_feature
import baseline

NOISE_BINS = slice(16, 32)      # 16~31차 — THD 범위(2~15차) 밖, 나이퀴스트(32) 제외
N_THD_BINS = 14                 # 2~15차
LABEL = baseline.LABEL


# ── 빠른 이동 실효값 (features.moving_rms와 같은 값, 누적합으로 계산) ──────────
def moving_rms(sig, window=SPC):
    n = len(sig) - window
    c = np.concatenate([[0.0], np.cumsum(sig.astype(float) ** 2)])
    return np.sqrt((c[window:window + n] - c[:n]) / window) * np.sqrt(2)


def cycle_spectra(sig):
    """주기별 진폭 스펙트럼 행렬 (주기 수 × 33)"""
    n_cycles = len(sig) // SPC
    cyc = sig[:n_cycles * SPC].reshape(n_cycles, SPC)
    return np.abs(np.fft.rfft(cyc, axis=1)) * 2 / SPC


def noise_floor(sig):
    """파형 하나의 잡음 표준편차 σ [pu] 추정. 주기별 추정의 중앙값."""
    Y = cycle_spectra(sig)
    p = np.median(np.mean(Y[:, NOISE_BINS] ** 2, axis=1))   # 칸당 잡음 전력
    return float(np.sqrt(p * SPC / 4)), float(p)


def snr_estimate(sig):
    """추정 SNR [dB] — 신호 전력 / 추정 잡음 전력"""
    sigma, _ = noise_floor(sig)
    p_sig = max(np.mean(sig ** 2) - sigma ** 2, 1e-12)
    return float(10 * np.log10(p_sig / max(sigma ** 2, 1e-12)))


def rms_noise_sd(sigma, window=SPC // 2):
    """정격 정현파에 σ 잡음이 실릴 때 이동 실효값(pu)의 흔들림 표준편차 근사.
    window 샘플 평균의 제곱합 분산 → 델타법으로 실효값 분산으로 옮긴다."""
    return float(np.sqrt((sigma ** 2 + sigma ** 4) / window))


# ── 특징 ────────────────────────────────────────────────
def extract_adaptive(sig, window=SPC // 2, max_order=15):
    """규칙 판정에 필요한 값을 원래 값과 잡음 보정 값으로 함께 돌려준다."""
    sigma, p = noise_floor(sig)
    rms = moving_rms(sig, window)
    rms_c = np.sqrt(np.maximum(rms ** 2 - 2 * sigma ** 2, 0))

    Y = cycle_spectra(sig)
    fund = Y[:, 1]
    ok = fund >= 1e-6
    h2 = np.sum(Y[:, 2:max_order + 1] ** 2, axis=1)
    if ok.any():
        thd = float(np.median(np.sqrt(h2[ok]) / fund[ok]))
        thd_c = float(np.median(np.sqrt(np.maximum(h2[ok] - N_THD_BINS * p, 0)) / fund[ok]))
        h3 = float(np.median(Y[ok, 3] / fund[ok]))
    else:
        thd = thd_c = h3 = 0.0
    return {
        "sigma": sigma, "snr_est": snr_estimate(sig), "rms_sd": rms_noise_sd(sigma, window),
        "rms_min": float(rms.min()), "rms_max": float(rms.max()),
        "rms_min_c": float(rms_c.min()), "rms_max_c": float(rms_c.max()),
        "thd": thd, "thd_c": thd_c, "h3": h3,
        "rms": rms, "rms_c": rms_c,
    }


# ── 판정 ────────────────────────────────────────────────
def classify(a, mode="adaptive", z=3.0):
    """
    mode = "fixed"    : 기존 baseline과 같은 판정 (원래 값 + 고정 임계값)
           "thd"      : THD만 잡음 보정
           "adaptive" : THD 보정 + 실효값 보정 + 보호대 z·s
    돌려주는 값: (레이블, 판정 근거 문자열)
    """
    if mode == "fixed":
        rmin, rmax, thd, g = a["rms_min"], a["rms_max"], a["thd"], 0.0
    elif mode == "thd":
        rmin, rmax, thd, g = a["rms_min"], a["rms_max"], a["thd_c"], 0.0
    else:
        rmin, rmax, thd, g = a["rms_min_c"], a["rms_max_c"], a["thd_c"], z * a["rms_sd"]

    th_int, th_sag, th_swl = baseline.TH_INTERRUPT, baseline.TH_SAG - g, baseline.TH_SWELL + g
    if rmin < th_int:
        return LABEL["interruption"], f"실효값 최소 {rmin:.3f} < {th_int:.2f} pu"
    if rmin < th_sag:
        return LABEL["sag"], f"실효값 최소 {rmin:.3f} < {th_sag:.3f} pu"
    if rmax > th_swl:
        return LABEL["swell"], f"실효값 최대 {rmax:.3f} > {th_swl:.3f} pu"
    if thd > baseline.TH_THD:
        return LABEL["harmonic"], f"THD {thd:.4f} > {baseline.TH_THD:.2f}"
    return LABEL["normal"], "모든 기준 안쪽"


def predict(X, mode="adaptive", z=3.0, window=SPC // 2):
    A = [extract_adaptive(s, window) for s in X]
    return np.array([classify(a, mode, z)[0] for a in A]), A


if __name__ == "__main__":
    from pq_signal import make_dataset
    for snr in [40, 22, 15]:
        X, y = make_dataset(200, snr, seed=1)
        A = [extract_adaptive(s) for s in X]
        est = np.median([a["snr_est"] for a in A])
        accs = {m: np.mean([classify(a, m)[0] for a in A] == y) for m in ["fixed", "thd", "adaptive"]}
        print(f"{snr}dB  추정 SNR 중앙값 {est:.1f}dB  ", "  ".join(f"{k} {v:.4f}" for k, v in accs.items()))


# ── 기존 특징 7개를 빠르게 (features.extract와 같은 값) ─────────────────
def extract7(sig, window=SPC // 2, max_order=15):
    """features.extract(sig, window)와 같은 7차원 벡터. 이동 실효값·FFT를 벡터화했다."""
    rms = moving_rms(sig, window)
    off = np.abs(rms - NOMINAL) > EVENT_BAND
    Y = cycle_spectra(sig)
    fund = Y[:, 1]; ok = fund >= 1e-6
    if ok.any():
        thd = float(np.median(np.sqrt(np.sum(Y[ok, 2:max_order + 1] ** 2, axis=1)) / fund[ok]))
        h3 = float(np.median(Y[ok, 3] / fund[ok]))
    else:
        thd = h3 = 0.0
    return np.array([rms.min(), rms.max(), rms.std(), off.mean(), transient_feature(sig), thd, h3])


def extract7_all(X, window=SPC // 2):
    return np.array([extract7(s, window) for s in X])
