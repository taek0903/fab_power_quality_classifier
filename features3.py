"""
연장 3 — 3상 파형 특징 추출

단상 특징 7개가 "얼마나 벗어났나"를 봤다면, 3상 특징은 "상끼리 어떻게 다른가"와 "어떻게 돌아오나"를 본다.
모든 실효값·고조파 값은 연장 1의 잡음 보정을 거친 값이다 (adaptive_rule 참고).

  특징            뜻                                                     주로 가르는 원인
  m1, m2, m3      상별 실효값 최소를 작은 순서로                            강하한 상의 개수와 깊이
  rmax            세 상 전체의 실효값 최대                                  1선 지락의 건전상 전위 상승
  spread          m3 − m1  (상 사이 강하 깊이 차)                           3상 단락·전동기(균형) vs 여자돌입(불균형)
  n_sag           실효값이 0.9 pu(− 보호대) 아래로 내려간 상의 수
  steep           가장 깊은 상의 회복 급준도 = 최저점 이후 한 주기 동안 최대 상승폭 / 강하 깊이
                  사고 제거(차단기 동작)는 1에 가깝고, 전동기·여자돌입처럼 서서히 회복하면 작다
  v0, v2          영상분·역상분 기본파 전압 / 정상분 (주기별 최댓값)         1선 지락(영상분), 불평형
  h2              2차 고조파 / 기본파 (세 상 평균의 주기별 상위 25% 지점)       변압기 여자돌입
                  최댓값을 쓰면 사고 시작·종료가 걸친 한두 주기의 가짜 2차 성분에 끌려간다
  thd             총 고조파 왜형률 (주기별 중앙값, 세 상 평균)                비선형 부하
  h3              3차 / 기본파                                              단상 비선형 부하 (영상분 고조파)
  event_ratio     어느 한 상이라도 정상 범위(±0.05 pu + 보호대)를 벗어난 시간 비율
"""

import numpy as np

from pq3_signal import SPC
import adaptive_rule as AR

A_OP = np.exp(2j * np.pi / 3)
FEATURES3 = ["m1", "m2", "m3", "rmax", "spread", "n_sag", "steep", "v0", "v2", "h2", "thd", "h3", "event_ratio"]


def phasors(v):
    """주기별 상별 기본파 페이저 (3, 주기 수)"""
    n = v.shape[1] // SPC
    cyc = v[:, :n * SPC].reshape(3, n, SPC)
    return np.fft.rfft(cyc, axis=2)[:, :, 1] * 2 / SPC


def sequence(v):
    """주기별 대칭분 크기 (V0, V1, V2)"""
    P = phasors(v)
    V0 = (P[0] + P[1] + P[2]) / 3
    V1 = (P[0] + A_OP * P[1] + A_OP ** 2 * P[2]) / 3
    V2 = (P[0] + A_OP ** 2 * P[1] + A_OP * P[2]) / 3
    return np.abs(V0), np.abs(V1), np.abs(V2)


def extract3(v, z=3.0, window=SPC // 2):
    """3상 파형 하나 → 특징 dict (판정에 쓰는 중간값 포함)"""
    sig = [AR.noise_floor(v[p]) for p in range(3)]
    sigma = float(np.mean([s[0] for s in sig])); p_bin = float(np.mean([s[1] for s in sig]))
    g = z * AR.rms_noise_sd(sigma, window)

    rms = np.array([AR.moving_rms(v[p], window) for p in range(3)])
    rms = np.sqrt(np.maximum(rms ** 2 - 2 * sigma ** 2, 0))
    mins = rms.min(axis=1)
    m1, m2, m3 = np.sort(mins)
    rmax = float(rms.max())

    deep = int(np.argmin(mins)); r = rms[deep]; i0 = int(np.argmin(r))
    depth = max(1.0 - r[i0], 1e-3)
    after = r[i0:]
    rise = (after[SPC:] - after[:-SPC]).max() if len(after) > SPC else 0.0
    steep = float(np.clip(rise / depth, 0, 1.5))

    V0, V1, V2 = sequence(v)
    ok = V1 > 0.05
    v0 = float((V0[ok] / V1[ok]).max()) if ok.any() else 0.0
    v2 = float((V2[ok] / V1[ok]).max()) if ok.any() else 0.0

    h2s, thds, h3s = [], [], []
    for p in range(3):
        Y = AR.cycle_spectra(v[p]); f = Y[:, 1]; okc = f > 0.05
        if not okc.any():
            continue
        h2s.append((np.sqrt(np.maximum(Y[okc, 2] ** 2 - p_bin, 0)) / f[okc]))
        h = np.sum(Y[okc, 2:16] ** 2, axis=1)
        thds.append(np.median(np.sqrt(np.maximum(h - 14 * p_bin, 0)) / f[okc]))
        h3s.append(np.median(np.sqrt(np.maximum(Y[okc, 3] ** 2 - p_bin, 0)) / f[okc]))
    h2 = float(np.percentile(np.mean(np.array([x[:min(map(len, h2s))] for x in h2s]), axis=0), 75)) if h2s else 0.0
    thd = float(np.mean(thds)) if thds else 0.0
    h3 = float(np.mean(h3s)) if h3s else 0.0

    n_sag = int((mins < 0.9 - g).sum())
    event_ratio = float((np.abs(rms - 1.0) > 0.05 + g).any(axis=0).mean())
    return {"m1": float(m1), "m2": float(m2), "m3": float(m3), "rmax": rmax, "spread": float(m3 - m1),
            "n_sag": n_sag, "steep": steep, "v0": v0, "v2": v2, "h2": h2, "thd": thd, "h3": h3,
            "event_ratio": event_ratio,
            # 판정·표시용
            "sigma": sigma, "guard": g, "snr_est": float(np.mean([AR.snr_estimate(v[p]) for p in range(3)])),
            "deep_phase": "abc"[deep], "rms": rms}


def vector(d):
    return np.array([d[k] for k in FEATURES3], dtype=float)


def extract3_all(X, z=3.0):
    D = [extract3(v, z) for v in X]
    return np.array([vector(d) for d in D]), D
