"""예시·테스트용 긴 기록 — 연구 코드의 생성기(pq_signal, pq3_signal) 창을 이어 붙인다.

창 길이가 정수 주기라 이어 붙인 곳에서 위상이 끊기지 않는다. 정답(창마다 레이블)을 함께 돌려준다.
실측 데이터가 아니다.
"""
from __future__ import annotations

import numpy as np

import pq_signal as S1
import pq3_signal as S3


def _noise(x, snr, rng):
    if snr is None:
        return x
    x2 = np.atleast_2d(x)
    p = 0.5                                     # 정격 정현파 전력 (최댓값 1.0)
    out = x2 + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), x2.shape)
    return out if x.ndim == 2 else out[0]


def record1(pattern, snr=None, seed=0):
    """단상. pattern: 10주기 창마다 클래스 번호 (0 정상, 1 sag, 2 swell, 3 interruption, 4 harmonic)"""
    rng = np.random.default_rng(seed)
    x = np.concatenate([S1.CLASSES[int(c)][1](rng) for c in pattern])
    return _noise(x, snr, rng), np.repeat(np.asarray(pattern), S1.N)


def record3(pattern, snr=None, seed=0):
    """3상. pattern: 20주기 창마다 원인 번호 (pq3_signal.CAUSES)"""
    rng = np.random.default_rng(seed)
    x = np.concatenate([S3.GEN[int(c)](rng) for c in pattern], axis=1)
    return _noise(x, snr, rng), np.repeat(np.asarray(pattern), S3.N)


def step_event(n_cycles=30, start_cyc=10.0, dur_cyc=5.0, level=0.5, three_phase=False, phases="abc"):
    """정현파에 계단형 이벤트 하나 (지속시간·잔존전압을 정확히 아는 시험용)."""
    t = np.arange(n_cycles * 64) / S1.FS
    w = 2 * np.pi * S1.F0
    m = ((t >= start_cyc / S1.F0) & (t < (start_cyc + dur_cyc) / S1.F0)).astype(float)
    if not three_phase:
        return (1 + (level - 1) * m) * np.sin(w * t)
    ph = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])
    amp = np.ones((3, len(t)))
    for i, p in enumerate("abc"):
        if p in phases:
            amp[i] = 1 + (level - 1) * m
    return amp * np.sin(w * t + ph[:, None])
