"""
전력품질(PQ) 이벤트 신호 생성기
IEEE 1159 파라메트릭 모델 기반

IEEE 1159란?
전압 이벤트를 지속시간과 크기(잔존전압 pu)로 분류하는 전력품질 모니터링 권장 표준.
sag(순시전압강하)/swell(순시전압상승)/interruption(순간정전)의 경계값(0.1, 0.9, 1.1pu)이
여기서 정의되며, 이 모듈의 각 함수와 baseline.py의 판정 임계값이 이 정의를 그대로 따른다.

기본파: 60Hz (국내 계통)
샘플링: 3840Hz = 64 samples/cycle
길이: 10 cycles
진폭: 1.0 pu 기준
"""

import numpy as np

F0 = 60.0            # 기본파 주파수 [Hz]
FS = 3840.0          # 샘플링 주파수 [Hz]
N_CYCLES = 10        # 신호 길이 [cycles]
N = int(FS * N_CYCLES / F0)   # 총 샘플 수 = 640

t = np.arange(N) / FS
w = 2 * np.pi * F0   # 각주파수 ω [rad/s]


def _window(rng, min_cyc, max_cyc):
    """이벤트 시작/종료 시점을 주기 단위로 랜덤 결정"""
    dur = rng.uniform(min_cyc, max_cyc) / F0      # 지속시간 [s]
    # 이벤트가 신호 시작/끝 0.5 사이클 이내에서 시작·종료되지 않도록 경계 여백 확보
    t1 = rng.uniform(0.5 / F0, N_CYCLES / F0 - dur - 0.5 / F0)
    return t1, t1 + dur


def _mask(t1, t2):
    """t1~t2 구간만 1인 사각 마스크 (u(t-t1) - u(t-t2))"""
    return ((t >= t1) & (t < t2)).astype(float)


def normal(rng):
    """정상 파형 (진폭 미세 변동만)"""
    A = rng.uniform(0.98, 1.02)
    return A * np.sin(w * t)


def sag(rng):
    """순시전압강하 — 잔존전압 0.1~0.9 pu, 0.5~9 cycles
    fab에서 가장 문제되는 이벤트. SEMI F47의 대상.

    0.1~0.9pu 경계는 IEEE 1159의 sag 정의를 그대로 따른 값이며,
    baseline.py의 규칙 기반 분류기가 sag/swell/interruption을 가르는
    임계값(0.1, 0.9, 1.1pu)과 동일하다. 신호 생성과 판정 로직이
    같은 기준을 공유해야 규칙 기반 분류가 물리적으로 의미를 갖는다."""
    alpha = rng.uniform(0.1, 0.9)      # 강하 깊이
    t1, t2 = _window(rng, 0.5, 9.0)
    return (1 - alpha * _mask(t1, t2)) * np.sin(w * t)


def swell(rng):
    """순시전압상승 — 1.1~1.8 pu, 0.5~9 cycles
    1.1pu 하한은 IEEE 1159 swell 정의 및 baseline.py의 판정 임계값과 동일하다."""
    alpha = rng.uniform(0.1, 0.8)
    t1, t2 = _window(rng, 0.5, 9.0)
    return (1 + alpha * _mask(t1, t2)) * np.sin(w * t)


def interruption(rng):
    """순간정전 — 잔존전압 0.0~0.1 pu
    0.1pu 상한은 IEEE 1159 interruption 정의 및 baseline.py의 판정 임계값과 동일하다.
    sag와의 차이는 깊이가 아니라 상태다 — 회로가 열린 것이지 전압만 낮은 것이 아니다."""
    alpha = rng.uniform(0.9, 1.0)
    t1, t2 = _window(rng, 0.5, 9.0)
    return (1 - alpha * _mask(t1, t2)) * np.sin(w * t)


def harmonic(rng):
    """고조파 왜형 — 3, 5, 7차 중첩
    fab의 비선형 부하(인버터, RF 전원, UPS 정류부)에서 발생."""
    a3 = rng.uniform(0.05, 0.15)
    a5 = rng.uniform(0.05, 0.15)
    a7 = rng.uniform(0.05, 0.15)
    # 기본파 진폭을 낮춰 전체 RMS를 1로 정규화 (Parseval 정리).
    # 정규화하지 않으면 고조파가 실릴수록 RMS가 커져, 모델이 주파수 성분이 아니라
    # RMS(진폭)만 보고 정상과 구분해버려 문제가 무의미해진다.
    # 물리적으로도 고조파가 실린다고 실효값이 커지지는 않는다.
    base = np.sqrt(1 - (a3**2 + a5**2 + a7**2))
    return (base * np.sin(w * t)
            + a3 * np.sin(3 * w * t)
            + a5 * np.sin(5 * w * t)
            + a7 * np.sin(7 * w * t))


CLASSES = {
    0: ("normal", normal),
    1: ("sag", sag),
    2: ("swell", swell),
    3: ("interruption", interruption),
    4: ("harmonic", harmonic),
}


def make_dataset(n_per_class=400, snr_db=40, seed=0):
    """데이터셋 생성. snr_db=None이면 노이즈 없음."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, (name, fn) in CLASSES.items():
        for _ in range(n_per_class):
            sig = fn(rng)
            if snr_db is not None:
                p_sig = np.mean(sig ** 2)                       # 신호 전력 (RMS²)
                p_noise = p_sig / (10 ** (snr_db / 10))        # SNR 정의: SNR[dB] = 10·log10(P_sig/P_noise)
                sig = sig + rng.normal(0, np.sqrt(p_noise), N) # AWGN 추가 (σ = √P_noise)
            X.append(sig)
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = make_dataset(n_per_class=5, seed=1)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"클래스: {[v[0] for v in CLASSES.values()]}")

'''
[프로그램 요약]

이 모듈은 IEEE 1159 기반의 전력품질(PQ) 이벤트 신호를 인공 생성하는 데이터셋 생성기입니다.

- 기본 설정 : 60Hz 기본파, 샘플링 주파수 3840Hz (64 samples/cycle), 10 사이클 길이
- 생성 클래스 : 정상(normal), 순시전압강하(sag), 순시전압상승(swell),
               순간정전(interruption), 고조파왜형(harmonic) — 총 5종
- 노이즈     : AWGN을 SNR[dB] 기준으로 추가 (기본값 40dB)
- 출력       : numpy 배열 X (샘플 × 640), y (레이블) 형태의 지도학습용 데이터셋

make_dataset(n_per_class, snr_db, seed) 함수 하나로 전체 데이터셋을 생성할 수 있습니다.
'''
