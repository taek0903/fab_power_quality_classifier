"""
연장 3 — 3상 전압 파형 생성기 (원인별)

기존 pq_signal.py는 단상 파형에서 이벤트 '종류'(sag/swell/...)만 만들었다.
여기서는 3상 상전압(va, vb, vc)을 만들고, 같은 sag라도 '원인'이 다르면
상 사이 관계와 회복 모양이 달라진다는 점을 파형에 넣는다.
분류 기준은 Bollen 외(2007)의 전문가 시스템 규칙(회복 모양, 상별 강하 양상)을 참고했다.

  원인                         파형에 남는 흔적
  0 정상                        —
  1 1선 지락 (비접지·고저항 접지)  한 상만 강하, 나머지 두 상은 전위 상승(영상분 전압), 사각형 회복
  2 3상 단락                    세 상이 같은 깊이로 강하, 사각형 회복 (보호계전기가 끊을 때까지)
  3 전동기 기동                 세 상이 같은 깊이로 얕게 강하, 지수함수로 서서히 회복
  4 변압기 여자돌입              세 상이 서로 다른 깊이로 강하, 서서히 회복, 2차 고조파
  5 재폐로 순간정전              세 상 모두 0.1 pu 미만, 재투입 후 사각형 복귀
  6 비선형 부하 고조파           실효값 변화 없음, 5·7차(정류기) + 3차(단상 부하, 영상분)

기본파 60 Hz, 3,840 Hz (64 samples/cycle), 20주기(333 ms) — 전동기 기동처럼 회복이 느린 원인을 보려면
기존 10주기보다 길어야 한다. 파라미터 범위는 교과서적 전형값으로 잡았으며 규격값이 아니다
(IEEE 1159에서 온 것은 0.1 / 0.9 / 1.1 pu 경계뿐이다).
"""

import numpy as np

F0 = 60.0
FS = 3840.0
SPC = int(FS / F0)            # 64
N_CYCLES = 20
N = SPC * N_CYCLES            # 1,280
t = np.arange(N) / FS
w = 2 * np.pi * F0
PHASE = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])    # a, b, c

CAUSES = {
    0: ("normal", "정상"),
    1: ("slg_fault", "1선 지락"),
    2: ("three_phase_fault", "3상 단락"),
    3: ("motor_start", "전동기 기동"),
    4: ("transformer_inrush", "변압기 여자돌입"),
    5: ("recloser_interruption", "재폐로 순간정전"),
    6: ("nonlinear_load", "비선형 부하 고조파"),
}


def _wave(amp, harmonics=None):
    """amp: (3, N) 상별 기본파 진폭 궤적. harmonics: {차수: (3, N) 진폭}.
    k차 고조파는 sin(k(ωt + φ_p))로 넣어 차수별 상순이 물리적으로 맞게 한다
    (3차 = 영상분, 5차 = 역상분, 7차 = 정상분)."""
    v = amp * np.sin(w * t + PHASE[:, None])
    for k, a in (harmonics or {}).items():
        v = v + a * np.sin(k * (w * t + PHASE[:, None]))
    return v


def _span(rng, min_cyc, max_cyc, start=(1.0, 4.0)):
    t1 = rng.uniform(*start) / F0
    return t1, t1 + rng.uniform(min_cyc, max_cyc) / F0


def _box(t1, t2):
    return ((t >= t1) & (t < t2)).astype(float)


def normal(rng):
    return _wave(np.full((3, N), 1.0) * rng.uniform(0.98, 1.02, (3, 1)))


def slg_fault(rng):
    t1, t2 = _span(rng, 3, 10)
    m = _box(t1, t2)
    amp = np.ones((3, N))
    f = rng.integers(3)
    depth = rng.uniform(0.3, 0.9)               # 고장상 잔존전압 0.1~0.7 pu
    rise = rng.uniform(0.10, 0.60)              # 건전상 전위 상승 (완전 비접지면 √3배까지)
    for p in range(3):
        amp[p] = 1 - depth * m if p == f else 1 + rise * m
    return _wave(amp)


def three_phase_fault(rng):
    t1, t2 = _span(rng, 3, 10)
    depth = rng.uniform(0.2, 0.85)
    amp = np.tile(1 - depth * _box(t1, t2), (3, 1)) * rng.uniform(0.99, 1.01, (3, 1))
    return _wave(amp)


def motor_start(rng):
    t1 = rng.uniform(1.0, 4.0) / F0
    depth = rng.uniform(0.13, 0.25)             # 잔존 0.75~0.87 pu — IEEE 1159 sag 범위 안
    tau = rng.uniform(4, 15) / F0               # 회복 시정수 4~15주기
    on = t >= t1
    env = np.where(on, depth * np.exp(-(t - t1) / tau), 0.0)
    amp = np.tile(1 - env, (3, 1)) * rng.uniform(0.995, 1.005, (3, 1))
    return _wave(amp)


def transformer_inrush(rng):
    t1 = rng.uniform(1.0, 4.0) / F0
    depths = rng.uniform(0.04, 0.20, 3)
    depths[rng.integers(3)] = rng.uniform(0.12, 0.22)     # 가장 깊은 상은 반드시 sag 범위
    tau = rng.uniform(6, 20) / F0
    on = t >= t1
    decay = np.where(on, np.exp(-(t - t1) / tau), 0.0)
    amp = 1 - depths[:, None] * decay[None, :]
    a2 = rng.uniform(0.03, 0.10, 3)[:, None] * decay[None, :]    # 2차 고조파 — 철심 포화로 생기는 짝수 차수
    return _wave(amp, {2: a2})


def recloser_interruption(rng):
    t1, t2 = _span(rng, 5, 14)
    resid = rng.uniform(0.0, 0.05)
    amp = np.tile(1 - (1 - resid) * _box(t1, t2), (3, 1))
    return _wave(amp)


def nonlinear_load(rng):
    a3, a5, a7 = rng.uniform(0.02, 0.07), rng.uniform(0.03, 0.10), rng.uniform(0.02, 0.07)
    base = np.sqrt(1 - (a3 ** 2 + a5 ** 2 + a7 ** 2))           # 실효값 1로 정규화 (pq_signal.harmonic과 같은 이유)
    h = {k: np.full((3, N), a) for k, a in [(3, a3), (5, a5), (7, a7)]}
    return _wave(np.full((3, N), base), h)


GEN = {0: normal, 1: slg_fault, 2: three_phase_fault, 3: motor_start,
       4: transformer_inrush, 5: recloser_interruption, 6: nonlinear_load}


def add_noise(v, snr_db, rng):
    if snr_db is None:
        return v
    p = np.mean(v ** 2, axis=1, keepdims=True)
    return v + rng.normal(0, 1, v.shape) * np.sqrt(p / 10 ** (snr_db / 10))


def make_dataset(n_per_class=200, snr_db=40, seed=0, classes=None):
    """X: (샘플, 3, N), y: 원인 레이블"""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in (classes or sorted(GEN)):
        for _ in range(n_per_class):
            X.append(add_noise(GEN[c](rng), snr_db, rng)); y.append(c)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = make_dataset(2, seed=1)
    print(X.shape, y)
