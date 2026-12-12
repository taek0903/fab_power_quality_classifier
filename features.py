"""
전력품질 파형 특징 추출

시간 영역(실효값 궤적)과 주파수 영역(고조파 성분) 두 축에서 특징을 뽑는다.
규칙 기반 분류기와 학습 모델이 동일한 입력을 쓰도록 이 모듈로 일원화한다.

주파수 영역 특징은 주기 단위로 분할해 계산한 뒤 중앙값을 취한다.
파형 전체에 FFT를 적용하면 진폭이 급변하는 구간의 불연속 때문에
존재하지 않는 고조파 성분이 나타나기 때문이다.
"""

import numpy as np
from pq_signal import FS, F0, N

SPC = int(FS / F0)          # 한 주기당 샘플 수 = 64
NOMINAL = 1.0               # 정격 전압 [pu]
EVENT_BAND = 0.05           # 정상으로 간주할 실효값 허용 범위 [pu]


# ──────────────────────────────────────────────
# 시간 영역
# ──────────────────────────────────────────────

def moving_rms(sig, window=SPC):
    """한 주기 이동 실효값. 정현파 기준 정격 1.0 pu가 되도록 √2를 곱한다."""
    n = len(sig) - window          # 창이 신호 끝을 넘지 않는 시작 위치 개수
    return np.array([np.sqrt(np.mean(sig[i:i + window] ** 2)) * np.sqrt(2)
                     for i in range(n)])


def rms_features(sig, window=SPC):
    """실효값 궤적에서 뽑는 특징 4개.
    window는 이동 실효값 계산 창의 길이(샘플 수)."""
    rms = moving_rms(sig, window)

    # 이벤트의 방향과 깊이를 각각 담는다.
    # 강하는 min이, 상승은 max가 반응한다.
    rms_min = rms.min()
    rms_max = rms.max()

    # 궤적이 얼마나 흔들렸는지. 고조파와 정상은 이 값이 작다.
    rms_std = rms.std()

    # 정상 범위를 벗어난 구간의 비율 = 이벤트 지속시간의 대용치
    off_nominal = np.abs(rms - NOMINAL) > EVENT_BAND
    event_ratio = off_nominal.mean()

    return rms_min, rms_max, rms_std, event_ratio


def transient_feature(sig):
    """인접 샘플 차분의 최대 절댓값.
    이벤트 시작·종료 시점의 계단형 불연속을 잡는다.
    정현파 자체의 기울기로 정규화해 파형 진폭의 영향을 제거한다."""
    diff = np.abs(np.diff(sig))
    natural = 2 * np.pi * F0 / FS          # 정현파 한 샘플당 최대 변화율
    return diff.max() / natural


# ──────────────────────────────────────────────
# 주파수 영역
# ──────────────────────────────────────────────

def _cycle_spectrum(cycle):
    """한 주기 파형의 차수별 성분 크기.
    한 주기를 정확히 담았으므로 인덱스 k가 곧 k차 고조파에 대응한다."""
    # rfft 결과에 2/len(cycle)을 곱해 편측 스펙트럼을 정현파 진폭(pu) 단위로 환산한다.
    Y = np.abs(np.fft.rfft(cycle)) * 2 / len(cycle)
    return Y


def harmonic_features(sig, max_order=15):
    """주기 단위로 분할해 계산한 뒤 중앙값을 취한다.
    이벤트가 걸친 주기는 값이 튀지만, 중앙값이 그 영향을 걸러낸다."""
    n_cycles = len(sig) // SPC
    thd_list, h3_list = [], []

    for c in range(n_cycles):
        cycle = sig[c * SPC:(c + 1) * SPC]
        Y = _cycle_spectrum(cycle)

        fundamental = Y[1]
        if fundamental < 1e-6:              # 순간정전 구간은 건너뛴다
            continue

        # 총 고조파 왜형률: 2차 이상 성분의 제곱합 비율
        harmonics = Y[2:max_order + 1]
        thd_list.append(np.sqrt(np.sum(harmonics ** 2)) / fundamental)

        # 3차 성분 비율. 단상 정류 부하에서 우세하게 나타나는 차수
        h3_list.append(Y[3] / fundamental)

    if not thd_list:                        # 전 구간이 정전인 예외 상황
        return 0.0, 0.0

    return float(np.median(thd_list)), float(np.median(h3_list))


# ──────────────────────────────────────────────
# 통합
# ──────────────────────────────────────────────

FEATURE_NAMES = [
    "rms_min",        # 실효값 최소  — 강하 깊이
    "rms_max",        # 실효값 최대  — 상승 정도
    "rms_std",        # 실효값 변동폭
    "event_ratio",    # 이벤트 지속 비율
    "transient",      # 급변 지점 강도
    "thd",            # 총 고조파 왜형률
    "h3",             # 3차 고조파 비율
]


def extract(sig, window=SPC):
    """파형 하나에서 특징 벡터를 뽑는다.
    window: 이동 실효값 창 길이. 기본값은 한 주기(SPC)."""
    rms_min, rms_max, rms_std, event_ratio = rms_features(sig, window)
    transient = transient_feature(sig)
    thd, h3 = harmonic_features(sig)
    return np.array([rms_min, rms_max, rms_std, event_ratio, transient, thd, h3])


def extract_all(X, window=SPC):
    """파형 배열 전체에 적용한다."""
    return np.array([extract(sig, window) for sig in X])


# 비교 대상 창 길이 — 반주기 / 한 주기 / 두 주기
WINDOWS = {
    "half":   SPC // 2,
    "one":    SPC,
    "two":    SPC * 2,
}


if __name__ == "__main__":
    # 클래스별 특징 평균을 출력해, 각 특징이 의도한 이벤트에서만 반응하는지 육안 확인한다.
    from pq_signal import make_dataset, CLASSES

    X, y = make_dataset(n_per_class=200, snr_db=40, seed=0)
    F = extract_all(X)

    print(f"특징 행렬: {F.shape}\n")
    header = "클래스".ljust(16) + "".join(n.rjust(13) for n in FEATURE_NAMES)
    print(header)
    print("-" * len(header))
    for label, (name, _) in CLASSES.items():
        m = F[y == label].mean(axis=0)
        print(name.ljust(16) + "".join(f"{v:13.3f}" for v in m))


'''
[프로그램 요약]

이 모듈은 pq_signal.py가 생성한 전압 파형에서 분류에 쓸 특징 벡터를 추출합니다.
규칙 기반 분류기(baseline.py)와 학습 모델(classifier.py)이 동일한 입력을 쓰도록
특징 추출 로직을 이 모듈 하나로 일원화합니다.

- 시간 영역 : 이동 실효값(rms_min/max/std), 정상 범위 이탈 비율(event_ratio),
             급변 지점 강도(transient) — sag/swell/interruption처럼 진폭이
             변하는 이벤트를 잡는다.
- 주파수 영역 : 총 고조파 왜형률(thd), 3차 고조파 비율(h3) — harmonic처럼
               파형 형태가 왜곡되는 이벤트를 잡는다. FFT는 신호 전체가 아니라
               한 주기씩 나눠 계산한 뒤 중앙값을 취해, 이벤트 구간의 불연속이
               만들어내는 가짜 고조파 성분의 영향을 줄인다.

extract(sig) 함수 하나로 파형 한 개에서 7차원 특징 벡터를 얻고,
extract_all(X)로 여러 파형에 일괄 적용할 수 있습니다.
'''
