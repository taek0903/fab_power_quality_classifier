"""
규칙 기반 분류기 (베이스라인)

학습 없이 임계값만으로 이벤트를 판정한다.
임계값은 데이터에 맞춰 조정한 값이 아니라
IEEE 1159의 이벤트 정의에서 가져온 값을 우선한다.

이 분류기의 목적은 성능 자체가 아니라 비교 기준을 만드는 것이다.
학습 모델이 이보다 나은 성능을 내지 못한다면 모델을 쓸 이유가 없다.
"""

import numpy as np
from features import FEATURE_NAMES, SPC

# ── 임계값 ──────────────────────────────────────
# IEEE 1159 기준
TH_INTERRUPT = 0.10      # 잔존전압 0.1 pu 미만 → 순간정전
TH_SAG = 0.90            # 잔존전압 0.9 pu 미만 → 순시전압강하
TH_SWELL = 1.10          # 1.1 pu 초과 → 순시전압상승

# 규격에 정의가 없어 임의로 정한 값 (데이터 분포로 정한 것이 아님).
# 정한 뒤 잡음 실험으로 영향을 확인했다 — 기준만 0.08로 바꿔도 20dB 정확도 0.775 → 0.975.
TH_THD = 0.05            # 총 고조파 왜형률 판정 기준

I_MIN = FEATURE_NAMES.index("rms_min")
I_MAX = FEATURE_NAMES.index("rms_max")
I_THD = FEATURE_NAMES.index("thd")

# pq_signal.CLASSES의 레이블 번호와 반드시 일치해야 한다.
# make_dataset이 만든 정답 y와 이 함수의 반환값을 직접 비교하기 때문이다.
LABEL = {"normal": 0, "sag": 1, "swell": 2, "interruption": 3, "harmonic": 4}


def classify_one(f):
    """특징 벡터 하나를 판정한다.

    판정 순서가 중요하다.
    실효값 변동을 먼저 보고, 변동이 없을 때만 주파수 성분을 본다.
    순시전압강하 파형은 진폭 급변 때문에 왜형률이 높게 계산될 수 있으므로,
    왜형률을 먼저 보면 전압강하를 고조파로 오판할 수 있다.
    """
    rms_min, rms_max, thd = f[I_MIN], f[I_MAX], f[I_THD]

    # 1. 실효값이 정격 아래로 떨어졌는가
    if rms_min < TH_INTERRUPT:
        return LABEL["interruption"]
    if rms_min < TH_SAG:
        return LABEL["sag"]

    # 2. 실효값이 정격 위로 올라갔는가
    if rms_max > TH_SWELL:
        return LABEL["swell"]

    # 3. 실효값 변동이 없다면 주파수 성분을 본다
    if thd > TH_THD:
        return LABEL["harmonic"]

    return LABEL["normal"]


def predict(F):
    """특징 행렬 전체를 판정한다."""
    return np.array([classify_one(f) for f in F])


if __name__ == "__main__":
    from pq_signal import make_dataset, CLASSES
    from features import extract_all

    X, y = make_dataset(n_per_class=400, snr_db=40, seed=1)
    F = extract_all(X, window=SPC // 2)      # 반주기 창
    pred = predict(F)

    acc = (pred == y).mean()
    print(f"규칙 기반 정확도: {acc:.4f}  ({(pred==y).sum()}/{len(y)})\n")

    # 전체 정확도만으로는 어떤 클래스에서 무너지는지 알 수 없어 클래스별로 나눠 본다.
    print("클래스별 정확도")
    for label, (name, _) in CLASSES.items():
        m = y == label
        print(f"  {name.ljust(14)} {(pred[m]==label).mean():.4f}")


'''
[프로그램 요약]

이 모듈은 학습 없이 고정 임계값만으로 전력품질 이벤트를 판정하는 규칙 기반 분류기입니다.
임계값은 데이터에 맞춰 튜닝한 값이 아니라 IEEE 1159 표준의 이벤트 정의(0.1/0.9/1.1pu)에서
그대로 가져왔고, 실효값을 먼저 판정한 뒤 변동이 없을 때만 왜형률을 보는 순서로 오분류를 줄입니다.
목적은 최고 성능이 아니라 "학습 모델을 쓸 이유가 있는가"를 판단할 비교 기준을 만드는 것입니다.

classifier.py와의 차이:
- 이 파일은 임계값을 사람이 정해 넣은 규칙(if/else)이고, classifier.py는 랜덤 포레스트가
  학습 데이터로부터 결정 경계를 직접 찾는 학습 모델입니다.
- 이 파일은 학습 과정이 없어 전체 데이터를 그대로 판정에 쓰지만, classifier.py는
  train/test를 분리해 학습에 쓰지 않은 데이터로 성능을 평가합니다.
- 두 파일 모두 features.py의 동일한 특징 벡터를 입력으로 쓰므로, 정확도 차이가 있다면
  그 원인은 입력(특징)이 아니라 판정 방식(고정 임계값 vs 학습된 경계) 자체에 있다고
  해석할 수 있습니다.
- 결과 비교(evaluate.py)에서 깨끗한 신호(고SNR)에서는 두 방식이 비슷하지만, 잡음이
  커질수록 이 파일의 고정 임계값은 무너지고 classifier.py는 여러 특징을 함께 보기 때문에
  더 안정적으로 버팁니다.

이 방식만의 특징:
- 학습 데이터가 전혀 필요 없다. 임계값이 규격에서 오므로 파형 하나 없이도 즉시 동작한다.
- 판정 근거가 완전히 투명하다. 특정 파형이 왜 그 클래스로 분류됐는지 임계값 비교 한 줄로
  설명할 수 있다 — classifier.py는 feature_importances_로 근사적 해석만 가능하다.
- 연산량이 사실상 비교 몇 번뿐이라 학습·추론 비용이 없다.
- 반대로 임계값이 전제하는 조건(깨끗한 신호)을 벗어나면 성능이 급격히 무너진다.
  규칙이 "정상 상태에서 벗어난 정도"만 볼 뿐, 그 벗어남이 이벤트 때문인지 잡음 때문인지
  구분하지 못하기 때문이다.
'''
