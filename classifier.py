"""
학습 기반 분류기

규칙 기반 분류기와 동일한 특징을 입력으로 사용한다.
입력을 통일해야 성능 차이가 특징 때문인지 판정 방식 때문인지 구분할 수 있다.

모델은 랜덤 포레스트를 사용한다.
특징 수가 적고 스케일이 서로 다르며 결정 경계가 임계값 형태에 가까우므로
트리 기반 모델이 문제 구조와 잘 맞는다.
특징 중요도를 직접 확인할 수 있다는 점도 선택 이유다.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from features import FEATURE_NAMES, SPC

RANDOM_STATE = 0


def build():
    """데이터 없이 랜덤 포레스트 모델(빈 그릇)만 생성한다. 학습은 하지 않는다."""
    return RandomForestClassifier(
        n_estimators=200,    # 트리 수. 특징이 7개뿐이라 크게 늘려도 이득이 작다.
        max_depth=None,      # 제한 없이 끝까지 분기 — 결정 경계가 임계값 형태라 과적합 위험이 낮다.
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_and_predict(F, y, test_size=0.3):
    """build()로 받은 빈 모델에 실제 데이터(F, y)를 넣어 학습시키고,
    학습에 쓰지 않은 테스트셋으로 예측까지 한 번에 수행한다."""
    # stratify=y: 5개 클래스 비율을 train/test에 동일하게 유지한다.
    # 안 하면 분할 우연에 따라 특정 클래스가 테스트셋에 몰리거나 빠질 수 있다.
    F_tr, F_te, y_tr, y_te = train_test_split(
        F, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    model = build()
    model.fit(F_tr, y_tr)
    return model, F_te, y_te, model.predict(F_te)


if __name__ == "__main__":
    from pq_signal import make_dataset, CLASSES
    from features import extract_all

    X, y = make_dataset(n_per_class=400, snr_db=40, seed=1)
    F = extract_all(X, window=SPC // 2)

    model, F_te, y_te, pred = train_and_predict(F, y)
    print(f"학습 모델 정확도: {(pred==y_te).mean():.4f}  ({(pred==y_te).sum()}/{len(y_te)})\n")

    # 어떤 특징이 판정에 많이 쓰였는지 내림차순으로 확인한다.
    # 한 특징에 쏠리지 않고 여러 특징이 고르게 쓰일수록 잡음에 강한 모델이라는 근거가 된다.
    print("특징 중요도")
    order = np.argsort(model.feature_importances_)[::-1]
    for i in order:
        bar = "#" * int(model.feature_importances_[i] * 60)
        print(f"  {FEATURE_NAMES[i].ljust(13)} {model.feature_importances_[i]:.4f}  {bar}")


'''
[프로그램 요약]

이 모듈은 features.py가 뽑은 특징 벡터를 입력으로 랜덤 포레스트를 학습해
전력품질 이벤트 5종을 분류하는 학습 기반 분류기입니다.
train_and_predict(F, y) 함수 하나로 train/test 분할, 학습, 예측까지 한 번에 수행합니다.

baseline.py와의 차이:
- baseline.py는 사람이 IEEE 1159 임계값을 if/else 규칙으로 직접 정한 것이고,
  이 파일은 랜덤 포레스트가 학습 데이터로부터 결정 경계를 스스로 찾습니다.
- baseline.py는 학습 과정 없이 전체 데이터를 바로 판정하지만, 이 파일은
  train_test_split으로 학습에 쓰지 않은 데이터를 따로 떼어 평가합니다
  (그래야 모델이 답을 외운 것이 아니라 일반화됐는지 확인할 수 있다).
- 두 파일 모두 features.py의 동일한 특징 벡터를 입력으로 쓰므로, 정확도 차이는
  입력이 아니라 판정 방식(고정 임계값 vs 학습된 경계) 차이에서 온다고 해석할 수 있습니다.
- evaluate.py의 비교 결과, 깨끗한 신호(고SNR)에서는 두 방식이 비슷하지만 잡음이
  커질수록 baseline.py의 고정 임계값은 무너지는 반면, 이 파일은 여러 특징을 함께
  고려하기 때문에(특징 중요도가 한 특징에 쏠리지 않음) 성능을 더 오래 유지합니다.

이 방식만의 특징:
- 라벨된 학습 데이터가 반드시 있어야 동작한다. 여기서는 pq_signal.py가 만든 합성
  데이터를 사용하며, 실계통 데이터가 없다는 한계를 그대로 물려받는다.
- 랜덤 포레스트는 200개 트리의 다수결이라, 개별 트리 하나는 baseline.py의 if/else와
  비슷한 형태지만 전체 판정 근거를 한 줄로 설명하기는 어렵다.
  feature_importances_는 "어떤 특징을 많이 썼는가"까지만 알려주고,
  "이 파형이 왜 이 클래스로 판정됐는가"는 알려주지 않는다.
- 여러 트리가 서로 다른 부트스트랩 샘플·특징 부분집합으로 학습되므로, 한 특징이 잡음에
  흔들려도 다른 트리·특징이 보완한다. 이것이 baseline.py 대비 잡음에 강한 이유다.
- random_state를 고정하지 않으면 부트스트랩 샘플링의 무작위성 때문에 학습마다 정확도가
  미세하게 달라질 수 있다 (이 파일에서는 RANDOM_STATE=0으로 고정되어 있다).
'''
