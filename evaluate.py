"""
규칙 기반 분류기와 학습 모델 비교 평가

같은 특징, 같은 데이터로 두 방식을 비교한다.
잡음 수준을 낮춰가며 어느 지점에서 성능이 갈리는지 확인한다.

깨끗한 조건에서 두 방식이 모두 완벽하다면 학습 모델을 쓸 근거가 없다.
차이가 나타나는 조건을 찾는 것이 이 평가의 목적이다.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")               # 화면 없이(headless) 그림을 파일로만 저장하기 위한 백엔드
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from pq_signal import make_dataset, CLASSES
from features import extract_all, SPC
import baseline
import classifier

WINDOW = SPC // 2                    # 반주기 창 — 창 길이 비교 실험 결과
SNR_LEVELS = [40, 30, 26, 24, 23, 22, 20, 15, 10, 5]
# 거의 무잡음(40dB)부터 매우 심한 잡음(5dB)까지.
# 26~22dB를 촘촘히 둔 이유 — 두 방식이 갈라지는 구간이 여기라, 간격이 넓으면 분기점이 보이지 않는다.
BRANCH_SNR = 20                      # 분기점 — 두 방식의 성능이 갈리기 시작하는 지점
N_PER_CLASS = 400
CLASS_NAMES = [CLASSES[i][0] for i in sorted(CLASSES)]


def evaluate_at(snr_db, seed=1):
    """한 잡음 수준에서 두 방식의 정확도와 예측 결과를 구한다."""
    X, y = make_dataset(n_per_class=N_PER_CLASS, snr_db=snr_db, seed=seed)
    # 특징 행렬 F를 한 번만 계산해 규칙 기반·학습 모델 양쪽에 그대로 넘긴다.
    # 입력이 같아야 정확도 차이의 원인이 입력이 아니라 판정 방식이라고 말할 수 있다.
    F = extract_all(X, window=WINDOW)

    # 규칙 기반 — 학습이 없으므로 전체 데이터에 그대로 적용
    pred_rule = baseline.predict(F)
    acc_rule = (pred_rule == y).mean()

    # 학습 모델 — 테스트셋에서만 평가
    model, F_te, y_te, pred_ml = classifier.train_and_predict(F, y)
    acc_ml = (pred_ml == y_te).mean()

    return {
        "snr": snr_db,
        "acc_rule": acc_rule, "y_rule": y, "pred_rule": pred_rule,
        "acc_ml": acc_ml, "y_ml": y_te, "pred_ml": pred_ml,
        "model": model,
    }


def print_confusion(y_true, y_pred, title):
    """혼동행렬 출력. 행 = 실제 클래스, 열 = 예측 클래스.
    대각선이 맞힌 개수, 대각선 밖의 값이 어떤 클래스로 잘못 판정됐는지를 보여준다."""
    cm = confusion_matrix(y_true, y_pred, labels=sorted(CLASSES))
    print(f"\n{title}")
    print("실제\\예측".ljust(15) + "".join(n[:6].rjust(9) for n in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(name.ljust(15) + "".join(f"{v:9d}" for v in cm[i]))
    return cm


def plot_curve(results, path="graphs/01_base/snr_curve.png"):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    snrs = [r["snr"] for r in results]
    plt.figure(figsize=(8, 5))
    plt.plot(snrs, [r["acc_rule"] for r in results], "o-", label="Rule-based")
    plt.plot(snrs, [r["acc_ml"] for r in results], "s-", label="Random Forest")
    plt.gca().invert_xaxis()                 # 오른쪽으로 갈수록 잡음이 심함
    plt.xlabel("SNR [dB]  (right = noisier)")
    plt.ylabel("Accuracy")
    plt.title("Classification accuracy vs noise level")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=110)


def main():
    results = [evaluate_at(s) for s in SNR_LEVELS]

    print("잡음 수준별 정확도\n")
    print("SNR".ljust(10) + "규칙 기반".ljust(14) + "학습 모델".ljust(14) + "차이")
    print("-" * 48)
    for r in results:
        diff = r["acc_ml"] - r["acc_rule"]
        print(f"{r['snr']}dB".ljust(10)
              + f"{r['acc_rule']:.4f}".ljust(14)
              + f"{r['acc_ml']:.4f}".ljust(14)
              + f"{diff:+.4f}")

    # 규칙 기반 정확도가 가장 낮은(=가장 어려운) 잡음 조건을 골라 그 지점만 상세히 들여다본다.
    # 표 전체를 보는 것만으로는 "왜" 틀리는지 알 수 없어, 실패가 가장 뚜렷한 지점의
    # 혼동행렬을 따로 찍어 어떤 클래스가 어떤 클래스로 오분류되는지 확인한다.
    target = min(results, key=lambda r: r["acc_rule"])
    print(f"\n{'='*48}")
    print(f"가장 어려운 조건: SNR {target['snr']}dB")
    print_confusion(target["y_rule"], target["pred_rule"], "규칙 기반 혼동행렬")
    print_confusion(target["y_ml"], target["pred_ml"], "학습 모델 혼동행렬")

    # 분기점도 함께 본다.
    # 가장 어려운 조건만 보면 "잡음이 심하면 전부 무너진다"는 결론밖에 나오지 않는다.
    # 어떤 판정이 먼저 깨지는지는 두 방식이 갈라지기 시작하는 지점에서만 드러난다.
    branch = next((r for r in results if r["snr"] == BRANCH_SNR), None)
    if branch is not None and branch is not target:
        print(f"\n{'='*48}")
        print(f"분기점: SNR {branch['snr']}dB")
        print_confusion(branch["y_rule"], branch["pred_rule"], "규칙 기반 혼동행렬")
        print_confusion(branch["y_ml"], branch["pred_ml"], "학습 모델 혼동행렬")

    plot_curve(results)
    print("\ngraphs/01_base/snr_curve.png 저장")


if __name__ == "__main__":
    main()


'''
[프로그램 요약]

이 모듈은 baseline.py(규칙 기반)와 classifier.py(학습 모델)를 같은 조건에서 비교하는
평가 스크립트입니다. 잡음 수준(SNR)을 40dB(거의 무잡음)부터 5dB(매우 심한 잡음)까지
낮춰가며 각 지점의 정확도를 구하고, 두 방식의 성능이 갈리기 시작하는 지점을 찾습니다.

evaluate_at() 하나로 한 SNR에서의 정확도·예측 결과를 얻고,
main()이 이를 SNR_LEVELS 전체에 반복 적용해 표(정확도 비교), 그림(snr_curve.png),
분기점과 가장 어려운 조건의 혼동행렬 세 가지 형태로 결과를 보여줍니다.

특징:
- 이 파일 자체는 분류 로직을 갖지 않는다. baseline.py와 classifier.py를 그대로
  불러와 실행하고 결과만 비교하는 오케스트레이션 스크립트다.
- 특징 벡터(F)를 한 번만 계산해 두 분류기에 동일하게 넘긴다. 그래야 정확도 차이가
  입력 차이가 아니라 판정 방식 차이에서 온다고 말할 수 있다.
- 단일 조건이 아니라 SNR 범위를 스윕한다. "어느 쪽이 더 좋은가"가 아니라
  "어느 조건에서 갈리는가"를 찾는 것이 목적이므로 여러 지점이 필요하다.
- 정량 지표(정확도 표)와 정성 진단(혼동행렬), 시각화(그래프)를 함께 제공해
  숫자로는 안 보이는 오분류 패턴(예: 특정 클래스끼리만 헷갈림)까지 확인할 수 있다.
- 하이퍼파라미터 튜닝이나 모델 개선을 하지 않는다. 두 방식을 있는 그대로 비교하는
  것이 목적이라 평가 스크립트가 결과에 개입하지 않는다.
'''
