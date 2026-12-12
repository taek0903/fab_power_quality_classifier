"""
이동 실효값 창 길이 비교 실험

반주기 / 한 주기 / 두 주기 세 가지 창으로 특징을 뽑고,
순시전압강하와 순간정전의 분리도가 어떻게 달라지는지 비교한다.

창이 짧을수록 짧은 이벤트에 빠르게 반응하지만
실효값 자체가 덜 안정되고 잡음에 민감해진다.
이 상충 관계를 수치로 확인하는 것이 목적이다.
"""

import numpy as np
from pq_signal import make_dataset, CLASSES
from features import extract_all, FEATURE_NAMES, WINDOWS, SPC

SEED = 42
N_PER_CLASS = 500
SNR_DB = 40
IEEE_THRESHOLD = 0.1        # 잔존전압 0.1 pu — 순간정전 판정 기준

I_RMS_MIN = FEATURE_NAMES.index("rms_min")
I_RMS_STD = FEATURE_NAMES.index("rms_std")
# pq_signal.CLASSES의 레이블 번호. sag(순시전압강하)와 interruption(순간정전)은
# 둘 다 rms_min으로 갈리는 이벤트라 창 길이 영향을 가장 직접적으로 받는다.
LABEL_SAG, LABEL_ITR = 1, 3
LABEL_NORMAL, LABEL_HARM = 0, 4


def separation_error(rms_min, y, threshold=IEEE_THRESHOLD):
    """규격 임계값(0.1pu) 기준 순시전압강하 / 순간정전 오분류 건수.
    창이 이벤트보다 길면 정상 구간과 섞여 rms_min이 실제 깊이까지 못 내려가거나
    (sag가 itr처럼 보임) 못 올라간다(itr이 sag처럼 보임) — 그 두 경우를 센다."""
    sag = rms_min[y == LABEL_SAG]
    itr = rms_min[y == LABEL_ITR]
    # sag인데 임계값보다 낮게 나옴(=interruption으로 오판) + itr인데 임계값보다 높게 나옴(=sag로 오판)
    return int((sag < threshold).sum() + (itr >= threshold).sum()), len(sag) + len(itr)


def normal_stability(rms_min, rms_std, y):
    """정상 파형에서 실효값이 얼마나 안정적으로 나오는지.
    창이 짧을수록 잡음이 실효값에 그대로 실린다."""
    # harmonic도 정상과 마찬가지로 진폭(rms) 이벤트가 없으므로 함께 묶어
    # "이벤트가 없을 때 rms_min이 얼마나 흔들리는가"의 기준 표본으로 쓴다.
    mask = (y == LABEL_NORMAL) | (y == LABEL_HARM)
    return rms_std[mask].mean(), rms_min[mask].std()


def main():
    X, y = make_dataset(n_per_class=N_PER_CLASS, snr_db=SNR_DB, seed=SEED)

    print(f"데이터: {X.shape[0]}개, SNR {SNR_DB}dB, 클래스 {len(CLASSES)}종\n")

    rows = []
    # 같은 데이터(X, y)에 창 길이만 바꿔가며 특징을 다시 뽑는다 — 데이터가 아니라
    # 창 길이만 변수로 남기기 위해서다.
    for name, w in WINDOWS.items():
        F = extract_all(X, window=w)
        rmin, rstd = F[:, I_RMS_MIN], F[:, I_RMS_STD]

        err, total = separation_error(rmin, y)
        std_mean, min_scatter = normal_stability(rmin, rstd, y)

        sag = rmin[y == LABEL_SAG]
        itr = rmin[y == LABEL_ITR]
        # 두 분포가 임계값 하나로 완전히 갈리면 음수(겹침 없음), 겹치면 양수.
        # 양수가 클수록 두 클래스를 구분하기 어렵다는 뜻이다.
        overlap = float(itr.max() - sag.min())

        rows.append({
            "창": f"{name} ({w}샘플, {w/SPC:.1f}주기)",
            "오분류": f"{err}/{total}",
            "오분류율": err / total,
            "겹침폭": overlap,
            "정상 rms_std": std_mean,
            "정상 rms_min 산포": min_scatter,
        })

    hdr = ["창", "오분류", "오분류율", "겹침폭", "정상 rms_std", "정상 rms_min 산포"]
    widths = [24, 12, 10, 10, 14, 18]
    print("".join(h.ljust(w) for h, w in zip(hdr, widths)))
    print("-" * sum(widths))
    for r in rows:
        print(r["창"].ljust(widths[0])
              + r["오분류"].ljust(widths[1])
              + f"{r['오분류율']:.3f}".ljust(widths[2])
              + f"{r['겹침폭']:.3f}".ljust(widths[3])
              + f"{r['정상 rms_std']:.5f}".ljust(widths[4])
              + f"{r['정상 rms_min 산포']:.5f}".ljust(widths[5]))

    print("\n[해석 기준]")
    print("오분류      낮을수록 좋음 — 짧은 순간정전을 놓치지 않는가")
    print("겹침폭      낮을수록 좋음 — 두 클래스 분포가 얼마나 겹치는가")
    print("정상 산포   낮을수록 좋음 — 이벤트 없는 파형에서 실효값이 안정적인가")


if __name__ == "__main__":
    main()


'''
[프로그램 요약]

이 모듈은 이동 실효값(rms)을 계산할 때 창(window)을 몇 주기로 잡을지에 따라
sag(순시전압강하)와 interruption(순간정전)을 구분하는 판별력이 어떻게 달라지는지
비교하는 실험 스크립트입니다. 반주기/한 주기/두 주기 세 창 길이를 같은 데이터에
적용해 오분류 건수, 두 클래스 분포의 겹침 정도, 정상 파형에서의 실효값 안정성을
표로 비교합니다.

separation_error()가 판별력(짧은 이벤트를 놓치지 않는가)을,
normal_stability()가 안정성(잡음에 덜 흔들리는가)을 각각 수치화하고,
main()이 WINDOWS(features.py에 정의)의 세 창에 대해 이 둘을 반복 계산해 출력합니다.

특징:
- 분류기를 학습하지 않는다. baseline.py나 classifier.py처럼 판정을 내리는 것이
  아니라, 그 판정에 쓰일 창 길이라는 설계 변수 하나를 정하기 위한 사전 실험이다.
- 창 길이 외에는 모두 고정한다. 같은 X, y에 창만 바꿔 특징을 다시 뽑으므로
  결과 차이의 원인이 창 길이 하나로 좁혀진다.
- "판별력 vs 안정성"이라는 상충 관계를 동시에 보여준다 — 짧은 창은 오분류를
  줄이지만(판별력↑) 잡음에 더 흔들린다(안정성↓)는 트레이드오프를 한 표에서
  같이 확인할 수 있게 지표를 나란히 배치했다.
- sag/interruption 두 클래스에만 초점을 맞춘다. 이 둘이 rms_min 하나로 갈리는
  이벤트라 창 길이의 영향을 가장 직접적으로 받기 때문이며, 다른 이벤트(swell,
  harmonic)의 판별력은 이 실험의 범위 밖이다.
- 이 실험에서 확인한 결론(반주기 창 채택)은 이후 baseline.py, classifier.py,
  evaluate.py의 WINDOW 기본값으로 그대로 이어진다.
'''
