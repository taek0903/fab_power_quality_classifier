"""
연장 3 — 3상 원인 판정 규칙 (전문가 시스템)

Bollen 외(2007)의 전문가 시스템처럼, 사람이 알고 있는 물리를 if/else로 옮긴다.
판정 순서 자체가 설계 판단이다 — 깊이(정전인가) → 회복 모양(차단기가 끊었나, 서서히 돌아오나)
→ 상 사이 관계(한 상인가 세 상인가) → 고조파.

임계값 출처 (기존 프로젝트의 원칙을 그대로 따라 둘로 나눠 적는다)
  IEEE 1159에서 그대로      0.1 / 0.9 / 1.1 pu
  기존 프로젝트 값           THD 0.05
  이번에 직접 정한 값        STEEP 0.7, H2 0.02, V0 0.10, SPREAD_SLG 0.2
                           — features3.py를 40/20/15 dB에서 원인별로 뽑아 범위를 보고 정했다.
                             규격 근거가 없으므로, 기존 THD 0.05처럼 잡음에 가장 먼저 무너질 후보다.
보호대 g는 연장 1과 같다 (실효값 잡음 흔들림 × z).
"""

import numpy as np

from pq3_signal import CAUSES

TH_INT, TH_SAG, TH_SWELL = 0.10, 0.90, 1.10     # IEEE 1159
TH_THD = 0.05                                   # 기존 프로젝트
TH_STEEP = 0.70                                 # 직접 정함 — 회복 급준도
TH_H2 = 0.02                                    # 직접 정함 — 2차 고조파 비율
TH_V0 = 0.10                                    # 직접 정함 — 영상분 / 정상분
TH_SPREAD_SLG = 0.20                            # 직접 정함 — 상 사이 깊이 차

CODE = {v[0]: k for k, v in CAUSES.items()}
SELF_SET = {"TH_STEEP", "TH_H2", "TH_V0", "TH_SPREAD_SLG"}


def classify(d):
    """특징 dict → (원인 레이블, 판정 경로 목록). 경로는 화면에 그대로 보여준다."""
    g = d["guard"]; path = []

    if d["m3"] < TH_INT:
        path.append(f"세 상 모두 실효값 최소 < {TH_INT} pu (가장 높은 상 {d['m3']:.3f}) → 회로가 열렸다")
        return CODE["recloser_interruption"], path

    if d["m1"] < TH_SAG - g:
        path.append(f"가장 깊은 상({d['deep_phase']}) 실효값 최소 {d['m1']:.3f} < {TH_SAG - g:.3f} pu → 강하 발생")
        if d["steep"] >= TH_STEEP:
            path.append(f"회복 급준도 {d['steep']:.2f} ≥ {TH_STEEP} → 사각형 회복 (보호계전기가 고장을 끊었다)")
            if d["n_sag"] == 1 or (d["v0"] > TH_V0 and d["spread"] > TH_SPREAD_SLG):
                path.append(f"강하한 상 {d['n_sag']}개, 영상분 {d['v0']:.2f}, 상간 차 {d['spread']:.2f} → 한 상만 땅에 닿았다")
                return CODE["slg_fault"], path
            path.append(f"강하한 상 {d['n_sag']}개, 상간 차 {d['spread']:.2f} → 세 상이 함께 내려앉았다")
            return CODE["three_phase_fault"], path
        path.append(f"회복 급준도 {d['steep']:.2f} < {TH_STEEP} → 서서히 회복 (부하가 전류를 끌어갔다)")
        if d["h2"] > TH_H2:
            path.append(f"2차 고조파 {d['h2']:.3f} > {TH_H2} → 철심 포화 (짝수 차수)")
            return CODE["transformer_inrush"], path
        path.append(f"2차 고조파 {d['h2']:.3f} ≤ {TH_H2} → 짝수 차수 없음")
        return CODE["motor_start"], path

    if d["rmax"] > TH_SWELL + g:
        path.append(f"강하는 없지만 실효값 최대 {d['rmax']:.3f} > {TH_SWELL + g:.3f} pu → 건전상 전위 상승")
        return CODE["slg_fault"], path

    if d["thd"] > TH_THD:
        path.append(f"실효값 변화 없음, THD {d['thd']:.3f} > {TH_THD} → 상시 왜형")
        return CODE["nonlinear_load"], path

    path.append("모든 기준 안쪽")
    return CODE["normal"], path


def predict(D):
    return np.array([classify(d)[0] for d in D])
