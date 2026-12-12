"""규칙 판정 — 임계값을 기준 프로파일에서 받는 판.

연구 코드의 adaptive_rule.classify, cause_rule.classify 는 임계값을 모듈 상수로 읽는다.
그 파일은 고치지 않고, 같은 판정 순서·같은 식을 임계값만 인자로 받게 옮겼다.
ieee1159_default 로 돌리면 연구 코드와 결과가 같아야 한다 → tests/test_profile.py 에서 확인.

3상 규칙의 '직접 정한 값'(회복 급준도 0.7, 2차 고조파 0.02, 영상분 0.10, 상간 차 0.2)은
규격 근거가 없는 연구 값이라 프로파일로 빼지 않고 cause_rule 의 상수를 그대로 쓴다.
"""
from __future__ import annotations

import baseline
import cause_rule as CR

LABEL = baseline.LABEL                                  # {"normal": 0, "sag": 1, ...}
NAME = {v: k for k, v in LABEL.items()}                 # 0 → "normal"
CAUSE_NAME = {v: k for k, v in CR.CODE.items()}         # 0 → "normal", 1 → "slg_fault", ...


def classify_single(a: dict, th: dict, mode: str = "adaptive") -> tuple[int, str]:
    """adaptive_rule.classify 와 같은 판정. a = adaptive_rule.extract_adaptive(sig)
    mode: fixed (원래 값 + 고정 임계값) / thd (THD 만 보정) / adaptive (보정 + 보호대 z·s)"""
    z = th.get("guard_z", 3.0)
    if mode == "fixed":
        rmin, rmax, thd, g = a["rms_min"], a["rms_max"], a["thd"], 0.0
    elif mode == "thd":
        rmin, rmax, thd, g = a["rms_min"], a["rms_max"], a["thd_c"], 0.0
    else:
        rmin, rmax, thd, g = a["rms_min_c"], a["rms_max_c"], a["thd_c"], z * a["rms_sd"]

    th_int, th_sag, th_swl, th_thd = th["interruption_pu"], th["sag_pu"] - g, th["swell_pu"] + g, th["thd_limit"]
    if rmin < th_int:
        return LABEL["interruption"], f"실효값 최소 {rmin:.3f} < {th_int:.2f} pu"
    if rmin < th_sag:
        return LABEL["sag"], f"실효값 최소 {rmin:.3f} < {th_sag:.3f} pu"
    if rmax > th_swl:
        return LABEL["swell"], f"실효값 최대 {rmax:.3f} > {th_swl:.3f} pu"
    if thd > th_thd:
        return LABEL["harmonic"], f"THD {thd:.4f} > {th_thd:.2f}"
    return LABEL["normal"], "모든 기준 안쪽"


def classify_cause(d: dict, th: dict) -> tuple[int, list[str]]:
    """cause_rule.classify 와 같은 판정. d = features3.extract3(v, z)"""
    TH_INT, TH_SAG, TH_SWELL, TH_THD = th["interruption_pu"], th["sag_pu"], th["swell_pu"], th["thd_limit"]
    g = d["guard"]; path = []
    C = CR.CODE

    if d["m3"] < TH_INT:
        path.append(f"세 상 모두 실효값 최소 < {TH_INT} pu (가장 높은 상 {d['m3']:.3f}) → 회로가 열렸다")
        return C["recloser_interruption"], path

    if d["m1"] < TH_SAG - g:
        path.append(f"가장 깊은 상({d['deep_phase']}) 실효값 최소 {d['m1']:.3f} < {TH_SAG - g:.3f} pu → 강하 발생")
        if d["steep"] >= CR.TH_STEEP:
            path.append(f"회복 급준도 {d['steep']:.2f} ≥ {CR.TH_STEEP} → 사각형 회복 (보호계전기가 고장을 끊었다)")
            if d["n_sag"] == 1 or (d["v0"] > CR.TH_V0 and d["spread"] > CR.TH_SPREAD_SLG):
                path.append(f"강하한 상 {d['n_sag']}개, 영상분 {d['v0']:.2f}, 상간 차 {d['spread']:.2f} → 한 상만 땅에 닿았다")
                return C["slg_fault"], path
            path.append(f"강하한 상 {d['n_sag']}개, 상간 차 {d['spread']:.2f} → 세 상이 함께 내려앉았다")
            return C["three_phase_fault"], path
        path.append(f"회복 급준도 {d['steep']:.2f} < {CR.TH_STEEP} → 서서히 회복 (부하가 전류를 끌어갔다)")
        if d["h2"] > CR.TH_H2:
            path.append(f"2차 고조파 {d['h2']:.3f} > {CR.TH_H2} → 철심 포화 (짝수 차수)")
            return C["transformer_inrush"], path
        path.append(f"2차 고조파 {d['h2']:.3f} ≤ {CR.TH_H2} → 짝수 차수 없음")
        return C["motor_start"], path

    if d["rmax"] > TH_SWELL + g:
        path.append(f"강하는 없지만 실효값 최대 {d['rmax']:.3f} > {TH_SWELL + g:.3f} pu → 건전상 전위 상승")
        return C["slg_fault"], path

    if d["thd"] > TH_THD:
        path.append(f"실효값 변화 없음, THD {d['thd']:.3f} > {TH_THD} → 상시 왜형")
        return C["nonlinear_load"], path

    path.append("모든 기준 안쪽")
    return C["normal"], path
