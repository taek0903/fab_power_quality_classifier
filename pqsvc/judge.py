"""2·3층 — 기준 프로파일 평가와 조치 후보.

입력은 1층 결과(EventResult.to_dict() 또는 DB 에서 읽은 같은 모양의 dict)다.
프로파일을 바꿔 재평가할 때는 이 함수만 다시 부른다 → 분류는 그대로, 곡선·우선순위·조치만 바뀐다.

조치 후보는 monitor.mitigation(조치 목록 v0.2)을 그대로 쓴다. 이 모듈은 입력을 이어 주기만 한다.
  event ← 단상 분류, cause ← 3상 원인, retained_pu·duration_s ← 이벤트 구간,
  curve ← 대표 곡선 평가(inside/outside, undefined 면 None), uncertain ← 판정 상태,
  repeat ← 같은 변압기 계통·같은 원인 건수(호출하는 쪽이 DB 에서 셈), priority·transformer ← 설비 구성,
  equipment_tripped·affected_groups·breaker_tripped ← 사용자 입력
"""
from __future__ import annotations

from monitor import mitigation as MIT

from . import units as U
from .profile import Profile, evaluate_all

NOTE = "검토 후보 — 최종 판단은 담당 엔지니어"
KIND_KO = {"standard": "규격값", "case": "사례값", "vendor": "제조사값", "paper": "논문값"}
KIND_HINT = {"standard": "규격에 적힌 기준",
             "case": "특정 설치 한 곳의 값 — 일반화하지 말 것",
             "vendor": "제조사 자료 — 조건이 유리하게 잡혔을 수 있음",
             "paper": "시뮬레이션·실험실 조건의 값"}
LEVEL_KO = {0: "조사·운영", 1: "부품", 2: "장비 단위", 3: "설비·계통 단위"}


def load_catalog(path: str | None = None) -> dict:
    """조치 목록 읽기 + validate(). 출처 누락·없는 코드가 있으면 ValueError — 서비스가 시작되지 않는다."""
    return MIT.load_catalog(path) if path else MIT.load_catalog()


def alarm_level(profile: Profile, event: str) -> str | None:
    for lvl, ev in profile.operation.alarm_levels.items():
        if ev == event:
            return lvl
    return None


def _serialize(res: dict) -> dict:
    cands = []
    for c in res["candidates"]:
        cands.append({
            "id": c.id, "title": c.title, "level": c.level, "level_ko": LEVEL_KO.get(c.level, ""),
            "summary": c.summary,
            "values": [{"text": v.get("text", ""), "kind": v.get("kind"), "kind_ko": KIND_KO.get(v.get("kind"), v.get("kind")),
                        "kind_hint": KIND_HINT.get(v.get("kind"), ""), "source": v.get("source")} for v in c.values],
            "site_checks": list(c.site_checks), "sources": list(c.sources),
            "author_judgment": c.author_judgment,
            "basis_label": "작성자 판단" if c.author_judgment else "문헌 근거",
        })
    return {"note": NOTE, "catalog_version": res.get("catalog_version", ""), "basis": list(res.get("basis", [])),
            "candidates": cands, "sources": res.get("sources", {})}


def evaluate(ev: dict, profile: Profile, emap: dict, catalog: dict, *, meter: str | None = None,
             affected_groups: list[str] | None = None, equipment_tripped: bool = False,
             breaker_tripped: bool = False, repeat: int = 1) -> dict:
    """1층 결과 하나 → 2·3층 결과 (곡선, 설비 단위, 경보 등급, 조치 후보)."""
    unit = U.resolve(emap, meter, affected_groups)
    curves = evaluate_all(profile, ev["event"], ev.get("retained_pu"), ev.get("duration_s"))
    pname, preason = U.primary_curve(emap, unit, profile)
    prim = next((c for c in curves if c["curve"] == pname), None)
    pstat = prim["status"] if prim else "undefined"

    mev = MIT.Event(
        event=ev["event"], cause=ev.get("cause"),
        retained_pu=ev.get("retained_pu"), duration_s=ev.get("duration_s"),
        curve=pstat if pstat in ("inside", "outside") else None,
        equipment_tripped=bool(equipment_tripped), repeat=max(int(repeat), 1),
        uncertain=ev.get("status") == "uncertain",
        priority=unit["priority"], breaker_tripped=bool(breaker_tripped), transformer=unit["transformer"])
    mit = _serialize(MIT.recommend(mev, catalog))
    if unit["transformer"] is None and meter:
        mit["basis"].insert(0, f"계측점 {meter} 가 설비 구성에 없음 — 우선순위 조정 안 함")
    return {
        "profile": profile.stamp(),
        "unit": unit,
        "inputs": {"meter": meter, "affected_groups": list(affected_groups or []),
                   "equipment_tripped": bool(equipment_tripped), "breaker_tripped": bool(breaker_tripped)},
        "curves": curves,
        "primary_curve": {"name": pname, "reason": preason, "status": pstat,
                          "margin_pu": prim["margin_pu"] if prim else None,
                          "curve_pu": prim["curve_pu"] if prim else None},
        "alarm": alarm_level(profile, ev["event"]),
        "repeat": {"count": max(int(repeat), 1), "window_days": profile.operation.repeat_window_days,
                   "scope": unit["transformer"] or (f"계측점 {meter}" if meter else None)},
        "mitigation": mit,
    }
