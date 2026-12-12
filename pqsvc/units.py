"""설비 구성 — 변압기가 기준 단위다.

    계측점(meter) → 변압기(TR) → 차단기(CB) → 부하 그룹(loads: group, priority A/B/C, curve)

monitor.mitigation 의 load_equipment_map / resolve_unit 을 그대로 쓰고,
기준 프로파일과 엮이는 검사(부하 그룹의 curve 이름이 프로파일에 있는가)와 대표 곡선 선택만 더한다.
보호 협조는 계산하지 않는다 — coordination_note, relay_inrush_restraint 를 그대로 보여 준다.
"""
from __future__ import annotations

from monitor import mitigation as MIT

from .profile import Profile

RESTRAINT = ("yes", "no", "unknown")


def load(profile: Profile) -> dict:
    """프로파일이 가리키는 설비 구성을 읽고 검사한다. 틀리면 ValueError (한국어)."""
    emap = MIT.load_equipment_map(profile.equipment_map_path)
    problems = check(emap, profile)
    if problems:
        raise ValueError("설비 구성 오류:\n- " + "\n- ".join(problems))
    return emap


def check(emap: dict, profile: Profile | None = None) -> list[str]:
    p = []
    meters = {}
    names = {c.name for c in profile.tolerance_curves} if profile else None
    for tr, d in (emap.get("transformers") or {}).items():
        m = d.get("meter")
        if m in meters:
            p.append(f"{tr}: 계측점 {m} 가 {meters[m]} 와 겹칩니다")
        meters[m] = tr
        r = str(d.get("relay_inrush_restraint", "unknown")).lower()
        if r not in RESTRAINT and d.get("relay_inrush_restraint") not in (True, False):
            p.append(f"{tr}: relay_inrush_restraint 는 yes/no/unknown")
        groups = [ld.get("group") for ld in d.get("loads", [])]
        if len(set(groups)) != len(groups):
            p.append(f"{tr}: 부하 그룹 이름 중복")
        for ld in d.get("loads", []):
            if not ld.get("group"):
                p.append(f"{tr}: 이름 없는 부하 그룹")
            c = ld.get("curve")
            if names is not None and c and c not in names:
                p.append(f"{tr}/{ld.get('group')}: 곡선 '{c}' 가 프로파일 {profile.profile_id} 에 없습니다")
    return p


def _restraint(v) -> str:
    # YAML 은 yes/no 를 불리언으로 읽는다 → 문자열로 되돌린다
    if v is True:
        return "yes"
    if v is False:
        return "no"
    return str(v or "unknown")


def resolve(emap: dict, meter: str | None, affected_groups: list[str] | None = None) -> dict:
    """계측점 → 변압기·우선순위 (monitor.mitigation.resolve_unit) + 보고용 정보."""
    u = MIT.resolve_unit(emap, meter or "", affected_groups or [])
    u["relay_inrush_restraint"] = _restraint(u.get("relay_inrush_restraint"))
    u["meter"] = meter
    d = (emap.get("transformers") or {}).get(u["transformer"]) if u["transformer"] else None
    u["upstream"] = d.get("upstream") if d else None
    known = [ld.get("group") for ld in d.get("loads", [])] if d else []
    u["unknown_groups"] = [g for g in (affected_groups or []) if g not in known]
    if u["transformer"] is None:
        u["priority_basis"] = "계측점이 설비 구성에 없음 — 우선순위 조정 안 함"
    elif affected_groups:
        u["priority_basis"] = f"정지 보고 그룹 {', '.join(u['groups']) or '(구성에 없음)'} 의 최고 우선순위"
    else:
        u["priority_basis"] = "정지 보고 없음 — 변압기 아래 전체의 최고 우선순위"
    return u


def primary_curve(emap: dict, unit: dict, profile: Profile) -> tuple[str | None, str]:
    """조치 판단에 쓸 대표 곡선과 그 이유.
    영향 그룹(정지 보고 그룹, 없으면 변압기 아래 전체) 중 우선순위가 가장 높은 그룹의 curve →
    없으면 operation.default_curve → 없으면 프로파일 첫 곡선."""
    d = (emap.get("transformers") or {}).get(unit.get("transformer")) if unit.get("transformer") else None
    if d:
        loads = [ld for ld in d.get("loads", []) if ld.get("group") in unit.get("groups", [])]
        for ld in sorted(loads, key=lambda x: x.get("priority", "Z")):
            if ld.get("curve") and profile.curve(ld["curve"]):
                return ld["curve"], f"부하 그룹 '{ld['group']}'(우선순위 {ld['priority']})의 곡선"
    dc = profile.operation.default_curve
    if dc:
        return dc, "프로파일 기본 곡선 (operation.default_curve)"
    if profile.tolerance_curves:
        return profile.tolerance_curves[0].name, "프로파일 첫 곡선"
    return None, "프로파일에 곡선 없음"


def summary(emap: dict) -> list[dict]:
    """변압기별 부하 그룹·우선순위·협조 메모 (노출 빈도는 저장소에서 붙인다)."""
    out = []
    for tr, d in (emap.get("transformers") or {}).items():
        loads = d.get("loads", [])
        out.append({"transformer": tr, "meter": d.get("meter"), "breaker": d.get("breaker"),
                    "upstream": d.get("upstream"),
                    "relay_inrush_restraint": _restraint(d.get("relay_inrush_restraint")),
                    "coordination_note": d.get("coordination_note", ""),
                    "top_priority": min((ld.get("priority") for ld in loads), default=None),
                    "loads": [{"group": ld.get("group"), "priority": ld.get("priority"), "curve": ld.get("curve")}
                              for ld in loads]})
    return out
