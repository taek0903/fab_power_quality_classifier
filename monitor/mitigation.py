"""조치 후보 추천 — config/mitigation_catalog.yaml 을 읽어 이벤트에 맞는 후보를 고른다.

출력은 '검토 후보'다. 처방이 아니며 최종 판단은 담당 엔지니어가 한다.

    python -m monitor.mitigation          # 목록 검증 + 예시 3건 출력
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "..", "config", "mitigation_catalog.yaml")

EVENTS = {"normal", "sag", "swell", "interruption", "harmonic"}
CAUSES = {"normal", "slg_fault", "three_phase_fault", "motor_start",
          "transformer_inrush", "recloser_interruption", "nonlinear_load"}
VALUE_KINDS = {"standard", "case", "vendor", "paper"}
COND_KEYS = {"event", "cause", "retained_pu_min", "duration_s_max",
             "curve", "equipment_tripped", "repeat_min", "priority", "breaker_tripped"}
PRIORITIES = ("A", "B", "C")


@dataclass
class Event:
    event: str                       # 단상 분류 결과
    cause: str | None = None         # 3상 원인 분류 결과 (없으면 None)
    retained_pu: float | None = None # 최저 잔존전압
    duration_s: float | None = None
    curve: str | None = None         # inside / outside (허용 곡선 대비)
    equipment_tripped: bool = False
    repeat: int = 1                  # 같은 원인, 집계 기간 내 건수
    uncertain: bool = False          # 판정 불확실
    priority: str | None = None      # 영향 부하 그룹의 최고 우선순위 (A/B/C, 모르면 None)
    breaker_tripped: bool = False    # 해당 변압기 차단기 동작 여부
    transformer: str | None = None   # 기준 단위 (equipment_map 에서 계산)


@dataclass
class Candidate:
    id: str
    title: str
    level: int
    summary: str
    values: list = field(default_factory=list)
    site_checks: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    author_judgment: bool = False


def load_catalog(path: str = DEFAULT_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cat = yaml.safe_load(f)
    problems = validate(cat)
    if problems:
        raise ValueError("조치 목록 오류:\n- " + "\n- ".join(problems))
    return cat


def validate(cat: dict) -> list[str]:
    """목록 구조 검사. 문제 목록을 돌려준다 (비어 있으면 통과)."""
    p = []
    src = cat.get("sources", {})
    ids = set()
    for it in cat.get("items", []):
        i = it.get("id", "?")
        if i in ids:
            p.append(f"{i}: id 중복")
        ids.add(i)
        if it.get("level") not in (0, 1, 2, 3):
            p.append(f"{i}: level 은 0–3")
        cond = it.get("applies_to", {})
        if not cond:
            p.append(f"{i}: applies_to 비어 있음")
        for k in cond:
            if k not in COND_KEYS:
                p.append(f"{i}: 알 수 없는 조건 {k}")
        for e in cond.get("event", []):
            if e not in EVENTS:
                p.append(f"{i}: 알 수 없는 event {e}")
        for c in cond.get("cause", []):
            if c not in CAUSES:
                p.append(f"{i}: 알 수 없는 cause {c}")
        for pr in cond.get("priority", []):
            if pr not in PRIORITIES:
                p.append(f"{i}: priority 는 A/B/C")
        if cond.get("curve") not in (None, "inside", "outside"):
            p.append(f"{i}: curve 는 inside/outside")
        refs = it.get("sources", [])
        if not refs and it.get("source_kind") != "author":
            p.append(f"{i}: 출처 없음 (작성자 판단이면 source_kind: author)")
        for s in refs:
            if s not in src:
                p.append(f"{i}: 없는 출처 {s}")
        for v in it.get("values", []):
            if v.get("kind") not in VALUE_KINDS:
                p.append(f"{i}: 수치 kind 오류 ({v.get('text', '')[:20]})")
            if v.get("source") not in refs:
                p.append(f"{i}: 수치 출처 {v.get('source')} 가 항목 sources 에 없음")
    r = cat.get("rules", {})
    for m in r.get("always_include", []) + r.get("curve_inside_first", []):
        if m not in ids:
            p.append(f"rules: 없는 항목 {m}")
    return p


def _match(cond: dict, ev: Event) -> bool:
    # 모든 조건은 AND. 단, 원인을 모르거나(단상 데이터) 판정이 불확실하면
    # cause 조건은 따지지 않고 event 조건으로만 본다 — event 조건이 없는 항목은 제외.
    if "event" in cond and ev.event not in cond["event"]:
        return False
    if "cause" in cond:
        cause_known = ev.cause is not None and not ev.uncertain
        if cause_known:
            if ev.cause not in cond["cause"]:
                return False
        elif "event" not in cond:
            return False
    if "retained_pu_min" in cond and (ev.retained_pu is None or ev.retained_pu < cond["retained_pu_min"]):
        return False
    if "duration_s_max" in cond and (ev.duration_s is None or ev.duration_s > cond["duration_s_max"]):
        return False
    if "curve" in cond and ev.curve != cond["curve"]:
        return False
    if cond.get("equipment_tripped") and not ev.equipment_tripped:
        return False
    if "repeat_min" in cond and ev.repeat < cond["repeat_min"]:
        return False
    if "priority" in cond and ev.priority not in cond["priority"]:
        return False
    if cond.get("breaker_tripped") and not ev.breaker_tripped:
        return False
    return True


# ── 설비 구성 (변압기 기준 단위) ───────────────────────────────
def load_equipment_map(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        m = yaml.safe_load(f) or {}
    problems = []
    for tr, d in m.get("transformers", {}).items():
        if "meter" not in d:
            problems.append(f"{tr}: meter 없음")
        for ld in d.get("loads", []):
            if ld.get("priority") not in PRIORITIES:
                problems.append(f"{tr}/{ld.get('group')}: priority 는 A/B/C")
    if problems:
        raise ValueError("설비 구성 오류:\n- " + "\n- ".join(problems))
    return m


def resolve_unit(emap: dict, meter: str, affected_groups: list[str] | None = None) -> dict:
    """계측점 → 변압기, 영향 그룹의 최고 우선순위.

    affected_groups 를 주면 (정지 보고된 그룹) 그 그룹들만, 없으면 변압기 아래 전체로 본다.
    찾지 못하면 transformer=None, priority=None (우선순위 조정 안 함).
    """
    for tr, d in emap.get("transformers", {}).items():
        if d.get("meter") == meter:
            loads = d.get("loads", [])
            if affected_groups:
                loads = [ld for ld in loads if ld.get("group") in affected_groups]
            pr = min((ld["priority"] for ld in loads), default=None)  # "A" < "B" < "C"
            return {"transformer": tr, "breaker": d.get("breaker"), "priority": pr,
                    "relay_inrush_restraint": d.get("relay_inrush_restraint", "unknown"),
                    "coordination_note": d.get("coordination_note", ""),
                    "groups": [ld.get("group") for ld in loads]}
    return {"transformer": None, "breaker": None, "priority": None,
            "relay_inrush_restraint": "unknown", "coordination_note": "", "groups": []}


def recommend(ev: Event, cat: dict | None = None) -> dict:
    cat = cat or load_catalog()
    rules = cat.get("rules", {})
    if ev.event == "normal" and ev.cause in (None, "normal"):
        return {"basis": [], "candidates": [], "note": "조치 없음", "sources": {},
                "catalog_version": str(cat.get("version", ""))}

    items = {it["id"]: it for it in cat["items"]}
    hit = [it for it in cat["items"] if _match(it["applies_to"], ev)]
    always = [items[m] for m in rules.get("always_include", [])]
    hit = [it for it in hit if it["id"] not in {a["id"] for a in always}]

    front = set()
    if ev.curve == "inside" and ev.equipment_tripped:
        front = set(rules.get("curve_inside_first", []))
    # 순서: ① 허용 곡선 안쪽 + 장비 정지 시 내성 확인 항목
    #       ② 원인이 확인된 경우 그 원인을 겨냥한 항목 (근본 대책)
    #       ③ 비용 단계가 낮은 것부터
    cause_known = ev.cause is not None and not ev.uncertain
    def by_cause(it):
        return cause_known and ev.cause in it["applies_to"].get("cause", [])
    pr_rule = rules.get("priority", {})
    # 우선순위 C 그룹만 영향 → 낮은 단계만
    if ev.priority == "C":
        cmax = pr_rule.get("C_max_level", 1)
        hit = [it for it in hit if it["level"] <= cmax]
    # 우선순위 A + 같은 원인 반복 → 설비 단위 후보를 원인 겨냥 항목 다음으로
    boost_a = ev.priority == "A" and ev.repeat >= pr_rule.get("A_repeat_min", 2)
    def boosted(it):
        return boost_a and it["level"] == 3
    hit.sort(key=lambda it: (it["id"] not in front, not by_cause(it), not boosted(it),
                             it["level"], it["id"]))
    hit = hit[: rules.get("max_candidates", 4)]

    out = []
    for it in always + hit:
        out.append(Candidate(
            id=it["id"], title=it["title"], level=it["level"], summary=it["summary"],
            values=it.get("values", []), site_checks=it.get("site_checks", []),
            sources=it.get("sources", []), author_judgment=it.get("source_kind") == "author"))
    used = {s for c in out for s in c.sources}
    basis = []
    if ev.transformer:
        basis.append(f"기준 단위 {ev.transformer}")
    if ev.priority == "C":
        basis.append("영향 그룹 우선순위 C — 단계 1 이하만")
    elif boost_a:
        basis.append(f"우선순위 A + 같은 원인 {ev.repeat}건 — 설비 단위 후보 우선")
    if ev.uncertain and ev.cause is not None:
        basis.append("판정 불확실 — 원인 조건 항목 제외 (uncertain_policy)")
    return {
        "basis": basis,
        "candidates": out,
        "note": rules.get("output_note", "검토 후보"),
        "sources": {s: cat["sources"][s] for s in sorted(used)},
        "catalog_version": str(cat.get("version", "")),
    }


def to_text(res: dict) -> str:
    lines = [f"[{res['note']}]"]
    if res.get("basis"):
        lines.append("  조정: " + " / ".join(res["basis"]))
    for c in res["candidates"]:
        tag = " (작성자 판단)" if c.author_judgment else ""
        lines.append(f"{c.id} · 단계 {c.level} · {c.title}{tag}")
        for v in c.values:
            lines.append(f"    - {v['text']}  〔{v['kind']}, {v['source']}〕")
        for s in c.site_checks:
            lines.append(f"    □ {s}")
        if c.sources:
            lines.append(f"    근거: {', '.join(c.sources)}")
    return "\n".join(lines)


if __name__ == "__main__":
    cat = load_catalog()
    print(f"목록 검증 통과 — 항목 {len(cat['items'])}개, 출처 {len(cat['sources'])}개\n")
    examples = [
        ("3상 단락, 0.60 pu, 0.15 s, F47 안쪽, 장비 정지",
         Event("sag", "three_phase_fault", 0.60, 0.15, "inside", True, 1)),
        ("전동기 기동, 0.85 pu, 1.2 s",
         Event("sag", "motor_start", 0.85, 1.2, "inside", False, 1)),
        ("재폐로 순간정전, 0.02 pu, 0.5 s, 30일 내 3건",
         Event("interruption", "recloser_interruption", 0.02, 0.5, "outside", True, 3)),
    ]
    emap = load_equipment_map(os.path.join(HERE, "..", "config", "equipment_map.example.yaml"))
    a = resolve_unit(emap, "PQM-01")                         # TR-1: A 그룹 포함
    c = resolve_unit(emap, "PQM-02", ["창고·조명"])           # TR-2: C 그룹만 정지
    examples += [
        ("TR-1(A 그룹) 3상 단락, 0.60 pu, 0.15 s, F47 바깥, 30일 내 3건",
         Event("sag", "three_phase_fault", 0.60, 0.15, "outside", False, 3,
               priority=a["priority"], transformer=a["transformer"])),
        ("TR-2 창고·조명(C 그룹)만 정지, 원인 모름, 0.40 pu",
         Event("sag", None, 0.40, 0.1, "outside", True, 1,
               priority=c["priority"], transformer=c["transformer"])),
        ("TR-1 여자돌입, 0.80 pu, 변압기 차단기 동작",
         Event("sag", "transformer_inrush", 0.80, 0.3, None, False, 1,
               priority=a["priority"], breaker_tripped=True, transformer=a["transformer"])),
    ]
    for name, ev in examples:
        print("■", name)
        print(to_text(recommend(ev, cat)), "\n")
