"""조치 후보 — docs/조치_문헌정리.md §4 의 8개 예시가 같은 순서로, uncertain 이면 원인 조건 항목 제외,
목록에 없는 출처·코드면 로딩 거부."""
import os
import re

import pytest
import yaml

from monitor import mitigation as MIT
from pqsvc import judge as J
from pqsvc import path as P_

CAT = J.load_catalog()
EMAP = MIT.load_equipment_map(P_("config", "equipment_map.example.yaml"))
A = MIT.resolve_unit(EMAP, "PQM-01")
C = MIT.resolve_unit(EMAP, "PQM-02", ["창고·조명"])

# §4 표의 행 순서와 같은 순서의 입력
EXAMPLES = [
    MIT.Event("sag", "three_phase_fault", 0.60, 0.15, "inside", True, 1),
    MIT.Event("sag", "motor_start", 0.85, 1.2, "inside", False, 1),
    MIT.Event("interruption", "recloser_interruption", 0.02, 0.5, "outside", True, 3),
    MIT.Event("sag", "transformer_inrush", 0.80, 0.3, None, False, 1),
    MIT.Event("sag", None, 0.40, 0.1, "outside", False, 1),
    MIT.Event("sag", "three_phase_fault", 0.60, 0.15, "outside", False, 3,
              priority=A["priority"], transformer=A["transformer"]),
    MIT.Event("sag", None, 0.40, 0.1, "outside", True, 1, priority=C["priority"], transformer=C["transformer"]),
    MIT.Event("sag", "transformer_inrush", 0.80, 0.3, None, False, 1,
              priority=A["priority"], breaker_tripped=True, transformer=A["transformer"]),
]


def _doc_rows():
    """문서 §4 표에서 '나오는 후보' 열의 M 번호 목록을 행 순서대로 읽는다."""
    text = open(P_("docs", "조치_문헌정리.md"), encoding="utf-8").read()
    sec = text.split("## 4.")[1].split("## 5.")[0]
    rows = [ln for ln in sec.splitlines() if ln.startswith("|") and "M00" in ln]
    return [re.findall(r"M\d\d", ln.split("|")[2]) for ln in rows]


def test_doc_has_eight_examples():
    assert len(_doc_rows()) == 8


@pytest.mark.parametrize("i", range(8))
def test_doc_examples_same_order(i):
    got = [c.id for c in MIT.recommend(EXAMPLES[i], CAT)["candidates"]]
    assert got == _doc_rows()[i]


def test_priority_rules_in_basis():
    assert any("단계 1 이하" in b for b in MIT.recommend(EXAMPLES[6], CAT)["basis"])
    r = MIT.recommend(EXAMPLES[6], CAT)
    assert all(c.level <= 1 for c in r["candidates"])
    assert any("설비 단위 후보 우선" in b for b in MIT.recommend(EXAMPLES[5], CAT)["basis"])
    assert "M18" in [c.id for c in MIT.recommend(EXAMPLES[7], CAT)["candidates"]]


@pytest.mark.parametrize("cause,cause_only", [
    ("motor_start", {"M12"}),
    ("transformer_inrush", {"M13", "M14", "M18"}),
])
def test_uncertain_drops_cause_items(cause, cause_only):
    base = dict(event="sag", cause=cause, retained_pu=0.8, duration_s=0.3, breaker_tripped=True)
    sure = {c.id for c in MIT.recommend(MIT.Event(**base), CAT)["candidates"]}
    unsure = MIT.recommend(MIT.Event(**base, uncertain=True), CAT)
    ids = {c.id for c in unsure["candidates"]}
    assert cause_only & sure                          # 확정이면 원인 겨냥 항목이 나오고
    assert not (cause_only & ids)                     # 불확실이면 빠진다
    assert any("판정 불확실" in b for b in unsure["basis"])


def test_output_fields():
    r = MIT.recommend(EXAMPLES[0], CAT)
    assert r["note"] == "검토 후보 — 최종 판단은 담당 엔지니어"
    assert r["catalog_version"] == "0.2"
    m00 = r["candidates"][0]
    assert m00.id == "M00" and m00.author_judgment


def _broken_catalog(tmp_path, mutate):
    cat = yaml.safe_load(open(MIT.DEFAULT_PATH, encoding="utf-8"))
    mutate(cat)
    p = tmp_path / "cat.yaml"
    p.write_text(yaml.safe_dump(cat, allow_unicode=True), encoding="utf-8")
    return str(p)


def test_unknown_source_rejected(tmp_path):
    def m(c):
        c["items"][1]["sources"].append("S99")
    with pytest.raises(ValueError, match="없는 출처 S99"):
        J.load_catalog(_broken_catalog(tmp_path, m))


def test_unknown_code_and_missing_source_rejected(tmp_path):
    def m(c):
        c["items"][2]["applies_to"]["cause"] = ["lightning"]
        c["items"][3]["sources"] = []
        c["items"][3].pop("source_kind", None)
    with pytest.raises(ValueError) as e:
        J.load_catalog(_broken_catalog(tmp_path, m))
    assert "알 수 없는 cause lightning" in str(e.value) and "출처 없음" in str(e.value)
