"""설비 구성 — 계측점 → 변압기, 정지 그룹 우선순위, 없는 계측점, 잘못된 priority, 대표 곡선"""
import pytest
import yaml

from monitor import mitigation as MIT
from pqsvc import profile as P
from pqsvc import units as U

PROF = P.load_profile("ieee1159_default")
SITE = P.load_profile("example_site")
EMAP = U.load(PROF)


def test_meter_to_transformer():
    u = U.resolve(EMAP, "PQM-01")
    assert u["transformer"] == "TR-1" and u["breaker"] == "CB-1"
    assert u["priority"] == "A"                                   # 정지 보고 없음 → 변압기 아래 전체 최고
    assert "변압기 아래 전체" in u["priority_basis"]
    assert U.resolve(EMAP, "PQM-02")["transformer"] == "TR-2"
    assert U.resolve(EMAP, "PQM-02")["priority"] == "B"


@pytest.mark.parametrize("groups,expected", [
    (["조명·사무"], "C"),
    (["공조", "조명·사무"], "B"),
    (["노광·식각 장비", "조명·사무"], "A"),
])
def test_affected_groups_priority(groups, expected):
    u = U.resolve(EMAP, "PQM-01", groups)
    assert u["priority"] == expected and set(u["groups"]) == set(groups)
    assert "정지 보고 그룹" in u["priority_basis"]


def test_unknown_meter_no_adjustment():
    u = U.resolve(EMAP, "PQM-99", ["공조"])
    assert u["transformer"] is None and u["priority"] is None
    assert "설비 구성에 없음" in u["priority_basis"]


def test_unknown_group_reported():
    u = U.resolve(EMAP, "PQM-01", ["없는 그룹"])
    assert u["unknown_groups"] == ["없는 그룹"] and u["priority"] is None


def test_restraint_and_note_passed_through():
    u1, u2 = U.resolve(EMAP, "PQM-01"), U.resolve(EMAP, "PQM-02")
    assert u1["relay_inrush_restraint"] == "unknown"
    assert u2["relay_inrush_restraint"] == "yes"                 # YAML 불리언 yes → 문자열
    assert u1["coordination_note"].startswith("예시")


def _write(tmp_path, data):
    p = tmp_path / "emap.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(p)


def test_invalid_priority_rejected(tmp_path):
    bad = {"transformers": {"TR-9": {"meter": "M9", "loads": [{"group": "x", "priority": "D"}]}}}
    with pytest.raises(ValueError, match="priority"):
        MIT.load_equipment_map(_write(tmp_path, bad))


def test_curve_name_and_duplicate_meter_checked():
    bad = {"transformers": {
        "TR-1": {"meter": "M1", "loads": [{"group": "a", "priority": "A", "curve": "ITIC"}]},
        "TR-2": {"meter": "M1", "loads": [{"group": "b", "priority": "B"}]}}}
    probs = U.check(bad, PROF)
    assert any("ITIC" in p and "없습니다" in p for p in probs)
    assert any("겹칩니다" in p for p in probs)
    assert U.check(bad, SITE) == [p for p in probs if "겹칩니다" in p]     # example_site 에는 ITIC 있음


def test_primary_curve():
    u = U.resolve(EMAP, "PQM-01")
    assert U.primary_curve(EMAP, u, PROF)[0] == "SEMI_F47"           # A 그룹의 curve
    u = U.resolve(EMAP, "PQM-01", ["조명·사무"])
    name, why = U.primary_curve(EMAP, u, PROF)
    assert name == "SEMI_F47" and "기본 곡선" in why                 # C 그룹엔 curve 없음 → default
    assert U.primary_curve(EMAP, U.resolve(EMAP, "PQM-02"), SITE)[0] == "SITE_EQUIP_A"
    assert U.primary_curve(EMAP, U.resolve(EMAP, "PQM-99"), PROF)[0] == "SEMI_F47"


def test_summary():
    s = {r["transformer"]: r for r in U.summary(EMAP)}
    assert s["TR-1"]["top_priority"] == "A" and len(s["TR-1"]["loads"]) == 3
    assert s["TR-2"]["relay_inrush_restraint"] == "yes"
