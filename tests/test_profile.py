"""기준 프로파일 — 정상 파일 통과, 깨진 파일 거부(메시지·줄 번호), 허용 곡선 경계값"""
import os

import pytest

from pqsvc import profile as P

GOOD = open(os.path.join(P.PROFILE_DIR, "ieee1159_default.yaml"), encoding="utf-8").read()


def _line(text, needle):
    """needle 이 처음 나오는 줄 번호 (1부터)"""
    for i, ln in enumerate(text.splitlines(), 1):
        if needle in ln:
            return i
    raise AssertionError(needle)


def _broken(old, new):
    assert old in GOOD
    return GOOD.replace(old, new, 1)


def _problems(text):
    with pytest.raises(P.ProfileError) as e:
        P.parse_profile(text, "시험.yaml")
    return e.value.problems, str(e.value)


# ── 정상 ──
def test_both_profiles_load():
    assert P.list_profiles() == ["example_site", "ieee1159_default"]
    d = P.load_profile("ieee1159_default")
    s = P.load_profile("example_site")
    assert d.stamp() == {"profile_id": "ieee1159_default", "version": "1.0"}
    assert s.profile_id == "example_site" and len(s.tolerance_curves) == 3
    assert os.path.exists(d.equipment_map_path)
    assert d.classification.thresholds()["sag_pu"] == 0.9


def test_unknown_profile():
    with pytest.raises(FileNotFoundError, match="사용 가능"):
        P.load_profile("없는_프로파일")


# ── 깨진 파일 ──
def test_points_not_ascending_reports_line():
    t = _broken("      - [0.50, 0.80]               # 0.50–1.00 s → 0.80", "      - [0.10, 0.80]")
    probs, msg = _problems(t)
    assert "오름차순" in msg
    assert probs[0]["loc"] == "tolerance_curves[0].points"
    assert probs[0]["line"] == _line(t, "points:")


def test_pu_out_of_range():
    t = _broken("[0.20, 0.70]", "[0.20, 1.70]")
    _, msg = _problems(t)
    assert "0–1.5" in msg


def test_missing_and_typo_fields():
    t = _broken("  swell_pu: 1.1", "  swel_pu: 1.1")
    probs, msg = _problems(t)
    locs = {p["loc"]: p for p in probs}
    assert "필수 항목" in locs["classification.swell_pu"]["msg"]
    assert "알 수 없는 항목" in locs["classification.swel_pu"]["msg"]
    assert locs["classification.swel_pu"]["line"] == _line(t, "swel_pu")


def test_type_error_in_korean():
    t = _broken("  repeat_window_days: 30", "  repeat_window_days: 삼십")
    probs, msg = _problems(t)
    assert probs[0]["loc"] == "operation.repeat_window_days" and "정수" in probs[0]["msg"]
    assert probs[0]["line"] == _line(t, "repeat_window_days")


def test_threshold_order_and_range():
    _, msg = _problems(_broken("  interruption_pu: 0.1", "  interruption_pu: 0.95"))
    assert "sag_pu" in msg
    _, msg = _problems(_broken("  swell_pu: 1.1", "  swell_pu: 0.95"))
    assert "보다 커야" in msg


def test_default_curve_must_exist():
    _, msg = _problems(_broken("default_curve: SEMI_F47", "default_curve: ITIC"))
    assert "default_curve" in msg and "ITIC" in msg


def test_equipment_map_must_exist():
    _, msg = _problems(_broken("config/equipment_map.example.yaml", "config/없음.yaml"))
    assert "설비 구성 파일이 없습니다" in msg


def test_yaml_syntax_error():
    probs, msg = _problems(GOOD.replace("  sag_pu: 0.9", "  sag_pu: [0.9", 1))
    assert probs[0]["loc"] == "YAML 문법" and probs[0]["line"] is not None


def test_undefined_range_invalid():
    _, msg = _problems(_broken("undefined_outside: [0.05, 1.0]", "undefined_outside: [1.0, 0.05]"))
    assert "undefined_outside" in msg


def test_profile_id_must_match_filename(tmp_path, monkeypatch):
    d = tmp_path / "profiles"; d.mkdir()
    (d / "site_x.yaml").write_text(GOOD, encoding="utf-8")
    monkeypatch.setattr(P, "PROFILE_DIR", str(d))
    with pytest.raises(P.ProfileError, match="파일 이름"):
        P.load_profile("site_x")


# ── 허용 곡선 경계값 ──
F47 = P.load_profile("ieee1159_default").curve("SEMI_F47")


@pytest.mark.parametrize("dur,ret,status,curve_pu", [
    (0.049, 0.40, "undefined", None),      # 규정 범위 앞
    (0.05, 0.50, "inside", 0.50),          # 첫 점 경계 — 같으면 안쪽
    (0.05, 0.499, "outside", 0.50),
    (0.1999, 0.55, "inside", 0.50),        # 계단 바로 앞
    (0.20, 0.55, "outside", 0.70),         # 계단 경계 — 다음 구간 값
    (0.20, 0.70, "inside", 0.70),
    (0.75, 0.79, "outside", 0.80),
    (1.00, 0.80, "inside", 0.80),          # 규정 범위 끝 포함
    (1.0001, 0.85, "undefined", None),     # 규정 범위 밖
])
def test_f47_boundaries(dur, ret, status, curve_pu):
    r = P.evaluate_curve(F47, "sag", ret, dur)
    assert r["status"] == status and r["curve_pu"] == curve_pu
    if status != "undefined":
        assert r["margin_pu"] == pytest.approx(ret - curve_pu, abs=1e-9)
    else:
        assert r["margin_pu"] is None and "범위" in r["reason"]


def test_curve_not_applied_to_swell_or_missing_values():
    assert P.evaluate_curve(F47, "swell", 1.3, 0.1)["status"] == "undefined"
    assert P.evaluate_curve(F47, "sag", None, 0.1)["status"] == "undefined"


def test_profiles_differ_in_curves():
    """같은 이벤트라도 프로파일(곡선)에 따라 결과가 달라진다 — 재평가의 근거"""
    d, s = P.load_profile("ieee1159_default"), P.load_profile("example_site")
    ev = ("sag", 0.72, 0.15)
    rd = {r["curve"]: r["status"] for r in P.evaluate_all(d, *ev)}
    rs = {r["curve"]: r["status"] for r in P.evaluate_all(s, *ev)}
    assert rd == {"SEMI_F47": "inside"}
    assert rs == {"SEMI_F47": "inside", "ITIC": "inside", "SITE_EQUIP_A": "outside"}
