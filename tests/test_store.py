"""저장소 — 건수 표(0건·합계·필터), 반복 건수, 교차표, 담당자 판단"""
import math

import pytest

from pqsvc import store as ST


def _ev(i, t, event="sag", cause=None, tr="TR-1", meter="PQM-01", status="confirmed", tripped=False,
        dur=0.1, ret=0.6):
    return {"id": i, "occurred_at": t, "event": event, "cause": cause, "transformer": tr, "meter": meter,
            "status": status, "equipment_tripped": tripped, "duration_s": dur, "retained_pu": ret}


EVS = [
    _ev(1, "2026-11-01T10:00:00.000", "sag", "motor_start", dur=0.2, ret=0.85, tripped=True),
    _ev(2, "2026-11-05T10:00:00.000", "sag", "three_phase_fault", ret=0.4, status="uncertain"),
    _ev(3, "2026-11-20T10:00:00.000", "interruption", "recloser_interruption", tr="TR-2", meter="PQM-02", ret=0.01),
    _ev(4, "2026-12-01T10:00:00.000", "harmonic", None, tr=None, meter="PQM-09", ret=0.98, dur=0.5),
]


# ── 건수 표 ──
def test_empty_all_zero():
    t = ST.event_counts([], "event")
    assert list(t["이벤트"]) == ["순시전압강하", "순시전압상승", "순간정전", "고조파 왜형", "합계"]
    assert (t["건수"] == 0).all() and (t["판정 불확실"] == 0).all() and (t["장비 정지"] == 0).all()
    assert t.iloc[-1]["건수"] == 0 and math.isnan(t.iloc[-1]["최저 실효값 (pu)"])
    c = ST.event_counts([], "cause")
    assert len(c) == 8 and c.iloc[-1]["원인"] == "합계" and c["건수"].sum() == 0


def test_counts_sum_and_columns():
    t = ST.event_counts(EVS, "event")
    assert t.iloc[-1]["건수"] == len(EVS) == t["건수"][:-1].sum()
    sag = t.set_index("이벤트").loc["순시전압강하"]
    assert sag["건수"] == 2 and sag["판정 불확실"] == 1 and sag["장비 정지"] == 1
    assert sag["총 길이 (ms)"] == pytest.approx(300.0) and sag["최저 실효값 (pu)"] == pytest.approx(0.4)
    assert t.set_index("이벤트").loc["순시전압상승", "건수"] == 0           # 안 일어난 유형도 0건
    c = ST.event_counts(EVS, "cause").set_index("원인")
    assert c.loc["합계", "건수"] == 4 and c.loc[ST.NO_CAUSE, "건수"] == 1 and c.loc["1선 지락", "건수"] == 0


def test_cross_table():
    ct = ST.cross_table(EVS, ["TR-1", "TR-2", "TR-3"])
    assert list(ct.index) == ["TR-1", "TR-2", "TR-3", "(구성 외)", "합계"]
    assert ct.loc["TR-3", "합계"] == 0 and ct.loc["합계", "합계"] == 4
    assert ct.loc["TR-1", "전동기 기동"] == 1 and ct.loc["(구성 외)", ST.NO_CAUSE] == 1


# ── DB ──
@pytest.fixture
def db():
    s = ST.Store(":memory:")
    fid = s.add_file({"sha256": "a" * 64, "name": "x.csv", "format": "csv", "three_phase": True, "channels": {},
                      "fs_orig": 3840, "fs": 3840, "f0": 60, "v_nominal_rms": 220, "n_samples": 1, "duration_s": 1,
                      "start_time": None, "notes": []}, "PQM-01", 30.0)
    for e in EVS:
        d = {k: v for k, v in e.items() if k != "id"}
        d.update(file_id=fid, affected_groups=[], breaker_tripped=False)
        s.add_event(d)
    yield s
    s.close()


def test_filters(db):
    assert len(db.events()) == 4
    assert [e["id"] for e in db.events(start="2026-11-04", end="2026-11-21")] == [2, 3]
    assert [e["id"] for e in db.events(transformer="TR-1")] == [1, 2]
    assert [e["id"] for e in db.events(transformer="(구성 외)")] == [4]
    assert [e["id"] for e in db.events(status="uncertain")] == [2]
    t = ST.event_counts(db.events(transformer="TR-1"))
    assert t.iloc[-1]["건수"] == 2 and t.set_index("이벤트").loc["순간정전", "건수"] == 0
    t = ST.event_counts(db.events(start="2026-12-01"))
    assert t.iloc[-1]["건수"] == 1 and t.set_index("이벤트").loc["고조파 왜형", "건수"] == 1


def test_count_repeat(db):
    base = {"transformer": "TR-1", "meter": "PQM-01", "cause": "motor_start", "event": "sag"}
    # 11-01 의 전동기 기동 1건 + 자기 자신
    db.add_event({**base, "file_id": 1, "occurred_at": "2026-11-10T00:00:00.000", "duration_s": 0.1,
                  "retained_pu": 0.8, "status": "confirmed"})
    assert db.count_repeat({**base, "occurred_at": "2026-11-10T00:00:00.000"}, 30) == 2
    assert db.count_repeat({**base, "occurred_at": "2026-11-10T00:00:00.000"}, 5) == 1        # 기간 밖
    assert db.count_repeat({**base, "transformer": "TR-2", "occurred_at": "2026-11-10T00:00:00.000"}, 30) == 1
    # 변압기를 모르면 계측점으로, 원인이 없으면 유형으로
    assert db.count_repeat({"transformer": None, "meter": "PQM-09", "cause": None, "event": "harmonic",
                            "occurred_at": "2026-12-02T00:00:00.000"}, 30) == 1


def test_decision_values(db):
    res = {"profile": {"profile_id": "p", "version": "1"}, "primary_curve": {"name": "C", "status": "inside", "margin_pu": 0.1},
           "alarm": None, "repeat": {"count": 1}, "unit": {"transformer": "TR-1", "priority": "A"},
           "mitigation": {"catalog_version": "0.2", "candidates": [{"id": "M00", "title": "t", "level": 0},
                                                                    {"id": "M04", "title": "t", "level": 1}]}}
    db.add_evaluation(1, 0, res)
    assert db.set_decision(1, "M04", "채택", "메모", "홍")["decision"] == "adopt"
    assert db.set_decision(1, "M00", "na")["decision_ko"] == "해당 없음"
    with pytest.raises(ValueError, match="채택/보류/해당 없음"):
        db.set_decision(1, "M04", "승인")
    with pytest.raises(KeyError):
        db.set_decision(1, "M99", "hold")
    # 재평가(새 평가)에서도 같은 후보의 판단은 옮겨진다
    res2 = {**res, "mitigation": {"catalog_version": "0.2", "candidates": [{"id": "M04", "title": "t", "level": 1},
                                                                           {"id": "M05", "title": "t", "level": 1}]}}
    eid = db.add_evaluation(1, 0, res2)
    m = {x["candidate_id"]: x for x in db.mitigations(eid)}
    assert m["M04"]["decision"] == "adopt" and m["M04"]["memo"] == "메모" and m["M05"]["decision"] is None
    assert len(db.evaluations(1)) == 2 and db.current_evaluation(1)["id"] == eid
