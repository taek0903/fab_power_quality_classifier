"""판정 상태(confirmed/uncertain)와 조치 연결 — classify_waveform → judge.evaluate"""
import copy

import numpy as np
import pytest

from pqsvc import classify as CL
from pqsvc import judge as J
from pqsvc import profile as P
from pqsvc import synth
from pqsvc.io import Waveform
from pqsvc.models import Models


def _wf(x, three=True):
    return Waveform(x=x, fs=3840.0, f0=60.0, fs_orig=3840.0, v_nominal_rms=220.0, three_phase=three,
                    name="t", sha256="0", fmt="csv")


class FixedRF:
    """항상 같은 확률을 내는 가짜 RF — 판정 상태 논리만 시험"""
    def __init__(self, proba, classes):
        self.p, self.classes_ = np.asarray(proba, float), np.asarray(classes)

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


# ── 1층: 분류와 판정 상태 ──
def test_three_phase_record_confirmed(ctx):
    x, _ = synth.record3([0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0], snr=35, seed=7)
    evs, s = CL.classify_waveform(_wf(x), ctx["profile"], ctx["models"])
    assert [e.cause for e in evs] == ["slg_fault", "three_phase_fault", "motor_start",
                                      "transformer_inrush", "recloser_interruption"]
    assert [e.event for e in evs] == ["sag"] * 4 + ["interruption"]
    assert all(e.status == "confirmed" and e.reasons == [] for e in evs)
    assert abs(s["snr_db"] - 35) < 0.5


def test_low_snr_is_uncertain(ctx):
    x, _ = synth.record3([0, 2, 0, 5, 0], snr=12, seed=3)
    evs, s = CL.classify_waveform(_wf(x), ctx["profile"], ctx["models"])
    assert evs and all(e.uncertain for e in evs)
    assert all(any("계측 SNR" in r for r in e.reasons) for e in evs)


def test_snr_floor_comes_from_profile(ctx):
    """같은 18 dB 기록 — 기본(하한 15)은 SNR 이유 없음, example_site(하한 18.5 로 조정)는 있음"""
    x, _ = synth.record3([0, 2, 0], snr=18, seed=3)
    site = ctx["profile"].model_copy(deep=True)
    site.operation.snr_floor_db = 18.5
    e1 = CL.classify_waveform(_wf(x), ctx["profile"], ctx["models"])[0][0]
    e2 = CL.classify_waveform(_wf(x), site, ctx["models"])[0][0]
    assert not any("SNR" in r for r in e1.reasons) and any("SNR" in r for r in e2.reasons)


def test_rule_rf_disagreement_and_low_confidence(ctx):
    x = synth.step_event(40, 10, 5, 0.5)                          # 규칙은 sag
    m = Models(single=FixedRF([0.05, 0.05, 0.55, 0.3, 0.05], [0, 1, 2, 3, 4]), cause=None, meta={})
    evs, _ = CL.classify_waveform(_wf(x, three=False), ctx["profile"], m)
    e = evs[0]
    assert e.event == "sag" and e.event_rf == "swell" and e.uncertain
    assert any("판정이 다름" in r for r in e.reasons)
    assert any("최고 확률 0.55" in r for r in e.reasons)
    assert e.cause is None                                         # 단상 기록 → 원인 없음


def test_rf_only_event_marked(ctx, monkeypatch):
    """규칙이 정상인데 RF 가 이상이면 RF 레이블 + uncertain, 둘 다 정상이면 이벤트에서 뺀다"""
    from pqsvc import detect as D
    x = synth.step_event(40, 10, 5, 0.5)
    segs = D.detect(x, ctx["profile"].classification.thresholds())     # 검출은 기본 프로파일로
    assert len(segs) == 1
    monkeypatch.setattr(D, "detect", lambda *_a, **_k: segs)
    th_prof = ctx["profile"].model_copy(deep=True)
    th_prof.classification.sag_pu = 0.45                               # 분류 규칙은 0.5 pu 강하를 정상으로
    sag_rf = Models(single=FixedRF([0, 1, 0, 0, 0], [0, 1, 2, 3, 4]), cause=None, meta={})
    norm_rf = Models(single=FixedRF([1, 0, 0, 0, 0], [0, 1, 2, 3, 4]), cause=None, meta={})
    e = CL.classify_waveform(_wf(x, False), th_prof, sag_rf)[0][0]
    assert e.event == "sag" and e.event_rule == "normal" and e.uncertain
    evs, s = CL.classify_waveform(_wf(x, False), th_prof, norm_rf)
    assert evs == [] and s["dropped_as_normal"] == 1


def test_short_three_phase_single_only(ctx):
    x = synth.step_event(15, 4, 3, 0.5, three_phase=True)
    w = _wf(x)
    evs, s = CL.classify_waveform(w, ctx["profile"], ctx["models"])
    assert len(evs) == 1 and evs[0].cause is None and not s["three_phase_cause"]
    assert any("20주기" in n for n in evs[0].notes)


def test_long_event_note(ctx):
    x = synth.step_event(60, 5, 30, 0.6)
    e = CL.classify_waveform(_wf(x, False), ctx["profile"], ctx["models"])[0][0]
    assert any("학습 데이터" in n for n in e.notes)


# ── 2·3층: 프로파일 평가와 조치 ──
def _ev(**kw):
    base = {"event": "sag", "cause": "three_phase_fault", "retained_pu": 0.60, "duration_s": 0.15,
            "status": "confirmed"}
    base.update(kw)
    return base


def test_evaluate_output_shape(ctx):
    r = J.evaluate(_ev(), ctx["profile"], ctx["emap"], ctx["catalog"], meter="PQM-01", equipment_tripped=True)
    assert r["profile"] == {"profile_id": "ieee1159_default", "version": "1.0"}
    assert r["unit"]["transformer"] == "TR-1" and r["unit"]["priority"] == "A"
    assert r["primary_curve"]["name"] == "SEMI_F47" and r["primary_curve"]["status"] == "inside"
    assert r["primary_curve"]["margin_pu"] == pytest.approx(0.10)
    assert r["alarm"] == "notice"
    m = r["mitigation"]
    assert m["note"] == "검토 후보 — 최종 판단은 담당 엔지니어" and m["catalog_version"] == "0.2"
    assert [c["id"] for c in m["candidates"]][:3] == ["M00", "M01", "M03"]       # 곡선 안쪽 + 정지 → 내성 확인 먼저
    assert m["candidates"][0]["basis_label"] == "작성자 판단"
    kinds = {v["kind_ko"] for c in m["candidates"] for v in c["values"]}
    assert kinds and kinds <= {"규격값", "사례값", "제조사값", "논문값"}
    assert any(v["kind"] == "case" and "일반화" in v["kind_hint"] for c in m["candidates"] for v in c["values"])
    assert set(m["sources"]) == {s for c in m["candidates"] for s in c["sources"]}


def test_uncertain_event_no_cause_items(ctx):
    r1 = J.evaluate(_ev(cause="motor_start", retained_pu=0.85, duration_s=1.2), ctx["profile"], ctx["emap"], ctx["catalog"])
    r2 = J.evaluate(_ev(cause="motor_start", retained_pu=0.85, duration_s=1.2, status="uncertain"),
                    ctx["profile"], ctx["emap"], ctx["catalog"])
    assert "M12" in [c["id"] for c in r1["mitigation"]["candidates"]]
    assert "M12" not in [c["id"] for c in r2["mitigation"]["candidates"]]


def test_c_group_and_repeat_and_breaker(ctx):
    r = J.evaluate(_ev(cause=None, retained_pu=0.4, duration_s=0.1), ctx["profile"], ctx["emap"], ctx["catalog"],
                   meter="PQM-02", affected_groups=["창고·조명"], equipment_tripped=True)
    assert all(c["level"] <= 1 for c in r["mitigation"]["candidates"])
    r = J.evaluate(_ev(duration_s=0.15), ctx["profile"], ctx["emap"], ctx["catalog"], meter="PQM-01", repeat=3)
    assert r["repeat"] == {"count": 3, "window_days": 30, "scope": "TR-1"}
    assert any("설비 단위" in b for b in r["mitigation"]["basis"])
    r = J.evaluate(_ev(cause="transformer_inrush", retained_pu=0.8, duration_s=0.3), ctx["profile"], ctx["emap"],
                   ctx["catalog"], meter="PQM-01", breaker_tripped=True)
    assert [c["id"] for c in r["mitigation"]["candidates"]][1] == "M18"


def test_unknown_meter_no_priority(ctx):
    r = J.evaluate(_ev(), ctx["profile"], ctx["emap"], ctx["catalog"], meter="PQM-99", repeat=3)
    assert r["unit"]["transformer"] is None and r["unit"]["priority"] is None
    assert r["mitigation"]["basis"][0].startswith("계측점 PQM-99")
    assert not any("설비 단위" in b for b in r["mitigation"]["basis"])


def test_undefined_curve_passes_none(ctx):
    r = J.evaluate(_ev(duration_s=2.0, cause="motor_start", retained_pu=0.85), ctx["profile"], ctx["emap"],
                   ctx["catalog"], equipment_tripped=True)
    assert r["primary_curve"]["status"] == "undefined"
    assert "M01" not in [c["id"] for c in r["mitigation"]["candidates"]]      # M01 은 곡선 안쪽 조건


def test_reevaluate_keeps_classification(ctx):
    """프로파일만 바꾸면 1층(입력 dict)은 그대로, 곡선·조치만 달라진다"""
    ev = _ev(retained_pu=0.72, duration_s=0.15)
    before = copy.deepcopy(ev)
    site = P.load_profile("example_site")
    from pqsvc import units as U
    r1 = J.evaluate(ev, ctx["profile"], ctx["emap"], ctx["catalog"], meter="PQM-02", equipment_tripped=True)
    r2 = J.evaluate(ev, site, U.load(site), ctx["catalog"], meter="PQM-02", equipment_tripped=True)
    assert ev == before
    assert r1["primary_curve"]["name"] == "SEMI_F47" and r1["primary_curve"]["status"] == "inside"
    assert r2["primary_curve"]["name"] == "SITE_EQUIP_A" and r2["primary_curve"]["status"] == "outside"
    assert r2["profile"] == {"profile_id": "example_site", "version": "0.1"}
    ids1 = [c["id"] for c in r1["mitigation"]["candidates"]]
    ids2 = [c["id"] for c in r2["mitigation"]["candidates"]]
    assert "M01" in ids1 and "M01" not in ids2 and ids1 != ids2


@pytest.mark.parametrize("event,level", [("sag", "notice"), ("interruption", "warning"), ("swell", None)])
def test_alarm_level(ctx, event, level):
    assert J.alarm_level(ctx["profile"], event) == level
