"""서비스 흐름 — 예시 파일로 analyze → 저장 → 보고서, 중복·재분석, 재평가(분류 불변), 파형·로그 정책, 시작 거부"""
import logging
import os
import re
import shutil

import pytest
import yaml

from pqsvc import path as P_
from pqsvc import profile as PR
from pqsvc.pipeline import Service
from pqsvc.settings import Settings

EX = P_("examples")
LAYER1 = ["event", "cause", "status", "reasons", "retained_pu", "duration_s", "event_rule", "event_rf",
          "cause_rule", "cause_rf", "occurred_at", "class_thresholds"]


def files(*names):
    return {n: open(os.path.join(EX, n), "rb").read() for n in names}


BIN = ("pq3_fault_harmonic_bin.cfg", "pq3_fault_harmonic_bin.dat")
ASC = ("pq3_slg_recloser_ascii.cfg", "pq3_slg_recloser_ascii.dat")


@pytest.fixture
def svc(tmp_path, trained_models):
    s = Settings.from_env(db_path=str(tmp_path / "pq.db"), report_dir=str(tmp_path / "reports"),
                          waveform_dir=str(tmp_path / "wave"), store_waveforms=False)
    sv = Service(s, models=trained_models)
    yield sv
    sv.store.close()


def test_examples_exist():
    for n in ("pq3_motor_inrush.csv", "pq1_mixed.csv", *BIN, *ASC):
        assert os.path.exists(os.path.join(EX, n)), n


def test_analyze_comtrade_to_report(svc):
    r = svc.analyze(files(*ASC), meter="PQM-01", equipment_tripped=True)
    assert not r["duplicate"] and r["file"]["format"] == "comtrade-ascii" and r["file"]["fs_orig"] == 7680
    causes = [e["event"]["cause"] for e in r["events"]]
    assert causes == ["slg_fault", "recloser_interruption"]
    assert r["events"][0]["event"]["occurred_at"].startswith("2026-11-03T09:15:00")
    for e in r["events"]:
        ev = e["evaluation"]
        assert ev["profile"] == {"profile_id": "ieee1159_default", "version": "1.0"}
        assert ev["unit"]["transformer"] == "TR-1"
        assert ev["mitigation"]["candidates"][0]["id"] == "M00"
        assert len(e["decisions"]) == len(ev["mitigation"]["candidates"])
    # 실행 메타데이터
    run = svc.store.q("SELECT * FROM runs")[0]
    assert run["kind"] == "analyze" and run["model_version"] == svc.models.version
    assert run["profile_id"] == "ieee1159_default" and run["catalog_version"] == "0.2" and run["file_id"] == r["file"]["id"]
    # 보고서
    assert len(r["reports"]) == 2
    html = open(list(r["reports"].values())[0], encoding="utf-8").read()
    for s in ("검토 후보 — 최종 판단은 담당 엔지니어", "작성자 판단", "ieee1159_default", "SEMI_F47",
              "1선 지락", "data:image/png;base64", "보호 협조", "조치 목록 v0.2"):
        assert s in html, s
    assert len(re.findall(r"data:image/png;base64", html)) == 2         # 파형 + 곡선
    assert re.search(r"(사례값|규격값|제조사값|논문값)", html)
    assert "<script" not in html and "http-equiv" not in html            # 외부 자원·스크립트 없음


def test_analyze_csv_single_phase(svc):
    r = svc.analyze(files("pq1_mixed.csv"), meter="PQM-02")
    assert [e["event"]["event"] for e in r["events"]] == ["sag", "interruption", "swell", "harmonic"]
    assert all(e["event"]["cause"] is None for e in r["events"])


def test_duplicate_and_reanalyze(svc):
    r1 = svc.analyze(files(*BIN), meter="PQM-02")
    r2 = svc.analyze(files(*BIN), meter="PQM-02")
    assert r2["duplicate"] and len(svc.store.events()) == len(r1["events"])
    r3 = svc.analyze(files(*BIN), meter="PQM-02", reanalyze=True)
    assert not r3["duplicate"] and len(svc.store.events()) == len(r1["events"])
    assert {e["event"]["id"] for e in r3["events"]}.isdisjoint({e["event"]["id"] for e in r1["events"]})
    # 다른 계측점이면 다른 기록으로 본다
    assert not svc.analyze(files(*BIN), meter="PQM-01")["duplicate"]


def test_no_raw_waveform_and_clean_logs(svc, caplog, tmp_path):
    caplog.set_level(logging.INFO, logger="pqsvc")
    r = svc.analyze(files("pq3_motor_inrush.csv"), meter="PQM-01")
    assert not os.path.exists(tmp_path / "wave")
    assert all(e["waveform_path"] is None for e in svc.store.events())
    ev = svc.event_detail(r["events"][0]["event"]["id"])["event"]
    assert all(isinstance(v, (int, float)) for v in ev["features"].values())        # 특징값만, 배열 없음
    sha = r["file"]["sha256"][:12]
    msgs = [rec.getMessage() for rec in caplog.records]
    assert any(sha in m for m in msgs)
    assert all(len(m) < 300 and not re.search(r"(-?\d+\.\d+[ ,]+){8,}", m) for m in msgs)


def test_store_waveforms_option(tmp_path, trained_models):
    s = Settings.from_env(db_path=str(tmp_path / "pq.db"), report_dir=str(tmp_path / "rep"),
                          waveform_dir=str(tmp_path / "wave"), store_waveforms=True)
    sv = Service(s, models=trained_models)
    r = sv.analyze(files("pq3_motor_inrush.csv"), meter="PQM-01")
    eid = r["events"][0]["event"]["id"]
    p = sv.store.get_event(eid)["waveform_path"]
    assert p and os.path.exists(p)
    w = sv.load_wave(sv.store.get_event(eid))
    assert w["x"].shape[0] == 3 and w["x"].shape[1] <= 4.0 * w["fs"]          # 이벤트 구간만
    html = open(sv.write_event_report(eid), encoding="utf-8").read()            # 나중에 다시 만들어도 파형 그림
    assert len(re.findall(r"data:image/png;base64", html)) == 2
    sv.store.close()


def test_reevaluate_changes_only_layers_2_3(svc):
    svc.analyze(files("pq1_mixed.csv"), meter="PQM-02", equipment_tripped=True)
    svc.analyze(files(*BIN), meter="PQM-02", equipment_tripped=True)
    before = {e["id"]: {k: e[k] for k in LAYER1} for e in svc.store.events()}
    sag = next(e for e in svc.store.events() if e["event"] == "sag" and e["cause"] is None)
    cand = svc.store.mitigations(svc.store.current_evaluation(sag["id"])["id"])
    keep = next(m["candidate_id"] for m in cand if m["candidate_id"] == "M02")
    svc.set_decisions(sag["id"], [{"candidate_id": keep, "decision": "보류", "memo": "예산 검토", "decided_by": "담당"}])

    r = svc.reevaluate("example_site")
    assert r["count"] == len(before) and r["profile"] == {"profile_id": "example_site", "version": "0.1"}
    after = {e["id"]: {k: e[k] for k in LAYER1} for e in svc.store.events()}
    assert after == before                                                     # 분류는 그대로
    ch = {c["event_id"]: c for c in r["changes"]}
    assert ch[sag["id"]]["before"]["curve_status"] == "inside"
    assert ch[sag["id"]]["after"]["curve"] == "SITE_EQUIP_A" and ch[sag["id"]]["after"]["curve_status"] == "outside"
    assert ch[sag["id"]]["before"]["candidates"] != ch[sag["id"]]["after"]["candidates"]
    assert all(not c["warnings"] for c in r["changes"])                        # 분류 임계값이 같음
    d = svc.event_detail(sag["id"])
    assert d["evaluation"]["profile"]["profile_id"] == "example_site" and len(d["history"]) == 2
    dec = {m["candidate_id"]: m for m in d["decisions"]}
    assert dec[keep]["decision"] == "hold" and dec[keep]["memo"] == "예산 검토"     # 판단은 옮겨짐
    assert svc.store.q("SELECT kind FROM runs ORDER BY id")[-1]["kind"] == "reevaluate"


def test_reevaluate_warns_when_classification_differs(svc, tmp_path, monkeypatch):
    svc.analyze(files("pq1_mixed.csv"), meter="PQM-02")
    d = tmp_path / "profiles"; d.mkdir()
    for f in os.listdir(PR.PROFILE_DIR):
        shutil.copy(os.path.join(PR.PROFILE_DIR, f), d)
    y = yaml.safe_load(open(d / "example_site.yaml", encoding="utf-8"))
    y["profile_id"] = "strict_site"; y["classification"]["sag_pu"] = 0.85
    (d / "strict_site.yaml").write_text(yaml.safe_dump(y, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(PR, "PROFILE_DIR", str(d))
    r = svc.reevaluate("strict_site")
    assert all(any("다시 분석" in w for w in c["warnings"]) for c in r["changes"])


def test_summary_units_and_period_csv(svc):
    svc.analyze(files(*ASC), meter="PQM-01", equipment_tripped=True)            # 2026-11-03, TR-1
    svc.analyze(files(*BIN), meter="PQM-02")                                    # 2026-11-20, TR-2
    t = svc.summary()
    assert t.iloc[-1]["건수"] == len(svc.store.events()) == 4
    t1 = svc.summary(transformer="TR-1").set_index("이벤트")
    assert t1.loc["합계", "건수"] == 2 and t1.loc["순간정전", "건수"] == 1 and t1.loc["합계", "장비 정지"] == 2
    t2 = svc.summary(start="2026-11-10", end="2026-12-01").set_index("이벤트")
    assert t2.loc["합계", "건수"] == 2 and t2.loc["순간정전", "건수"] == 0
    u = {x["transformer"]: x for x in svc.units()}
    assert u["TR-1"]["exposure"]["total"] == 2 and u["TR-1"]["exposure"]["by_cause"] == {"1선 지락": 1, "재폐로 순간정전": 1}
    assert u["TR-1"]["coordination_note"]
    ct = svc.cross()
    assert ct.loc["합계", "합계"] == 4
    p = svc.write_period_report()
    raw = open(p, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")                                        # Excel 용 BOM
    txt = raw.decode("utf-8-sig")
    for s in ("유형,전체,순시전압강하", "원인,TR-1,1선 지락", "변압기 × 원인 교차표", "반복 원인 상위"):
        assert s in txt, s


def test_start_refused_on_bad_catalog(tmp_path, trained_models):
    cat = yaml.safe_load(open(P_("config", "mitigation_catalog.yaml"), encoding="utf-8"))
    cat["items"][0].setdefault("sources", []).append("S99")
    p = tmp_path / "cat.yaml"; p.write_text(yaml.safe_dump(cat, allow_unicode=True), encoding="utf-8")
    s = Settings.from_env(db_path=str(tmp_path / "x.db"), catalog=str(p))
    with pytest.raises(ValueError, match="조치 목록 오류"):
        Service(s, models=trained_models)


def test_start_refused_without_models(tmp_path):
    s = Settings.from_env(db_path=str(tmp_path / "x.db"), model_dir=str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError, match="train.py"):
        Service(s)


def _fault_csv(tmp_path, seed):
    """3상 단락 하나가 든 3상 CSV (bytes)"""
    import numpy as np
    from pqsvc import io as IO
    from pqsvc import synth
    x, _ = synth.record3([0, 2, 0], snr=35, seed=seed)
    p = tmp_path / f"f{seed}.csv"
    IO.write_csv(str(p), np.round(x * np.sqrt(2) * 220, 3), 3840.0)
    return {p.name: p.read_bytes()}


@pytest.mark.parametrize("order", [("early", "late", "mid"), ("late", "mid", "early"), ("mid", "early", "late")])
def test_repeat_count_independent_of_upload_order(tmp_path, trained_models, order):
    """같은 변압기·같은 원인 이벤트 3건 (11-01, 11-10, 11-20). 어떤 순서로 올려도 반복 건수는 1, 2, 3."""
    import datetime as dt
    s = Settings.from_env(db_path=str(tmp_path / "pq.db"), report_dir=str(tmp_path / "rep"))
    sv = Service(s, models=trained_models)
    when = {"early": dt.datetime(2026, 11, 1), "mid": dt.datetime(2026, 11, 10), "late": dt.datetime(2026, 11, 20)}
    seed = {"early": 1, "mid": 2, "late": 3}
    for k in order:
        sv.analyze(_fault_csv(tmp_path, seed[k]), meter="PQM-01", recorded_at=when[k], make_report=False)
    evs = sv.store.events(cause="three_phase_fault")
    assert len(evs) == 3
    counts = [sv.store.current_evaluation(e["id"])["repeat_count"] for e in evs]     # 시각 순
    assert counts == [1, 2, 3]
    # 3건째(A 그룹 TR-1, 반복 3) 는 설비 단위 후보 우선 근거가 붙는다
    last = sv.store.current_evaluation(evs[-1]["id"])["result"]["mitigation"]["basis"]
    assert any("설비 단위" in b for b in last)
    # 가운데 파일을 재분석으로 지우고 다시 넣어도 같은 값
    sv.analyze(_fault_csv(tmp_path, 2), meter="PQM-01", recorded_at=when["mid"], reanalyze=True, make_report=False)
    evs = sv.store.events(cause="three_phase_fault")
    assert [sv.store.current_evaluation(e["id"])["repeat_count"] for e in evs] == [1, 2, 3]
    sv.store.close()
