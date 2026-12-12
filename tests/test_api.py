"""API — TestClient 로 analyze → events → PATCH → reevaluate 흐름과 나머지 엔드포인트"""
import os

import pytest
from fastapi.testclient import TestClient

from pqsvc import api as API
from pqsvc import path as P_
from pqsvc.pipeline import Service
from pqsvc.settings import Settings

EX = P_("examples")


def up(*names):
    return [("files", (n, open(os.path.join(EX, n), "rb").read(), "application/octet-stream")) for n in names]


@pytest.fixture
def client(tmp_path, trained_models):
    s = Settings.from_env(db_path=str(tmp_path / "pq.db"), report_dir=str(tmp_path / "rep"),
                          waveform_dir=str(tmp_path / "wave"))
    with TestClient(API.create_app(Service(s, models=trained_models))) as c:
        yield c


def test_health_docs_catalog_profiles(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["catalog"]["version"] == "0.2" and h["catalog"]["items"] == 19
    assert h["profiles"] == {"example_site": "ok", "ieee1159_default": "ok"} and h["model"]["version"]
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/analyze", "/events", "/events/{event_id}", "/events/{event_id}/mitigations", "/events/reevaluate",
              "/summary", "/units", "/profiles", "/profiles/validate", "/catalog", "/health"):
        assert p in paths, p
    c = client.get("/catalog").json()
    assert c["note"] == "검토 후보 — 최종 판단은 담당 엔지니어" and len(c["sources"]) == 23
    pr = {p["profile_id"]: p for p in client.get("/profiles").json()}
    assert pr["ieee1159_default"]["status"] == "ok" and pr["example_site"]["version"] == "0.1"
    assert [c["name"] for c in pr["example_site"]["curves"]] == ["SEMI_F47", "ITIC", "SITE_EQUIP_A"]


def test_flow_analyze_events_patch_reevaluate(client):
    # 1. analyze — 단상 CSV, 정지 그룹 지정 (쉼표 구분)
    r = client.post("/analyze", files=up("pq1_mixed.csv"),
                    data={"meter": "PQM-01", "equipment_tripped": "true", "affected_groups": "공조,조명·사무",
                          "recorded_at": "2026-11-15T08:00:00"})
    assert r.status_code == 200, r.text
    a = r.json()
    assert not a["duplicate"] and len(a["events"]) == 4
    e0 = a["events"][0]
    assert e0["event"]["occurred_at"].startswith("2026-11-15T08:00:00")
    assert e0["event"]["affected_groups"] == ["공조", "조명·사무"]
    assert e0["evaluation"]["unit"]["priority"] == "B"                    # 공조 B, 조명 C → B
    assert all(os.path.exists(p) for p in a["reports"].values())

    # 2. events — 필터
    rows = client.get("/events", params={"transformer": "TR-1", "event": "sag"}).json()
    assert len(rows) == 1 and rows[0]["curve_status"] == "inside" and rows[0]["profile"] == "ieee1159_default 1.0"
    assert client.get("/events", params={"start": "2026-11-16"}).json() == []
    assert len(client.get("/events", params={"end": "2026-11-15"}).json()) == 4     # 날짜만 주면 그날 포함
    eid = rows[0]["id"]

    # 3. 상세
    d = client.get(f"/events/{eid}").json()
    assert d["event"]["event_ko"] == "순시전압강하" and d["file"]["name"] == "pq1_mixed.csv"
    cands = [c["id"] for c in d["evaluation"]["mitigation"]["candidates"]]
    assert cands[0] == "M00" and d["evaluation"]["mitigation"]["catalog_version"] == "0.2"
    assert d["decisions"][0]["decision"] is None

    # 4. PATCH 담당자 판단
    r = client.patch(f"/events/{eid}/mitigations", json={"items": [
        {"candidate_id": "M02", "decision": "채택", "memo": "재기동 시간 단축", "decided_by": "설비팀"},
        {"candidate_id": "M00", "decision": "na"}]})
    assert r.status_code == 200, r.text
    assert {x["candidate_id"]: x["decision"] for x in r.json()} == {"M02": "adopt", "M00": "na"}
    bad = client.patch(f"/events/{eid}/mitigations", json={"items": [{"candidate_id": "M02", "decision": "승인"}]})
    assert bad.status_code == 422 and "채택/보류/해당 없음" in bad.json()["detail"]
    assert client.patch(f"/events/{eid}/mitigations", json={"items": [{"candidate_id": "M77", "decision": "hold"}]}).status_code == 404

    # 5. 재평가 — 분류 그대로, 곡선·조치만
    before = client.get(f"/events/{eid}").json()
    r = client.post("/events/reevaluate", json={"profile_id": "example_site"})
    assert r.status_code == 200, r.text
    rv = r.json()
    assert rv["count"] == 4 and rv["profile"] == {"profile_id": "example_site", "version": "0.1"}
    after = client.get(f"/events/{eid}").json()
    for k in ("event", "cause", "status", "retained_pu", "duration_s", "event_rule", "event_rf", "occurred_at"):
        assert after["event"][k] == before["event"][k], k
    assert after["evaluation"]["profile"]["profile_id"] == "example_site"
    assert after["evaluation"]["primary_curve"]["name"] == "SITE_EQUIP_A"
    assert len(after["history"]) == 2 and after["history"][0]["profile_id"] == "ieee1159_default"
    dec = {x["candidate_id"]: x for x in after["decisions"]}
    if "M02" in dec:
        assert dec["M02"]["decision"] == "adopt"                            # 판단 이월

    # 6. 보고서
    h = client.get(f"/events/{eid}/report")
    assert h.status_code == 200 and "example_site" in h.text and "검토 후보 — 최종 판단은 담당 엔지니어" in h.text


def test_analyze_comtrade_and_duplicate(client):
    r = client.post("/analyze", files=up("pq3_fault_harmonic_bin.cfg", "pq3_fault_harmonic_bin.dat"),
                    data={"meter": "PQM-02", "breaker_tripped": "true"})
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["file"]["format"] == "comtrade-binary" and a["events"][0]["event"]["cause"] == "three_phase_fault"
    r2 = client.post("/analyze", files=up("pq3_fault_harmonic_bin.cfg", "pq3_fault_harmonic_bin.dat"),
                     data={"meter": "PQM-02"}).json()
    assert r2["duplicate"] and len(r2["events"]) == len(a["events"])


def test_summary_units_csv(client):
    client.post("/analyze", files=up("pq3_slg_recloser_ascii.cfg", "pq3_slg_recloser_ascii.dat"),
                data={"meter": "PQM-01", "equipment_tripped": "true"})
    client.post("/analyze", files=up("pq3_fault_harmonic_bin.cfg", "pq3_fault_harmonic_bin.dat"), data={"meter": "PQM-02"})
    s = client.get("/summary").json()
    assert s["columns"] == ["이벤트", "건수", "총 길이 (ms)", "최저 실효값 (pu)", "판정 불확실", "장비 정지"]
    assert s["rows"][-1]["이벤트"] == "합계" and s["rows"][-1]["건수"] == 4
    s = client.get("/summary", params={"by": "cause", "transformer": "TR-1", "cross": "true"}).json()
    rows = {r["원인"]: r for r in s["rows"]}
    assert rows["합계"]["건수"] == 2 and rows["3상 단락"]["건수"] == 0 and rows["3상 단락"]["최저 실효값 (pu)"] is None
    cross = {r["변압기"]: r for r in s["cross"]["rows"]}
    assert cross["합계"]["합계"] == 4 and cross["TR-2"]["3상 단락"] == 1
    s = client.get("/summary", params={"start": "2026-11-10", "end": "2026-11-30"}).json()
    assert s["rows"][-1]["건수"] == 2
    empty = client.get("/summary", params={"start": "2030-01-01"}).json()
    assert [r["건수"] for r in empty["rows"]] == [0, 0, 0, 0, 0]
    u = {x["transformer"]: x for x in client.get("/units").json()}
    assert u["TR-1"]["exposure"]["total"] == 2 and u["TR-1"]["top_priority"] == "A"
    assert u["TR-2"]["relay_inrush_restraint"] == "yes"
    c = client.get("/summary.csv")
    assert c.status_code == 200 and "변압기 × 원인 교차표" in c.content.decode("utf-8-sig")


def test_profile_validate(client):
    good = open(P_("config", "profiles", "ieee1159_default.yaml"), encoding="utf-8").read()
    assert client.post("/profiles/validate", json={"text": good}).json() == \
        {"ok": True, "profile_id": "ieee1159_default", "version": "1.0", "problems": []}
    bad = good.replace("[0.20, 0.70]", "[0.01, 0.70]")
    r = client.post("/profiles/validate", json={"text": bad}).json()
    assert not r["ok"] and "오름차순" in r["problems"][0]["msg"] and r["problems"][0]["line"]


def test_errors(client, monkeypatch):
    assert client.get("/events/999").status_code == 404
    r = client.post("/analyze", files=up("pq1_mixed.csv"), data={"profile_id": "없음"})
    assert r.status_code == 404 and "사용 가능" in r.json()["detail"]
    r = client.post("/analyze", files=[("files", ("x.txt", b"1,2", "text/plain"))])
    assert r.status_code == 422 and "CSV 또는 COMTRADE" in r.json()["detail"]
    r = client.post("/analyze", files=[("files", ("s.csv", b"time,v\n0,1\n0.001,2\n", "text/csv"))])
    assert r.status_code == 422 and "너무 짧" in r.json()["detail"]
    monkeypatch.setattr(API, "MAX_UPLOAD", 1000)
    assert client.post("/analyze", files=up("pq1_mixed.csv")).status_code == 413
    assert client.post("/events/reevaluate", json={"profile_id": "없음"}).status_code == 404
