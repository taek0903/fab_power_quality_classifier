"""화면 ⑤⑥ — Streamlit AppTest 로 실제 위젯을 눌러 본다 (브라우저 없이)."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

SCRIPT = """
import streamlit as st
from pqsvc.pipeline import Service
from pqsvc import ui as UI

@st.cache_resource
def service():
    return Service()

t5, t6 = st.tabs(["⑤ 파일 분석", "⑥ 기준·조치 관리"])
with t5:
    UI.show_tab5(service())
with t6:
    UI.show_tab6(service())
"""


@pytest.fixture
def app(tmp_path, monkeypatch, trained_model_dir):
    monkeypatch.setenv("PQ_DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("PQ_REPORT_DIR", str(tmp_path / "rep"))
    monkeypatch.setenv("PQ_MODEL_DIR", trained_model_dir)
    import streamlit as st
    st.cache_resource.clear()          # 캐시된 Service 는 프로세스 전체에서 공유된다 → 시험마다 새 DB 로
    at = AppTest.from_string(SCRIPT, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def _texts(at):
    return " ".join([m.value for m in at.markdown] + [m.value for m in at.caption] + [m.value for m in at.info]
                    + [m.value for m in at.success] + [m.value for m in at.warning])


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_empty_db_shows_zero_counts(app):
    assert "조건에 맞는 이벤트가 없습니다" in _texts(app)
    t = app.dataframe[0].value
    assert list(t.iloc[:, 0]) == ["순시전압강하", "순시전압상승", "순간정전", "고조파 왜형", "합계"]
    assert t["건수"].sum() == 0
    assert "검증 통과" in _texts(app)                                # ⑥ 조치 목록 검증


def test_analyze_example_then_decide_and_reevaluate(app):
    app.radio(key="src5").set_value("예시 파일").run()
    app.selectbox(key="ex5").set_value("단상 CSV — 강하·정전·상승·고조파").run()
    app.selectbox(key="meter5").set_value("PQM-02").run()
    app.checkbox(key="trip5").check().run()
    _button(app, "분석").click().run()
    assert not app.exception, app.exception
    txt = _texts(app)
    assert "이벤트 4건" in txt and "검토 후보 — 최종 판단은 담당 엔지니어" in txt
    counts = app.dataframe[0].value
    assert counts.iloc[-1]["건수"] == 4 and counts.iloc[-1]["장비 정지"] == 4
    # 첫 이벤트(3상 단락)의 첫 후보 판단 저장
    sel = app.selectbox(key="pick5").value
    first = next(s for s in app.selectbox if s.key and s.key.startswith(f"d{sel}M"))
    # 폼 안의 값은 제출할 때 한꺼번에 반영된다 → 값을 넣고 제출 버튼과 함께 한 번만 run
    first.set_value("채택")
    app.text_input(key=f"who{sel}").input("설비팀")
    _button(app, "담당자 판단 저장").click().run()
    assert not app.exception, app.exception
    from pqsvc.store import Store
    st_ = Store(os.environ["PQ_DB_PATH"])
    decided = st_.q("SELECT candidate_id, decision, decided_by FROM mitigations WHERE decision IS NOT NULL")
    assert decided and decided[0]["decision"] == "adopt" and decided[0]["decided_by"] == "설비팀"
    # ⑥ 재평가
    app.selectbox(key="rp6").set_value("example_site").run()
    _button(app, "위 필터의 이벤트 재평가").click().run()
    assert not app.exception, app.exception
    assert any("재평가 — example_site 0.1" in s.value for s in app.success)
    st_.close()
