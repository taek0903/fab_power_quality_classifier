"""Streamlit 화면 ⑤ 파일 분석, ⑥ 기준·조치 관리 — app.py 에서 부른다.

판정 로직은 여기 없다. 모두 pqsvc.pipeline.Service 를 부른다 (API 와 같은 함수).
"""
from __future__ import annotations

import datetime as dt
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import adaptive_rule as AR

from . import path as P_
from .classify import CAUSE_KO, EVENT_KO
from .profile import ProfileError, list_profiles, load_profile, parse_profile
from .store import DECISIONS

PH = {"a": "#257de0", "b": "#f47230", "c": "#00b894", "v": "#257de0"}
STATUS_KO = {"inside": "안쪽", "outside": "바깥", "undefined": "규정 없음"}
STATE_KO = {"confirmed": "확정", "uncertain": "판정 불확실"}
DEC_OPTS = ["(미정)", "채택", "보류", "해당 없음"]
DEC_CODE = {"채택": "adopt", "보류": "hold", "해당 없음": "na"}
EXAMPLES = {
    "3상 CSV — 전동기 기동·변압기 여자돌입": ["pq3_motor_inrush.csv"],
    "3상 COMTRADE ASCII — 1선 지락·재폐로": ["pq3_slg_recloser_ascii.cfg", "pq3_slg_recloser_ascii.dat"],
    "3상 COMTRADE BINARY — 3상 단락·비선형 부하": ["pq3_fault_harmonic_bin.cfg", "pq3_fault_harmonic_bin.dat"],
    "단상 CSV — 강하·정전·상승·고조파": ["pq1_mixed.csv"],
}


def _ss():
    s = st.session_state
    s.setdefault("waves", {})          # 이번 화면 세션에서 분석한 이벤트의 파형 (메모리만)
    s.setdefault("last", None)
    return s


# ── 공통 필터 ───────────────────────────────────────────────
def _filters(svc, key: str, emap: dict) -> dict:
    c = st.columns([1.2, 1.2, 1.2, 1])
    all_time = c[0].checkbox("전체 기간", True, key=f"all{key}")
    today = dt.date.today()
    if all_time:
        start = end = None
    else:
        start = c[1].date_input("시작", today - dt.timedelta(days=30), key=f"s{key}")
        end = c[2].date_input("끝 (포함)", today, key=f"e{key}")
    trs = ["전체"] + list((emap.get("transformers") or {}).keys()) + ["(구성 외)"]
    tr = c[3].selectbox("변압기", trs, key=f"t{key}")
    to_iso = lambda d, add=0: (dt.datetime.combine(d, dt.time()) + dt.timedelta(days=add)).isoformat() if d else None  # noqa: E731
    return {"start": to_iso(start), "end": to_iso(end, 1), "transformer": None if tr == "전체" else tr}


def _fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    """표시용 — 소수 3자리, 값이 없는 칸(그 유형이 0건)은 '—'"""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = [("—" if pd.isna(v) else f"{v:,.3f}".rstrip("0").rstrip(".")) for v in out[c]]
    return out


# ── ⑤ 파일 분석 ─────────────────────────────────────────────
def show_tab5(svc):
    s = _ss()
    prof_ids = list_profiles()
    st.markdown("계측기에서 내려받은 파일 → 이벤트 분류 → 기준 프로파일 판정 → 조치 후보. "
                "**조치는 검토 후보이며 최종 판단은 담당 엔지니어가 합니다.**")

    with st.expander("파일 올리기·분석", expanded=s["last"] is None):
        src = st.radio("입력", ["파일 업로드", "예시 파일"], horizontal=True, key="src5")
        files = {}
        if src == "파일 업로드":
            ups = st.file_uploader("CSV 하나 또는 COMTRADE .cfg + .dat", type=["csv", "cfg", "dat"],
                                   accept_multiple_files=True, key="up5")
            files = {u.name: u.getvalue() for u in ups or []}
        else:
            ex = st.selectbox("예시 (합성 파형, 30 dB)", list(EXAMPLES), key="ex5")
            files = {n: open(P_("examples", n), "rb").read() for n in EXAMPLES[ex]}
        c = st.columns(3)
        pid = c[0].selectbox("기준 프로파일", prof_ids, index=prof_ids.index(svc.s.default_profile)
                             if svc.s.default_profile in prof_ids else 0, key="pid5")
        try:
            _, emap = svc.profile(pid)
        except Exception as e:                                       # noqa: BLE001
            st.error(str(e)); return
        meters = [d.get("meter") for d in (emap.get("transformers") or {}).values()]
        meter = c[1].selectbox("계측점", meters + ["(직접 입력)"], key="meter5")
        if meter == "(직접 입력)":
            meter = c[1].text_input("계측점 이름", "", key="meter5b") or None
        vnom = c[2].number_input("정격 상전압 실효값 [V]", 0.001, 1e6,
                                 float(svc.channels.get("defaults", {}).get("v_nominal_rms", 220.0)), key="vn5",
                                 help="pu = 정격 정현파 최댓값 1.0. 파일에 이미 pu 로 들어 있으면 channels.yaml 의 units 를 pu 로")
        tr = next((t for t, d in (emap.get("transformers") or {}).items() if d.get("meter") == meter), None)
        groups = [ld["group"] for ld in emap["transformers"][tr].get("loads", [])] if tr else []
        c = st.columns(3)
        tripped = c[0].checkbox("장비 정지 보고", key="trip5")
        affected = c[1].multiselect("정지 보고된 부하 그룹", groups, key="grp5", placeholder="멈춘 그룹 선택 (모르면 비움)",
                                    help="비우면 변압기 아래 전체의 최고 우선순위로 판단합니다") if groups else []
        breaker = c[2].checkbox("변압기 차단기 동작", key="cb5")
        c = st.columns(3)
        use_time = c[0].checkbox("기록 시작 시각 지정", help="CSV 처럼 파일에 시각이 없을 때. COMTRADE 는 파일의 시각을 씁니다")
        rec = None
        if use_time:
            d = c[1].date_input("날짜", dt.date.today(), key="d5")
            t = c[2].time_input("시각", dt.time(0, 0), key="tm5")
            rec = dt.datetime.combine(d, t)
        re_an = st.checkbox("같은 파일을 이미 분석했어도 다시 분석", key="re5")
        if st.button("분석", type="primary", disabled=not files):
            try:
                with st.spinner("분석 중…"):
                    r = svc.analyze(files, profile_id=pid, meter=meter, equipment_tripped=tripped,
                                    affected_groups=affected, breaker_tripped=breaker, v_nominal_rms=vnom,
                                    recorded_at=rec, reanalyze=re_an, keep_waves=True)
            except Exception as e:                                   # noqa: BLE001
                st.error(f"분석 실패 — {e}")
            else:
                s["waves"].update(r.pop("waves", {}) or {})
                s["last"] = r
                if r["events"]:
                    s["sel5"] = r["events"][0]["event"]["id"]
    r = s["last"]
    if r:
        f = r["file"]
        msg = (f"**{f['name']}** ({f['format']}, {'3상' if f['three_phase'] else '단상'}, 원래 {f['fs_orig']:g} Hz → {f['fs']:g} Hz, "
               f"계측 SNR {f['snr_db']:.1f} dB) — 이벤트 {len(r['events'])}건")
        (st.info if r["duplicate"] else st.success)(("이미 분석한 파일입니다. 저장된 결과를 보여 줍니다. " if r["duplicate"] else "") + msg)
        for n in f.get("notes") or []:
            st.warning(n)
        if r.get("repeat_updated"):
            st.caption(f"이 분석으로 반복 건수가 바뀌어 다시 평가된 기존 이벤트: {r['repeat_updated']}")

    _, emap0 = svc.profile(None)
    st.subheader("이벤트 건수")
    flt = _filters(svc, "5", emap0)
    by = st.radio("행", ["유형", "원인"], horizontal=True, key="by5")
    t = svc.summary(flt["start"], flt["end"], flt["transformer"], "event" if by == "유형" else "cause")
    st.dataframe(_fmt_table(t), hide_index=True, width="stretch")
    c = st.columns([1, 1, 2])
    if c[0].checkbox("변압기 × 원인 교차표", key="cross5"):
        st.dataframe(svc.cross(flt["start"], flt["end"]), width="stretch")
    if c[1].button("기간 요약 CSV 만들기", key="csv5"):
        p = svc.write_period_report(flt["start"], flt["end"], flt["transformer"])
        s["csv5"] = (os.path.basename(p), open(p, "rb").read())
    if s.get("csv5"):
        c[2].download_button("CSV 내려받기", s["csv5"][1], s["csv5"][0], "text/csv")

    st.subheader("이벤트")
    c = st.columns(3)
    ev_f = c[0].selectbox("유형", ["전체"] + list(EVENT_KO)[1:], format_func=lambda k: EVENT_KO.get(k, k), key="evf5")
    st_f = c[1].selectbox("판정 상태", ["전체", "confirmed", "uncertain"], format_func=lambda k: STATE_KO.get(k, k), key="stf5")
    rows = svc.list_events(**flt, event=None if ev_f == "전체" else ev_f, status=None if st_f == "전체" else st_f)
    if not rows:
        st.info("조건에 맞는 이벤트가 없습니다.")
        return
    df = pd.DataFrame([{"id": x["id"], "시각": x["occurred_at"], "계측점": x["meter"], "변압기": x["transformer"] or "구성 외",
                        "유형": x["event_ko"], "원인": x["cause_ko"] or "—", "상태": STATE_KO[x["status"]],
                        "잔존 (pu)": round(x["retained_pu"], 3), "지속 (ms)": round(x["duration_s"] * 1000, 1),
                        "곡선": STATUS_KO.get(x["curve_status"], "—"), "장비 정지": "예" if x["equipment_tripped"] else "",
                        "후보 수": x["n_candidates"], "프로파일": x["profile"]} for x in rows])
    ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="tbl5")
    if ev.selection.rows:
        s["sel5"] = int(df.iloc[ev.selection.rows[0]]["id"])
    ids = df["id"].tolist()
    sel = s.get("sel5") if s.get("sel5") in ids else ids[0]
    sel = c[2].selectbox("자세히 볼 이벤트", ids, index=ids.index(sel), key="pick5")
    _detail(svc, sel)


def _wave_chart(wave, e):
    x = np.atleast_2d(wave["x"]).astype(float)
    t = wave["t0_s"] + np.arange(x.shape[1]) / wave["fs"]
    ph = list(wave["phases"])
    wf = pd.DataFrame({"시각 (s)": np.tile(t, len(ph)), "전압 (pu)": x.reshape(-1), "상": np.repeat(ph, x.shape[1])})
    xs = alt.Scale(domain=[float(t[0]), float(t[-1])], zero=False)
    X = alt.X("시각 (s):Q", title="기록 시작부터 시각 (s)", scale=xs)
    band = alt.Chart(pd.DataFrame({"시각 (s)": [e["start_s"]], "끝": [e["end_s"]]})).mark_rect(
        color="#fbd38d", opacity=0.35).encode(x=X, x2="끝:Q")
    dom = [p for p in PH if p in ph]
    col = alt.Color("상:N", scale=alt.Scale(domain=dom, range=[PH[p] for p in dom]))
    a = band + alt.Chart(wf).mark_line(strokeWidth=1).encode(x=X, y="전압 (pu):Q", color=col).properties(height=180)
    rr = []
    for i, p in enumerate(ph):
        r = AR.moving_rms(x[i], 32)
        rr.append(pd.DataFrame({"시각 (s)": t[16:16 + len(r)], "실효값 (pu)": r, "상": p}))
    rd = pd.concat(rr)
    th = e.get("class_thresholds") or {}
    Y = alt.Y("실효값 (pu):Q", title="실효값 (pu)", scale=alt.Scale(zero=False))
    rules = alt.Chart(pd.DataFrame({"실효값 (pu)": [th.get("sag_pu", 0.9), th.get("swell_pu", 1.1)]})).mark_rule(
        strokeDash=[4, 4], color="#718096").encode(y=Y)
    b = band + alt.Chart(rd).mark_line(strokeWidth=1.4).encode(x=X, y=Y, color=col).properties(height=180) + rules
    return a, b


def _curve_chart(prof, name, e):
    c = prof.curve(name) if prof and name else None
    if c is None or e["event"] not in c.applies_to:
        return None
    lo, hi = c.undefined_outside
    pts = [p for p in c.points if p[0] <= hi]
    xs, ys = [], []
    for i, (d, v) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else hi
        xs += [max(d, lo), nxt]; ys += [v, v]
    cd = pd.DataFrame({"지속시간 (s)": xs, "잔존전압 (pu)": ys})
    pt = pd.DataFrame({"지속시간 (s)": [max(e["duration_s"], 1e-3)], "잔존전압 (pu)": [e["retained_pu"]]})
    xsc = alt.Scale(type="log", domain=[min(lo, pt.iloc[0, 0]) * 0.5, max(hi, pt.iloc[0, 0]) * 2])
    line = alt.Chart(cd).mark_line(color="#2d3748", strokeWidth=2).encode(
        x=alt.X("지속시간 (s):Q", scale=xsc), y=alt.Y("잔존전압 (pu):Q", scale=alt.Scale(domain=[0, 1.05])))
    dot = alt.Chart(pt).mark_point(color="#c53030", size=120, filled=True).encode(x="지속시간 (s):Q", y="잔존전압 (pu):Q")
    return (line + dot).properties(height=220, title=f"{c.name} — 선 위쪽이 곡선 안쪽")


def _detail(svc, eid: int):
    s = _ss()
    d = svc.event_detail(eid)
    e, ev, meta = d["event"], d["evaluation"], d["evaluation_meta"]
    st.markdown(f"### 이벤트 #{eid} — {e['event_ko']}" + (f" · {e['cause_ko']}" if e["cause_ko"] else ""))
    c = st.columns(6)
    c[0].metric("판정 상태", STATE_KO[e["status"]])
    c[1].metric("최저 실효값", f"{e['retained_pu']:.3f} pu")
    c[2].metric("지속", f"{e['duration_s'] * 1000:.1f} ms")
    c[3].metric("계측 SNR", f"{e['snr_db']:.1f} dB")
    c[4].metric("대표 곡선", STATUS_KO.get(ev["primary_curve"]["status"], "—"),
                f"{ev['primary_curve']['margin_pu']:+.3f} pu" if ev["primary_curve"]["margin_pu"] is not None else None)
    c[5].metric(f"반복 (최근 {ev['repeat']['window_days']}일)", f"{ev['repeat']['count']}건",
                help="같은 변압기 계통에서 같은 원인으로 난 건수 (이 이벤트 포함)")
    for r in e["reasons"]:
        st.warning(f"판정 불확실 — {r}")
    for w in meta.get("warnings") or []:
        st.error(w)
    for n in e["notes"]:
        st.caption(f"참고: {n}")

    cl, cr = st.columns([3, 2])
    with cl:
        wave = s["waves"].get(eid) or svc.load_wave(e)
        if wave is not None:
            a, b = _wave_chart(wave, e)
            st.markdown("**파형** (노란 띠 = 이벤트 구간)"); st.altair_chart(a, width="stretch")
            st.markdown("**반주기 실효값** (점선 = 분류 임계값)"); st.altair_chart(b, width="stretch")
        else:
            st.info("파형 없음 — 원시 파형은 기본 저장하지 않습니다 (PQ_STORE_WAVEFORMS=1 이면 이벤트 구간 저장). "
                    "이 화면에서 방금 분석한 파일은 파형이 보입니다.")
    with cr:
        st.markdown("**판정 근거**")
        st.markdown(f"- 단상 규칙: {EVENT_KO.get(e['event_rule'])} — {e['event_rule_reason']}\n"
                    f"- 단상 RF: {EVENT_KO.get(e['event_rf'])} (확률 {e['event_rf_proba']:.2f})")
        if e["cause"]:
            st.markdown(f"- 3상 원인 규칙: {CAUSE_KO.get(e['cause_rule'])}, RF: {CAUSE_KO.get(e['cause_rf'])} "
                        f"(확률 {e['cause_rf_proba']:.2f})")
            for i, p in enumerate(e["cause_rule_path"], 1):
                st.caption(f"{i}. {p}")
        else:
            st.caption("3상 원인 판정 없음 (단상 기록 또는 20주기 미만)")
        try:
            prof = load_profile(meta["profile_id"])
        except Exception:                                            # noqa: BLE001
            prof = None
        ch = _curve_chart(prof, ev["primary_curve"]["name"], e)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
        st.caption(f"대표 곡선 {ev['primary_curve']['name']} — {ev['primary_curve']['reason']}")

    st.markdown(f"**기준 프로파일 평가 — {ev['profile']['profile_id']} {ev['profile']['version']}**")
    st.dataframe(pd.DataFrame([{"곡선": c["curve"], "결과": STATUS_KO[c["status"]],
                                "여유 (pu)": c["margin_pu"], "곡선값 (pu)": c["curve_pu"], "설명": c["reason"],
                                "출처": c["source"]} for c in ev["curves"]]), hide_index=True, width="stretch")
    u = ev["unit"]
    st.markdown(f"**설비 단위** 변압기 {u['transformer'] or '구성 외'} · 차단기 {u['breaker'] or '—'} · "
                f"영향 그룹 우선순위 {u['priority'] or '—'} ({u['priority_basis']}) · 경보 등급 {ev['alarm'] or '—'}")
    st.caption(f"보호 협조(담당자 입력, 도구는 계산하지 않음) — 계전기 여자돌입 억제: {u['relay_inrush_restraint']} · "
               f"{u['coordination_note'] or '메모 없음'}")

    m = ev["mitigation"]
    st.markdown("#### 조치 후보")
    st.warning(m["note"])
    st.caption(f"조치 목록 v{m['catalog_version']}" + (f" · 조정 근거: {' / '.join(m['basis'])}" if m["basis"] else ""))
    dec = {x["candidate_id"]: x for x in d["decisions"]}
    with st.form(f"dec{eid}"):
        who = st.text_input("담당자", key=f"who{eid}")
        choice = {}
        for c in m["candidates"]:
            tag = " · 작성자 판단" if c["author_judgment"] else ""
            cur = dec.get(c["id"], {})
            cur_ko = DECISIONS.get(cur.get("decision")) if cur.get("decision") else "(미정)"
            with st.expander(f"{c['id']} · {c['title']} — 단계 {c['level']} {c['level_ko']}{tag} · 담당자: {cur_ko}"):
                st.markdown(c["summary"])
                if c["values"]:
                    st.dataframe(pd.DataFrame([{"수치": v["text"], "종류": v["kind_ko"], "주의": v["kind_hint"],
                                                "출처": v["source"]} for v in c["values"]]), hide_index=True, width="stretch")
                if c["site_checks"]:
                    st.markdown("현장 확인\n" + "\n".join(f"- {x}" for x in c["site_checks"]))
                st.caption("근거: " + (", ".join(c["sources"]) if c["sources"] else "출처 없음 (작성자 판단)"))
                cc = st.columns([1, 3])
                choice[c["id"]] = (cc[0].selectbox("판단", DEC_OPTS, index=DEC_OPTS.index(cur_ko) if cur_ko in DEC_OPTS else 0,
                                                   key=f"d{eid}{c['id']}"),
                                   cc[1].text_input("메모", cur.get("memo") or "", key=f"m{eid}{c['id']}"))
        if st.form_submit_button("담당자 판단 저장"):
            items = [{"candidate_id": k, "decision": DEC_CODE.get(v[0]), "memo": v[1] or None, "decided_by": who or None}
                     for k, v in choice.items()
                     if DEC_CODE.get(v[0]) != dec.get(k, {}).get("decision") or (v[1] or None) != dec.get(k, {}).get("memo")]
            if items:
                svc.set_decisions(eid, items)
                st.success(f"{len(items)}건 저장했습니다.")
                st.rerun()
            else:
                st.info("바뀐 내용이 없습니다.")
    with st.expander("출처"):
        st.dataframe(pd.DataFrame([{"id": k, "자료": v.get("title"), "발행": v.get("publisher"), "연도": v.get("year"),
                                    "종류": v.get("kind"), "URL": v.get("url")} for k, v in m["sources"].items()]),
                     hide_index=True, width="stretch")
    with st.expander("평가 이력"):
        st.dataframe(pd.DataFrame(d["history"]), hide_index=True, width="stretch")
    c = st.columns([1, 3])
    if c[0].button("HTML 보고서 만들기", key=f"rep{eid}"):
        p = svc.write_event_report(eid, s["waves"].get(eid))
        s[f"rep{eid}"] = (os.path.basename(p), open(p, "rb").read())
    if s.get(f"rep{eid}"):
        c[1].download_button("보고서 내려받기", s[f"rep{eid}"][1], s[f"rep{eid}"][0], "text/html")


# ── ⑥ 기준·조치 관리 ────────────────────────────────────────
def show_tab6(svc):
    st.markdown("기준 파일의 검증 결과와 버전을 봅니다. **편집은 파일로 합니다** — "
                "`config/profiles/*.yaml`, `config/equipment_map.example.yaml`, `config/mitigation_catalog.yaml`. "
                "파일을 고치면 다음 분석·재평가부터 반영됩니다 (조치 목록·모델은 서비스 재시작 후).")
    h = svc.health()
    c = st.columns(4)
    c[0].metric("모델", h["model"]["version"])
    c[1].metric(f"조치 목록 (항목 {h['catalog']['items']} · 출처 {h['catalog']['sources']})", f"v{h['catalog']['version']}")
    c[2].metric("프로파일", f"{sum(v == 'ok' for v in h['profiles'].values())} / {len(h['profiles'])} 정상")
    c[3].metric("원시 파형 저장", "켜짐" if h["store_waveforms"] else "꺼짐")

    st.subheader("기준 프로파일")
    for pid in list_profiles():
        try:
            p = load_profile(pid)
        except ProfileError as e:
            st.error(f"{pid} — 오류")
            st.dataframe(pd.DataFrame(e.problems), hide_index=True, width="stretch")
            continue
        except Exception as e:                                       # noqa: BLE001
            st.error(f"{pid} — {e}"); continue
        with st.expander(f"✅ {p.profile_id} {p.version}" + (" (기본)" if pid == svc.s.default_profile else "")
                         + f" — {p.source_note}"):
            cc = st.columns(2)
            cc[0].markdown("**1층 분류 임계값**")
            cc[0].dataframe(pd.DataFrame([{"항목": k, "값": str(v)} for k, v in p.classification.model_dump().items()]),
                            hide_index=True, width="stretch")
            cc[1].markdown("**3층 운영**")
            cc[1].dataframe(pd.DataFrame([{"항목": k, "값": str(v)} for k, v in p.operation.model_dump().items()]),
                            hide_index=True, width="stretch")
            st.markdown("**2층 허용 곡선**")
            rows = []
            for cv in p.tolerance_curves:
                lo, hi = cv.undefined_outside
                pts = [q for q in cv.points if q[0] <= hi]
                for i, (d0, v) in enumerate(pts):
                    nxt = pts[i + 1][0] if i + 1 < len(pts) else hi
                    rows += [{"곡선": cv.name, "지속시간 (s)": max(d0, lo), "잔존전압 (pu)": v},
                             {"곡선": cv.name, "지속시간 (s)": nxt, "잔존전압 (pu)": v}]
            if rows:
                st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2).encode(
                    x=alt.X("지속시간 (s):Q", scale=alt.Scale(type="log")),
                    y=alt.Y("잔존전압 (pu):Q", scale=alt.Scale(domain=[0, 1.05])), color="곡선:N").properties(height=220),
                    width="stretch")
            st.dataframe(pd.DataFrame([{"곡선": cv.name, "점": str(cv.points), "규정 범위 (s)": str(cv.undefined_outside),
                                        "적용": ", ".join(cv.applies_to), "출처": cv.source} for cv in p.tolerance_curves]),
                         hide_index=True, width="stretch")
    with st.expander("프로파일 파일 검증해 보기 (저장하지 않음)"):
        up = st.file_uploader("YAML", type=["yaml", "yml"], key="pv6")
        txt = st.text_area("또는 붙여 넣기", height=160, key="pt6")
        body = up.getvalue().decode("utf-8") if up else txt
        if st.button("검증", key="pb6", disabled=not body.strip()):
            try:
                p = parse_profile(body, up.name if up else "붙여 넣은 내용")
                st.success(f"통과 — {p.profile_id} {p.version}")
            except ProfileError as e:
                st.error("오류")
                st.dataframe(pd.DataFrame(e.problems).rename(columns={"line": "줄", "loc": "항목", "msg": "내용"}),
                             hide_index=True, width="stretch")

    st.subheader("설비 구성 (변압기 기준 단위)")
    flt = _filters(svc, "6", svc.profile(None)[1])
    units = svc.units(flt["start"], flt["end"])
    st.caption("노출 빈도는 도구가 DB 에서 센 건수입니다. 우선순위·보호 협조 메모는 담당자가 파일에 적은 그대로입니다.")
    st.dataframe(pd.DataFrame([{
        "변압기": u["transformer"], "계측점": u["meter"], "차단기": u["breaker"], "상위": u["upstream"],
        "최고 우선순위": u["top_priority"],
        "부하 그룹": ", ".join(f"{ld['group']}({ld['priority']}{'·' + ld['curve'] if ld.get('curve') else ''})" for ld in u["loads"]),
        "계전기 여자돌입 억제": u["relay_inrush_restraint"], "보호 협조 메모": u["coordination_note"],
        "이벤트 수": u["exposure"]["total"],
        "원인별": ", ".join(f"{k} {v}" for k, v in u["exposure"]["by_cause"].items()) or "—"} for u in units]),
        hide_index=True, width="stretch")
    st.dataframe(svc.cross(flt["start"], flt["end"]), width="stretch")

    st.subheader("조치 목록")
    cat = svc.catalog
    st.success(f"검증 통과 — v{cat.get('version')} ({cat.get('updated', '')}). 출처 누락·없는 코드가 있으면 서비스가 시작되지 않습니다.")
    st.caption(cat.get("disclaimer", ""))
    st.dataframe(pd.DataFrame([{
        "id": it["id"], "조치": it["title"], "단계": it["level"],
        "조건": "; ".join(f"{k}={v}" for k, v in it["applies_to"].items()),
        "근거": ", ".join(it.get("sources", [])) or "작성자 판단",
        "수치 종류": ", ".join(sorted({v["kind"] for v in it.get("values", [])})) or "—"} for it in cat["items"]]),
        hide_index=True, width="stretch")
    with st.expander("출처 목록"):
        st.dataframe(pd.DataFrame([{"id": k, **{x: v.get(x) for x in ("title", "publisher", "year", "kind", "url")}}
                                   for k, v in cat["sources"].items()]), hide_index=True, width="stretch")
    with st.expander("추천 규칙 (rules)"):
        st.json(cat.get("rules", {}))

    st.subheader("모델")
    mm = svc.models.meta
    st.caption(f"학습 {mm.get('trained_at')} · {mm.get('data_note', '')} · 라이브러리 {mm.get('libraries')}")
    if mm.get("validation"):
        v = mm["validation"]
        st.dataframe(pd.DataFrame({"SNR (dB)": list(v["single"]), "단상 RF": list(v["single"].values()),
                                   "3상 RF": [v["cause"].get(k) for k in v["single"]]}), hide_index=True)

    st.subheader("재평가 — 프로파일을 바꿔 곡선·우선순위·조치만 다시 계산")
    c = st.columns([2, 1])
    pid = c[0].selectbox("프로파일", list_profiles(), key="rp6")
    if c[1].button("위 필터의 이벤트 재평가", key="rb6"):
        try:
            r = svc.reevaluate(pid, start=flt["start"], end=flt["end"], transformer=flt["transformer"])
        except Exception as e:                                       # noqa: BLE001
            st.error(str(e))
        else:
            st.success(f"{r['count']}건 재평가 — {r['profile']['profile_id']} {r['profile']['version']}. 분류는 그대로입니다.")
            st.dataframe(pd.DataFrame([{
                "이벤트": x["event_id"],
                "이전": f"{x['before']['curve']} {STATUS_KO.get(x['before']['curve_status'])}" if x["before"] else "—",
                "이후": f"{x['after']['curve']} {STATUS_KO.get(x['after']['curve_status'])}",
                "후보 변화": "" if x["before"] and x["before"]["candidates"] == x["after"]["candidates"]
                else f"{', '.join(x['before']['candidates']) if x['before'] else ''} → {', '.join(x['after']['candidates'])}",
                "경고": " / ".join(x["warnings"])} for x in r["changes"]]), hide_index=True, width="stretch")
