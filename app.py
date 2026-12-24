"""
전력품질 이벤트 분석 도구 (프로토타입)

실행: streamlit run app.py
기능  ① 파형 판정   ② 이벤트 로그   ③ 잡음 내성 분석   ④ 3상 원인 분류
      ⑤ 파일 분석   ⑥ 기준·조치 관리   (실무형 v1 — pqsvc 서비스를 부른다. 먼저 python scripts/train.py)
주의  IEEE 1159 파라메트릭 합성 데이터로 만들고 검증한 도구다. 실계통 라벨 데이터로 검증하지 않았으므로
      '진단'이 아니라 '1차 선별' 도구다. 학습 모델은 합성 데이터(혼합 SNR 40–15 dB)로 학습했다.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from monitor import core as C

st.set_page_config(page_title="전력품질 이벤트 분석", layout="wide")
COL = {"규칙(고정)": "#8a8a8a", "규칙(적응)": "#257de0", "RF(SNR별 학습)": "#f8b48a",
       "RF(혼합 학습)": "#f47230", "RF(깨끗한 데이터만)": "#b8480f"}
PH = {"a": "#257de0", "b": "#f47230", "c": "#00b894"}


# ── 캐시 ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="분석 서비스 시작 중… (모델·기준 프로파일·조치 목록 검증)")
def service():
    """실무형 v1 서비스 (⑤⑥ 탭). 실패하면 예외 → 해당 탭에 이유를 보여 준다."""
    from pqsvc.pipeline import Service
    return Service()


@st.cache_resource(show_spinner="단상 분류 모델 학습 중… (혼합 SNR, 약 3초)")
def model1():
    return C.train_single()


@st.cache_resource(show_spinner="3상 원인 분류 모델 학습 중… (혼합 SNR, 약 3초)")
def model3():
    return C.train_cause()


@st.cache_data(show_spinner="잡음 수준별 비교 계산 중…")
def sweep_of(snrs, n, z):
    return C.noise_sweep(list(snrs), n, z)


@st.cache_data(show_spinner=False)
def record_of(n, share, snr, seed):
    return C.example_record(n, share, snr, seed)


@st.cache_data(show_spinner="창별 판정 중…")
def log_of(x, z, truth):
    return C.event_log(x, model1(), z, truth)


def csv_input(key, three_phase):
    up = st.file_uploader("CSV — " + ("va, vb, vc 열" if three_phase else "v 열 (없으면 첫 번째 숫자 열)"),
                          type="csv", key=f"up{key}")
    c = st.columns(2)
    fs = c[0].number_input("샘플링 주파수 [Hz]", 600.0, 100000.0, 3840.0, key=f"fs{key}")
    vn = c[1].number_input("정격 상전압 실효값 [V] (이미 pu면 0.7071)", 0.001, 1e6, 0.7071, format="%.4f", key=f"vn{key}",
                           help="pu = 정격 정현파 최댓값이 1.0. 220 V 계통이면 220을 넣는다")
    if up is None:
        st.info("CSV를 올리면 판정합니다.")
        return None
    try:
        return C.read_csv(up, three_phase, fs, vn)
    except ValueError as e:
        st.error(str(e)); return None


def line(df, x, y, color=None, height=200, domain=None, rng=None, title=None):
    enc = {"x": alt.X(f"{x}:Q", title=x), "y": alt.Y(f"{y}:Q", title=title or y, scale=alt.Scale(zero=False))}
    if color:
        enc["color"] = alt.Color(f"{color}:N", scale=alt.Scale(domain=domain, range=rng) if domain else alt.Undefined)
    return alt.Chart(df).mark_line(strokeWidth=1.2).encode(**enc).properties(height=height)


def rule(y, color="#222", dash=(4, 4)):
    return alt.Chart(pd.DataFrame({"y": [y]})).mark_rule(strokeDash=list(dash), color=color).encode(y=alt.Y("y:Q", title=None))


# ── 사이드바 ────────────────────────────────────────────────
st.sidebar.header("판정 설정")
z = st.sidebar.slider("보호대 z (적응 규칙)", 0.0, 5.0, 3.0, 0.5,
                      help="실효값 잡음 흔들림 표준편차의 몇 배만큼 임계값을 안쪽으로 옮길지. "
                           "관리도의 3σ와 같은 발상. 크면 오경보가 줄고 얕은 강하를 놓친다 (연장 1: z=3이 균형점)")
st.sidebar.markdown("**임계값 출처**\n- 0.1 / 0.9 / 1.1 pu — IEEE 1159\n- THD 0.05 — 기존 프로젝트에서 임의로 정함 (규격값 아님)\n"
                    "- 3상 회복 급준도 0.7, 2차 고조파 0.02 등 — 연장 3에서 직접 정함")
st.sidebar.caption("RF는 합성 데이터(40–15 dB 혼합)로 한 번 학습했다. 15 dB 미만은 학습 범위 밖이다.")

st.title("전력품질 이벤트 분석")
st.caption("IEEE 1159 기반 **분석 프로토타입** — 합성 데이터로 만들고 검증했으므로 진단이 아니라 1차 선별용이다. "
           "세 가지 판정(규칙 고정 / 규칙 적응 / 랜덤 포레스트)을 나란히 보여주고, 판정이 갈리면 그 이유를 보여준다.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["① 파형 판정", "② 이벤트 로그", "③ 잡음 내성 분석", "④ 3상 원인 분류",
                                              "⑤ 파일 분석", "⑥ 기준·조치 관리"])

# ── ① 파형 판정 ─────────────────────────────────────────────
def show_tab1():
    src = st.radio("입력", ["예시", "CSV 업로드"], horizontal=True, key="src1")
    if src == "예시":
        c = st.columns(3)
        cls = c[0].selectbox("이벤트", list(C.KO1), format_func=C.KO1.get, index=0)
        snr = c[1].slider("SNR (dB)", 5, 40, 22, help="높을수록 깨끗하다. 기존 규칙은 23 dB 아래에서 무너졌다")
        seed = c[2].number_input("난수 시드", 0, 9999, 7)
        sig = C.example_single(cls, snr, seed)
    else:
        x = csv_input(1, False)
        if x is None:
            return
        n_win = len(x) // C.WIN1
        k = st.slider("볼 10주기 창", 0, max(n_win - 1, 0), 0) if n_win > 1 else 0
        sig = x[k * C.WIN1:(k + 1) * C.WIN1]

    J = C.judge_single(sig, model1(), z)
    a = J["a"]
    rec, why = C.recommend(a["snr_est"])
    c = st.columns(3)
    c[0].metric("추정 SNR", f"{a['snr_est']:.1f} dB", help="16–31차 칸(고조파 범위 밖)의 전력으로 잡음 바닥을 추정")
    c[1].metric("잡음 σ", f"{a['sigma']:.4f} pu")
    c[2].metric("보호대 z·s", f"{J['guard']:.3f} pu", help="적응 규칙이 0.9 / 1.1 pu 임계값을 안쪽으로 옮긴 폭")
    st.success(f"**이 계측 품질에서 권장 방식: {rec}** — {why}")

    c = st.columns(3)
    for col, (name, (lab, reason)) in zip(c, [("규칙(고정)", J["fixed"]), ("규칙(적응)", J["adaptive"])]):
        col.markdown(f"**{name}** → :blue[{C.KO1[lab]}]"); col.caption(reason)
    lm, proba = J["rf"]
    c[2].markdown(f"**RF(혼합 학습)** → :orange[{C.KO1[lm]}]  (확신도 {proba.max():.0%})")
    c[2].caption(" · ".join(f"{C.KO1[int(k)]} {p:.0%}" for k, p in zip(model1().classes_, proba) if p >= 0.05))
    if len({J["fixed"][0], J["adaptive"][0], lm}) > 1:
        st.warning("판정이 갈린다. 고정 규칙만 다르면 잡음 때문에 임계값을 넘은 경우가 대부분이다 (연장 1).")

    t_ms = np.arange(len(sig)) / C.FS * 1000
    wf = pd.DataFrame({"시간 (ms)": t_ms, "전압 (pu)": sig})
    st.markdown("**파형**")
    st.altair_chart(line(wf, "시간 (ms)", "전압 (pu)", height=180), width="stretch")
    r = a["rms"]; rc = a["rms_c"]; tr = np.arange(len(r)) / C.FS * 1000
    rd = pd.DataFrame({"시간 (ms)": np.r_[tr, tr], "실효값 (pu)": np.r_[r, rc],
                       "계열": ["원래 값"] * len(r) + ["잡음 보정"] * len(rc)})
    st.markdown("**반주기 이동 실효값** — 회색 점선 = 고정 임계값 (0.9 / 1.1), 파란 점선 = 보호대를 둔 적응 임계값")
    ch = line(rd, "시간 (ms)", "실효값 (pu)", "계열", 220, ["원래 값", "잡음 보정"], ["#c8c8c8", "#257de0"])
    ch = ch + rule(0.9, "#8a8a8a") + rule(1.1, "#8a8a8a") + rule(0.9 - J["guard"], "#257de0") + rule(1.1 + J["guard"], "#257de0")
    st.altair_chart(ch, width="stretch")
    sp = pd.DataFrame({"차수": np.arange(len(J["spectrum_med"])), "진폭 (pu)": J["spectrum_med"]})
    p_bin = (a["sigma"] ** 2) * 4 / C.SPC
    sp["구간"] = np.where(sp["차수"] == 1, "기본파", np.where(sp["차수"].between(2, 15), "THD 범위 (2–15차)",
                        np.where(sp["차수"].between(16, 31), "잡음 추정 (16–31차)", "기타")))
    st.markdown(f"**주기별 스펙트럼 중앙값** (로그) — THD 원래 {a['thd']:.4f} → 잡음 보정 {a['thd_c']:.4f}, 3차 {a['h3']:.4f}")
    bars = alt.Chart(sp[sp["차수"] > 0]).mark_bar().encode(
        x=alt.X("차수:O"), y=alt.Y("진폭 (pu):Q", scale=alt.Scale(type="log", domain=[1e-4, 2], clamp=True)),
        y2=alt.datum(1e-4),
        color=alt.Color("구간:N", scale=alt.Scale(domain=["기본파", "THD 범위 (2–15차)", "잡음 추정 (16–31차)", "기타"],
                                                range=["#222222", "#257de0", "#f47230", "#c8c8c8"])),
        tooltip=["차수", alt.Tooltip("진폭 (pu):Q", format=".5f")]).properties(height=200)
    st.altair_chart(bars + rule(np.sqrt(p_bin), "#f47230"), width="stretch")
    st.caption("주황 점선 = 추정 잡음 바닥. 백색잡음은 모든 차수에 고르게 깔리고, 실제 고조파는 3·5·7차처럼 특정 차수에만 솟는다.")

# ── ② 이벤트 로그 ───────────────────────────────────────────
def show_tab2():
    src = st.radio("입력", ["예시 기록", "CSV 업로드"], horizontal=True, key="src2")
    truth = None
    if src == "예시 기록":
        c = st.columns(4)
        n = c[0].slider("기록 길이 (10주기 창 개수)", 20, 300, 90, 10)
        share = c[1].slider("이벤트 비율", 0.05, 0.6, 0.2, 0.05)
        snr2 = c[2].slider("SNR (dB)", 5, 40, 20, key="snr2")
        seed2 = c[3].number_input("난수 시드", 0, 9999, 1, key="seed2")
        x, truth = record_of(n, share, snr2, seed2)
        st.caption(f"기록 {n * C.WIN1 / C.FS:.1f}초. 예시는 정답이 있어 표에 함께 보여준다.")
    else:
        x = csv_input(2, False)
        if x is None:
            return
    w, ev = log_of(x, z, truth)

    c = st.columns(4)
    c[0].metric("판정 창", f"{len(w)}개", help="10주기(167 ms)씩")
    c[1].metric("이벤트", f"{len(ev)}건")
    c[2].metric("두 방식 불일치", f"{int((~ev['두 방식 일치']).sum()) if len(ev) else 0}건",
                help="적응 규칙과 RF가 다르게 본 이벤트 — 사람이 파형을 직접 볼 대상")
    c[3].metric("추정 SNR (중앙값)", f"{w['추정 SNR (dB)'].median():.1f} dB")
    if truth is not None:
        cc = st.columns(3)
        for col, k in zip(cc, ["규칙(고정)", "규칙(적응)", "RF(혼합)"]):
            col.metric(f"{k} 창 정확도", f"{(w[k] == w['정답']).mean():.1%}")

    st.markdown("**이벤트 유형별 건수** — 적응 규칙 판정 기준, 일어나지 않은 유형도 0건으로 표시")
    cnt = C.event_counts(ev)
    st.dataframe(cnt.round(3), width="stretch", hide_index=True,
                 column_config={"건수": st.column_config.ProgressColumn(
                     "건수", format="%d건", min_value=0,
                     max_value=max(int(cnt["건수"].iloc[-1]), 1))})

    tr = C.rms_trace(x)
    base = alt.Chart(tr).mark_line(color="#222", strokeWidth=0.8).encode(x=alt.X("시각 (s):Q", title="시각 (s)"), y=alt.Y("실효값 (pu):Q", scale=alt.Scale(zero=False)))
    layers = [base, rule(0.9, "#8a8a8a"), rule(1.1, "#8a8a8a")]
    if len(ev):
        spans = ev.assign(끝=ev["시작 (s)"] + ev["길이 (ms)"] / 1000)
        layers.insert(0, alt.Chart(spans).mark_rect(opacity=0.25).encode(
            x=alt.X("시작 (s):Q", title="시각 (s)"), x2="끝:Q", color=alt.Color("규칙(적응):N", title="판정(적응 규칙)"),
            tooltip=["시작 (s)", "규칙(적응)", "RF(혼합)", "근거"]))
    st.markdown("**기록 전체의 반주기 실효값** — 색 띠 = 판정된 이벤트")
    st.altair_chart(alt.layer(*layers).properties(height=240), width="stretch")
    st.markdown("**이벤트 목록**")
    if len(ev):
        st.dataframe(ev.round(3), width="stretch", hide_index=True)
        st.download_button("이벤트 목록 CSV", ev.to_csv(index=False).encode("utf-8-sig"), "event_log.csv", "text/csv")
    else:
        st.info("정상 범위를 벗어난 창이 없다.")
    with st.expander("창별 판정 전체"):
        st.dataframe(w.replace({k: C.KO1 for k in ["규칙(고정)", "규칙(적응)", "RF(혼합)", "정답"] if k in w}).round(3),
                     width="stretch", hide_index=True)

# ── ③ 잡음 내성 분석 ────────────────────────────────────────
def show_tab3():
    st.markdown("같은 시험 데이터에서 다섯 방식을 비교한다. 연장 1(적응 임계값)과 연장 2(혼합 학습)의 결과를 화면에서 다시 돌려볼 수 있다.")
    c = st.columns(3)
    snrs = c[0].multiselect("SNR (dB)", [40, 30, 26, 24, 23, 22, 20, 18, 15, 12, 10, 5],
                            default=[40, 30, 24, 22, 20, 15, 12, 10, 5])
    n3 = c[1].select_slider("클래스당 시험 개수", [50, 100, 200, 400], 100)
    c[2].caption("400개면 실험 결과와 같은 규모다 (1–2분). RF(혼합 학습)의 학습 범위는 40–15 dB.")
    if snrs:
        t = sweep_of(tuple(sorted(snrs, reverse=True)), n3, z)
        m = t.melt("SNR (dB)", var_name="방식", value_name="정확도")
        band = alt.Chart(pd.DataFrame({"a": [15], "b": [40]})).mark_rect(color="#f47230", opacity=0.06).encode(x="a:Q", x2="b:Q")
        ch = alt.Chart(m).mark_line(point=True).encode(
            x=alt.X("SNR (dB):Q", scale=alt.Scale(reverse=True), title="SNR (dB) (오른쪽일수록 잡음이 크다)"),
            y=alt.Y("정확도:Q", scale=alt.Scale(domain=[0.2, 1.0])),
            color=alt.Color("방식:N", scale=alt.Scale(domain=list(COL), range=list(COL.values()))),
            tooltip=["SNR (dB)", "방식", alt.Tooltip("정확도:Q", format=".3f")]).properties(height=340)
        st.altair_chart(band + ch, width="stretch")
        st.dataframe(t.set_index("SNR (dB)").style.format("{:.3f}").highlight_max(axis=1, color="#dbe9fa"), width="stretch")
    st.markdown("**읽는 법**")
    st.markdown(
        "- **RF(깨끗한 데이터만)이 고정 규칙과 같이 무너진다** — 원래 실험에서 RF가 잡음에 강해 보인 것은 상당 부분 "
        "'시험과 같은 잡음으로 학습했기 때문'이다.\n"
        "- **RF(혼합 학습)은 학습 범위 안에서는 강하지만, 범위 밖(12 dB 이하)에서 급락한다.**\n"
        "- **규칙(적응)은 학습 없이 18 dB까지 RF와 같은 수준을 유지하고, 학습 범위 밖에서는 혼합 RF보다 낫다.** "
        "대가는 얕은 강하(0.9 pu 근처)를 보호대만큼 놓친다는 것이다.")

# ── ④ 3상 원인 분류 ─────────────────────────────────────────
def show_tab4():
    src = st.radio("입력", ["예시", "CSV 업로드"], horizontal=True, key="src4")
    if src == "예시":
        c = st.columns(3)
        cause = c[0].selectbox("원인", list(C.KO3), format_func=C.KO3.get, index=3)
        snr4 = c[1].slider("SNR (dB)", 10, 40, 25, key="snr4")
        seed4 = c[2].number_input("난수 시드", 0, 9999, 3, key="seed4")
        v = C.example_three(cause, snr4, seed4)
    else:
        X = csv_input(4, True)
        if X is None:
            return
        n_win = X.shape[1] // C.WIN3
        k = st.slider("볼 20주기 창", 0, max(n_win - 1, 0), 0, key="k4") if n_win > 1 else 0
        v = X[:, k * C.WIN3:(k + 1) * C.WIN3]

    R = C.judge_three(v, model3(), z)
    d = R["d"]; lab, path = R["rule"]; lm, proba = R["rf"]
    where, todo = C.RESPONSE[lab]
    c = st.columns(3)
    c[0].markdown(f"**규칙(전문가 시스템)** → :blue[{C.KO3[lab]}]")
    c[1].markdown(f"**RF(혼합 학습)** → :orange[{C.KO3[lm]}]  (확신도 {proba.max():.0%})")
    c[2].markdown(f"**발생 위치** {where}")
    if lab != lm:
        st.warning("두 방식이 다르게 봤다. 회복 급준도·2차 고조파처럼 직접 정한 임계값 근처라면 RF 쪽을, "
                   "학습 범위(≥15 dB) 밖이라면 규칙 쪽을 더 믿을 근거가 있다 (연장 3).")
    st.markdown("**판정 경로**")
    for i, p in enumerate(path, 1):
        st.markdown(f"{i}. {p}")
    st.info(f"**대응 방향** — {todo}")

    t_ms = np.arange(v.shape[1]) / C.FS * 1000
    wf = pd.DataFrame({"시간 (ms)": np.tile(t_ms, 3), "전압 (pu)": v.reshape(-1), "상": np.repeat(list("abc"), v.shape[1])})
    st.markdown("**3상 파형**")
    st.altair_chart(line(wf, "시간 (ms)", "전압 (pu)", "상", 200, list(PH), list(PH.values())), width="stretch")
    r = d["rms"]; tr = np.arange(r.shape[1]) / C.FS * 1000
    rd = pd.DataFrame({"시간 (ms)": np.tile(tr, 3), "실효값 (pu)": r.reshape(-1), "상": np.repeat(list("abc"), r.shape[1])})
    cc = st.columns(2)
    cc[0].markdown("**상별 실효값 (잡음 보정)** — 강하한 상의 수와 회복 모양")
    cc[0].altair_chart(line(rd, "시간 (ms)", "실효값 (pu)", "상", 230, list(PH), list(PH.values()))
                       + rule(0.9 - d["guard"], "#257de0") + rule(1.1 + d["guard"], "#257de0"), width="stretch")
    sq = R["seq"].melt("주기", var_name="성분", value_name="크기 (pu)")
    cc[1].markdown("**주기별 대칭분** — 1선 지락은 영상분, 불평형은 역상분이 뜬다")
    cc[1].altair_chart(alt.Chart(sq).mark_line(point=True).encode(
        x="주기:Q", y="크기 (pu):Q", color=alt.Color("성분:N", scale=alt.Scale(
            domain=["정상분 V1", "역상분 V2", "영상분 V0"], range=["#222222", "#f47230", "#00b894"])),
        tooltip=["주기", "성분", alt.Tooltip("크기 (pu):Q", format=".3f")]).properties(height=230), width="stretch")
    feats = pd.DataFrame({"특징": C.F3.FEATURES3, "값": [d[k] for k in C.F3.FEATURES3]})
    feats["값"] = feats["값"].astype(float).round(4)
    cc = st.columns(2)
    cc[0].markdown("**특징 13개**"); cc[0].dataframe(feats, width="stretch", hide_index=True, height=320)
    pr = pd.DataFrame({"원인": [C.KO3[int(k)] for k in model3().classes_], "확률": proba})
    cc[1].markdown("**RF 원인별 확률**")
    cc[1].altair_chart(alt.Chart(pr).mark_bar(color="#f47230").encode(
        x=alt.X("확률:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("원인:N", sort="-x"),
        tooltip=["원인", alt.Tooltip("확률:Q", format=".1%")]).properties(height=320), width="stretch")


# ── ⑤⑥ 실무형 v1 — 판정은 서비스(pqsvc)가 한다 ──────────────────
def _with_service(fn):
    def run():
        try:
            svc = service()
        except Exception as e:                       # noqa: BLE001
            st.error(f"분석 서비스를 시작하지 못했습니다 — {e}")
            st.caption("모델이 없으면 `python scripts/train.py` 를 먼저 실행하세요. 조치 목록·프로파일 오류면 메시지의 줄을 고치세요.")
            return
        fn(svc)
    return run


from pqsvc import ui as UI  # noqa: E402

for _tab, _fn in [(tab1, show_tab1), (tab2, show_tab2), (tab3, show_tab3), (tab4, show_tab4),
                  (tab5, _with_service(UI.show_tab5)), (tab6, _with_service(UI.show_tab6))]:
    with _tab:
        _fn()
