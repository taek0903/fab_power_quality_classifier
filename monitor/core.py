"""
전력품질 분석 도구 계산부 — 실험 코드(pq_signal, adaptive_rule, pq3_signal, features3, cause_rule)를
운영자 기능 4개로 묶는다. 화면(app.py)은 이 모듈만 부른다.

입력 형식
  단상 CSV : v            (전압 순시값) — 열 이름이 v가 아니면 첫 번째 숫자 열을 쓴다
  3상 CSV  : va, vb, vc   (상전압 순시값)
  공통     : 샘플링 주파수 fs [Hz]와 정격 상전압 실효값 [V]은 화면에서 입력한다.
             pu는 기존 프로젝트와 같이 '정격 정현파의 최댓값 = 1.0'이다 → v_pu = v / (√2 · V_rms_정격)
             fs가 3,840 Hz가 아니면 선형 보간으로 3,840 Hz(64 samples/cycle)에 맞춘다.
"""

import numpy as np
import pandas as pd

import pq_signal as S1
import pq3_signal as S3
import adaptive_rule as AR
import features3 as F3
import cause_rule as CR
import baseline
import classifier

FS = S1.FS
SPC = int(S1.FS / S1.F0)
WIN1 = S1.N              # 단상 판정 창 = 10주기
WIN3 = S3.N              # 3상 판정 창 = 20주기
KO1 = {0: "정상", 1: "순시전압강하", 2: "순시전압상승", 3: "순간정전", 4: "고조파 왜형"}
KO3 = {k: v[1] for k, v in S3.CAUSES.items()}
EN1 = {k: v[0] for k, v in S1.CLASSES.items()}
TRAIN_RANGE = [40, 30, 26, 24, 23, 22, 20, 18, 15]        # 연장 2와 같은 혼합 학습 범위
TRAIN_RANGE3 = [40, 30, 25, 22, 20, 18, 15]

# 원인별 대응 — README의 '이벤트 성격 비교'와 Bollen 외(2007)의 원인 분류를 운영 관점으로 옮겼다
RESPONSE = {
    0: ("—", "조치 없음"),
    1: ("주로 구외 계통 (배전선로 지락)", "SEMI F47 내성 확인, 전압보상장치(DVR) 대상 이벤트. 건전상 과전압에 약한 기기(서지 보호기·콘덴서) 점검"),
    2: ("구외 계통 또는 구내 단락", "보호 협조(차단 시간) 확인. 강하 깊이가 깊으면 UPS·DVR 보상 범위 밖일 수 있음"),
    3: ("구내 부하", "대용량 전동기 기동 방식 검토 (소프트 스타터·인버터 기동), 기동 시간대 분산"),
    4: ("구내 설비", "변압기 투입 순서 조정, 제어 투입(point-on-wave) 검토, 투입 직후 민감 부하 분리"),
    5: ("구외 계통 (재폐로) 또는 회선 절체", "무정전 전원(UPS) 범위 확인, 이중 수전 절체 시간 점검"),
    6: ("구내 부하 (비선형)", "고조파 필터·변압기 K-factor 검토, 중성선 전류(3차 영상분) 확인"),
}


# ── 입력 ─────────────────────────────────────────────────
def to_pu(x, fs, v_rms_nominal):
    """임의 fs·단위의 파형 → 3,840 Hz, pu (최댓값 기준)"""
    x = np.asarray(x, float) / (np.sqrt(2) * v_rms_nominal)
    if abs(fs - FS) > 1e-6:
        t_in = np.arange(x.shape[-1]) / fs
        t_out = np.arange(int(t_in[-1] * FS) + 1) / FS
        x = np.interp(t_out, t_in, x) if x.ndim == 1 else np.array([np.interp(t_out, t_in, r) for r in x])
    return x


def read_csv(file, three_phase, fs, v_rms_nominal):
    df = pd.read_csv(file)
    if three_phase:
        need = ["va", "vb", "vc"]
        if not set(need).issubset(df.columns):
            raise ValueError("3상 CSV에는 va, vb, vc 열이 필요합니다")
        x = to_pu(df[need].to_numpy().T, fs, v_rms_nominal)
        if x.shape[1] < WIN3:
            raise ValueError(f"3상 판정에는 최소 20주기({WIN3}샘플 @3,840 Hz)가 필요합니다")
    else:
        col = "v" if "v" in df.columns else df.select_dtypes("number").columns[0]
        x = to_pu(df[col].to_numpy(), fs, v_rms_nominal)
        if len(x) < WIN1:
            raise ValueError(f"판정에는 최소 10주기({WIN1}샘플 @3,840 Hz)가 필요합니다")
    if np.isnan(x).any():
        raise ValueError("빈 값이 있습니다. 보간하지 않고 멈춥니다")
    return x


# ── 모델 (혼합 SNR로 한 번 학습 — 연장 2의 결론) ─────────────────
def train_single(n_per_class_total=280, seed=20):
    per = max(1, n_per_class_total // len(TRAIN_RANGE))
    Xs, ys = [], []
    for i, s in enumerate(TRAIN_RANGE):
        X, y = S1.make_dataset(per, s, seed=seed + 100 + i); Xs.append(X); ys.append(y)
    m = classifier.build(); m.fit(AR.extract7_all(np.vstack(Xs)), np.concatenate(ys))
    return m


def train_cause(n_per_class_total=280, seed=30):
    per = max(1, n_per_class_total // len(TRAIN_RANGE3))
    Fs, ys = [], []
    for i, s in enumerate(TRAIN_RANGE3):
        X, y = S3.make_dataset(per, s, seed=seed + i)
        F, _ = F3.extract3_all(X); Fs.append(F); ys.append(y)
    m = classifier.build(); m.fit(np.vstack(Fs), np.concatenate(ys))
    return m


# ── ① 파형 판정 (단상 10주기) ──────────────────────────────
def example_single(cls, snr, seed):
    rng = np.random.default_rng(seed)
    sig = S1.CLASSES[cls][1](rng)
    if snr is not None:
        p = np.mean(sig ** 2); sig = sig + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(sig))
    return sig


def judge_single(sig, model, z=3.0):
    """10주기 파형 하나 → 세 방식의 판정과 근거"""
    a = AR.extract_adaptive(sig)
    lf, rf_ = AR.classify(a, "fixed")
    la, ra = AR.classify(a, "adaptive", z)
    f7 = AR.extract7(sig)
    proba = model.predict_proba(f7[None, :])[0]
    lm = int(model.classes_[np.argmax(proba)])
    spec = AR.cycle_spectra(sig)
    return {"a": a, "fixed": (lf, rf_), "adaptive": (la, ra), "rf": (lm, proba), "f7": f7,
            "spectrum_med": np.median(spec, axis=0), "guard": z * a["rms_sd"]}


def recommend(snr_est):
    """추정 SNR → 쓸 방식 (연장 1·2 결과에서 나온 구간)"""
    if snr_est >= 24:
        return "규칙(고정) 충분", "세 방식 정확도가 사실상 같다. 학습 데이터가 필요 없고 판정 근거를 규격으로 설명할 수 있다."
    if snr_est >= 15:
        return "규칙(적응) 또는 RF", "고정 임계값은 23 dB 아래에서 무너진다. 잡음 보정 규칙이 RF와 같은 수준을 유지한다."
    if snr_est >= 10:
        return "규칙(적응) 우선, RF는 학습 범위 확인", "혼합 학습 RF는 학습 범위(≥15 dB) 밖에서 급락했다. 이 SNR이 학습 데이터에 있었는지 먼저 확인."
    return "판정 보류 — 계측 개선", "10 dB 미만에서는 어느 방식도 신뢰하기 어렵다. 계측 배선·VT·필터를 먼저 점검."


# ── ② 이벤트 로그 (긴 기록) ────────────────────────────────
def example_record(n_windows=60, event_share=0.25, snr=25, seed=0):
    """10주기 구간을 이어 붙인 긴 기록. 구간 대부분은 정상, 일부에 이벤트 1개씩. 정답 포함."""
    rng = np.random.default_rng(seed)
    segs, truth = [], []
    for _ in range(n_windows):
        c = int(rng.integers(1, 5)) if rng.random() < event_share else 0
        segs.append(S1.CLASSES[c][1](rng)); truth.append(c)
    x = np.concatenate(segs)
    if snr is not None:
        x = x + rng.normal(0, np.sqrt(0.5 / 10 ** (snr / 10)), len(x))
    return x, np.array(truth)


def event_log(x, model, z=3.0, truth=None):
    """10주기 창으로 잘라 판정하고, 이어지는 같은 판정은 한 이벤트로 묶는다."""
    n = len(x) // WIN1
    rows = []
    for i in range(n):
        seg = x[i * WIN1:(i + 1) * WIN1]
        j = judge_single(seg, model, z)
        rows.append({"창": i, "시작 (s)": i * WIN1 / FS, "규칙(고정)": j["fixed"][0], "규칙(적응)": j["adaptive"][0],
                     "RF(혼합)": j["rf"][0], "RF 확신도": float(j["rf"][1].max()),
                     "실효값 최소": j["a"]["rms_min_c"], "실효값 최대": j["a"]["rms_max_c"],
                     "THD(보정)": j["a"]["thd_c"], "추정 SNR (dB)": j["a"]["snr_est"],
                     "근거(적응)": j["adaptive"][1]})
        if truth is not None:
            rows[-1]["정답"] = int(truth[i])
    w = pd.DataFrame(rows)
    # 판정 이벤트: 적응 규칙 또는 RF가 정상이 아니라고 본 창
    flag = (w["규칙(적응)"] != 0) | (w["RF(혼합)"] != 0)
    events, cur = [], None
    for _, r in w[flag].iterrows():
        key = (r["규칙(적응)"], r["RF(혼합)"])
        if cur and r["창"] == cur["끝 창"] + 1 and key == cur["_key"]:
            cur["끝 창"] = r["창"]; cur["실효값 최소"] = min(cur["실효값 최소"], r["실효값 최소"])
        else:
            if cur: events.append(cur)
            cur = {"_key": key, "시작 창": r["창"], "끝 창": r["창"], "시작 (s)": r["시작 (s)"],
                   "규칙(적응)": KO1[r["규칙(적응)"]], "RF(혼합)": KO1[r["RF(혼합)"]],
                   "두 방식 일치": r["규칙(적응)"] == r["RF(혼합)"], "실효값 최소": r["실효값 최소"],
                   "근거": r["근거(적응)"]}
            if truth is not None:
                cur["정답"] = KO1[int(r["정답"])]
    if cur: events.append(cur)
    ev = pd.DataFrame(events).drop(columns="_key", errors="ignore")
    if len(ev):
        ev["길이 (ms)"] = (ev["끝 창"] - ev["시작 창"] + 1) * WIN1 / FS * 1000
    return w, ev


def event_counts(ev):
    """이벤트 유형별 건수 표 (적응 규칙 판정 기준). 일어나지 않은 유형도 0건으로 보여준다."""
    order = [KO1[k] for k in sorted(KO1) if k != 0]
    if not len(ev):
        return pd.DataFrame({"이벤트": order, "건수": 0, "총 길이 (ms)": 0.0,
                             "최저 실효값 (pu)": np.nan, "두 방식 불일치": 0})
    g = ev.groupby("규칙(적응)")
    t = pd.DataFrame({
        "건수": g.size(),
        "총 길이 (ms)": g["길이 (ms)"].sum(),
        "최저 실효값 (pu)": g["실효값 최소"].min(),
        "두 방식 불일치": g["두 방식 일치"].apply(lambda s: int((~s.astype(bool)).sum())),
    })
    names = order + [n for n in t.index if n not in order]     # 정상(RF만 이상으로 본 경우) 등은 뒤에
    t = t.reindex(names).fillna({"건수": 0, "총 길이 (ms)": 0.0, "두 방식 불일치": 0})
    t = t.astype({"건수": int, "두 방식 불일치": int}).rename_axis("이벤트").reset_index()
    t["이벤트"] = t["이벤트"].replace({KO1[0]: KO1[0] + " (RF만 이상으로 판정)"})
    total = pd.DataFrame([{"이벤트": "합계", "건수": int(t["건수"].sum()),
                           "총 길이 (ms)": float(t["총 길이 (ms)"].sum()),
                           "최저 실효값 (pu)": t["최저 실효값 (pu)"].min(),
                           "두 방식 불일치": int(t["두 방식 불일치"].sum())}])
    return pd.concat([t, total], ignore_index=True)


def rms_trace(x, step=SPC // 2):
    """긴 기록 표시용 반주기 실효값 (반주기마다 한 점)"""
    r = AR.moving_rms(x, SPC // 2)[::step]
    return pd.DataFrame({"시각 (s)": np.arange(len(r)) * step / FS, "실효값 (pu)": r})


# ── ③ 잡음 내성 분석 ──────────────────────────────────────
def noise_sweep(snrs, n_per_class=100, z=3.0, seed=2):
    """같은 시험 세트에서 다섯 방식 비교 (연장 1·2를 화면용으로 줄인 판)"""
    m_mixed = train_single()
    m_clean = classifier.build(); Xc, yc = S1.make_dataset(280, 40, seed=11); m_clean.fit(AR.extract7_all(Xc), yc)
    rows = []
    for s in snrs:
        X, y = S1.make_dataset(n_per_class, s, seed=seed)
        F = AR.extract7_all(X); A = [AR.extract_adaptive(v) for v in X]
        m_own = classifier.build(); Xo, yo = S1.make_dataset(280, s, seed=11); m_own.fit(AR.extract7_all(Xo), yo)
        rows.append({"SNR (dB)": s,
                     "규칙(고정)": float((baseline.predict(F) == y).mean()),
                     "규칙(적응)": float(np.mean([AR.classify(a, "adaptive", z)[0] for a in A] == y)),
                     "RF(SNR별 학습)": float((m_own.predict(F) == y).mean()),
                     "RF(혼합 학습)": float((m_mixed.predict(F) == y).mean()),
                     "RF(깨끗한 데이터만)": float((m_clean.predict(F) == y).mean())})
    return pd.DataFrame(rows)


# ── ④ 3상 원인 분류 ──────────────────────────────────────
def example_three(cause, snr, seed):
    rng = np.random.default_rng(seed)
    return S3.add_noise(S3.GEN[cause](rng), snr, rng)


def judge_three(v, model, z=3.0):
    d = F3.extract3(v, z)
    label, path = CR.classify(d)
    proba = model.predict_proba(F3.vector(d)[None, :])[0]
    V0, V1, V2 = F3.sequence(v)
    return {"d": d, "rule": (label, path), "rf": (int(model.classes_[np.argmax(proba)]), proba),
            "seq": pd.DataFrame({"주기": np.arange(len(V1)) + 1, "정상분 V1": V1, "역상분 V2": V2, "영상분 V0": V0})}
