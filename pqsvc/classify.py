"""1층 — 이벤트 분류와 판정 상태 (confirmed / uncertain).

검출된 구간마다
  ① 단상 이벤트: 10주기 창(가장 크게 벗어난 상) → 적응 임계값 규칙(프로파일 임계값) + 단상 RF
  ② 3상 원인   : 20주기 창(이벤트 2주기 전부터) → 원인 규칙(프로파일 임계값) + 3상 RF — 3상이고 20주기 이상일 때만

판정 상태 uncertain 조건 (이유를 모두 적는다)
  - 계측 SNR < operation.snr_floor_db
    계측 SNR = 10·log10(0.5 / σ²), σ = 기록 전체의 잡음 바닥 (adaptive_rule.noise_floor, 상 평균).
    정격 정현파 전력(0.5) 기준이라 정상 파형에서는 연구 코드의 SNR 정의와 같다.
    연구 코드의 snr_estimate(창의 신호 전력 기준)를 쓰면 깊은 강하·정전 창은 신호가 작아
    잡음이 같아도 SNR 이 낮게 나와(15 dB 기록의 정전 창 4 dB) 늘 uncertain 이 된다 → 창 값은 참고로만 남긴다.
  - 규칙과 RF 의 판정이 다름 (단상, 3상 각각)
  - RF 최고 확률 < operation.rf_confidence_min (단상, 3상 각각)

최종 레이블은 규칙 판정이다 (근거를 문장으로 설명할 수 있으므로). 규칙이 정상이고 RF 만 이상이면 RF 레이블을 쓰고 uncertain.
규칙·RF 모두 정상이면 그 구간은 이벤트에서 뺀다 (검출 단계 오검출).
이 결과는 프로파일 2·3층을 바꿔 재평가해도 바뀌지 않는다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

import adaptive_rule as AR
import features3 as F3

from . import detect as D
from . import rules as R
from .io import CYC_SINGLE, CYC_THREE, SPC, Waveform
from .models import Models
from .profile import Profile

RF_DURATION_MAX_CYCLES = 9.0     # 학습 데이터 이벤트 길이 상한 (pq_signal 0.5~9주기)
EVENT_KO = {"normal": "정상", "sag": "순시전압강하", "swell": "순시전압상승",
            "interruption": "순간정전", "harmonic": "고조파 왜형"}
CAUSE_KO = {"normal": "정상", "slg_fault": "1선 지락", "three_phase_fault": "3상 단락",
            "motor_start": "전동기 기동", "transformer_inrush": "변압기 여자돌입",
            "recloser_interruption": "재폐로 순간정전", "nonlinear_load": "비선형 부하 고조파"}


@dataclass
class EventResult:
    """분류까지 끝난 이벤트 하나 (1층 결과 — 재평가해도 바뀌지 않는다)"""
    index: int
    start_s: float
    end_s: float
    duration_s: float
    phase: str
    detected_kind: str
    retained_pu: float
    max_pu: float
    thd: float
    guard_pu: float
    phase_min: dict
    snr_est_db: float
    event: str                          # 최종 단상 레이블 (영문 코드)
    event_rule: str
    event_rule_reason: str
    event_rf: str
    event_rf_proba: float
    cause: str | None = None            # 3상 원인 (영문 코드), 3상이 아니면 None
    cause_rule: str | None = None
    cause_rule_path: list = field(default_factory=list)
    cause_rf: str | None = None
    cause_rf_proba: float | None = None
    status: str = "confirmed"
    reasons: list = field(default_factory=list)       # uncertain 이유
    notes: list = field(default_factory=list)         # 참고 사항 (판정 상태에는 영향 없음)
    features: dict = field(default_factory=dict)      # 저장용 특징값 (원시 파형 아님)
    window: tuple = (0, 0)                            # 단상 창 [샘플]

    @property
    def uncertain(self) -> bool:
        return self.status == "uncertain"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["event_ko"] = EVENT_KO.get(self.event, self.event)
        d["cause_ko"] = CAUSE_KO.get(self.cause, self.cause) if self.cause else None
        return d


def record_snr(x2: np.ndarray) -> float:
    """기록 전체의 계측 SNR [dB] — 정격 정현파 전력 0.5 / 잡음 분산 (상 평균)"""
    s2 = float(np.mean([AR.noise_floor(r)[0] ** 2 for r in x2]))
    return float(10 * np.log10(0.5 / max(s2, 1e-12)))


def _single(x2, seg, n, ph_idx, models: Models, th):
    s, e = D.window(seg, n, CYC_SINGLE)
    sig = x2[ph_idx, s:e]
    a = AR.extract_adaptive(sig)
    lab, why = R.classify_single(a, th, "adaptive")
    f7 = AR.extract7(sig)
    proba = models.single.predict_proba(f7[None, :])[0]
    rf = int(models.single.classes_[int(np.argmax(proba))])
    feats = {k: float(a[k]) for k in ("rms_min_c", "rms_max_c", "thd_c", "h3", "sigma", "rms_sd")}
    feats.update({"f7_" + k: float(v) for k, v in zip(
        ["rms_min", "rms_max", "rms_std", "event_ratio", "transient", "thd", "h3"], f7)})
    return (s, e), a, lab, why, rf, float(proba.max()), feats


def _three(x2, seg, n, models: Models, th):
    s, e = D.window(seg, n, CYC_THREE, lead_cycles=2)
    v = x2[:, s:e]
    d = F3.extract3(v, th.get("guard_z", 3.0))
    lab, path = R.classify_cause(d, th)
    proba = models.cause.predict_proba(F3.vector(d)[None, :])[0]
    rf = int(models.cause.classes_[int(np.argmax(proba))])
    feats = {"c_" + k: float(d[k]) for k in F3.FEATURES3}
    return d, lab, path, rf, float(proba.max()), feats


def classify_waveform(w: Waveform, profile: Profile, models: Models) -> tuple[list[EventResult], dict]:
    """파형 하나 → (이벤트 목록, 처리 요약)"""
    th = profile.classification.thresholds()
    op = profile.operation
    x2 = np.atleast_2d(w.x)
    n = x2.shape[1]
    phases = "abc" if x2.shape[0] == 3 else "v"
    segs = D.detect(w.x, th)
    snr_rec = record_snr(x2)
    out, dropped = [], 0
    for seg in segs:
        pi = phases.index(seg.phase) if seg.phase in phases else 0
        win, a, lab, why, rf, p1, feats = _single(x2, seg, n, pi, models, th)
        reasons, notes = [], []
        snr = snr_rec
        feats["snr_window_db"] = float(a["snr_est"])

        cause = cause_rule = cause_rf = None
        cpath, p3 = [], None
        if w.three_phase_ok:
            d, cl, cpath, crf, p3, f3 = _three(x2, seg, n, models, th)
            feats.update(f3)
            cause_rule, cause_rf = R.CAUSE_NAME[cl], R.CAUSE_NAME[crf]
        elif w.three_phase:
            notes.append(f"3상 원인 판정 생략 — 기록 {w.n_cycles:.1f}주기 < {CYC_THREE}주기")

        ev_rule, ev_rf = R.NAME[lab], R.NAME[rf]
        if ev_rule == "normal" and ev_rf == "normal" and cause_rule in (None, "normal") and cause_rf in (None, "normal"):
            dropped += 1
            continue
        event = ev_rule if ev_rule != "normal" else ev_rf
        if ev_rule == "normal":
            reasons.append(f"규칙은 정상, RF 는 {EVENT_KO[ev_rf]} — RF 판정으로 표시")

        # 판정 상태
        if snr < op.snr_floor_db:
            reasons.append(f"계측 SNR {snr:.1f} dB < 하한 {op.snr_floor_db:g} dB")
        if ev_rule != ev_rf and ev_rule != "normal":
            reasons.append(f"단상 규칙({EVENT_KO[ev_rule]})과 RF({EVENT_KO[ev_rf]}) 판정이 다름")
        if p1 < op.rf_confidence_min:
            reasons.append(f"단상 RF 최고 확률 {p1:.2f} < 기준 {op.rf_confidence_min:g}")
        if cause_rule is not None:
            cause = cause_rule if cause_rule != "normal" else cause_rf
            if cause_rule != cause_rf:
                reasons.append(f"3상 원인 규칙({CAUSE_KO[cause_rule]})과 RF({CAUSE_KO[cause_rf]}) 판정이 다름")
            if p3 < op.rf_confidence_min:
                reasons.append(f"3상 RF 최고 확률 {p3:.2f} < 기준 {op.rf_confidence_min:g}")
        dur_cyc = (seg.end - seg.start) / SPC
        if dur_cyc > RF_DURATION_MAX_CYCLES and seg.kind != "harmonic":
            notes.append(f"지속 {dur_cyc:.1f}주기 — RF 학습 데이터(≤ {RF_DURATION_MAX_CYCLES:g}주기) 범위 밖. 규칙 판정을 우선해서 볼 것")
        if seg.guard_pu > 0.02:
            if seg.kind == "harmonic":
                notes.append(f"잡음 보호대로 실제 THD 검출 기준 {th['thd_limit'] + seg.guard_pu:.3f}")
            else:
                notes.append(f"잡음 보호대 {seg.guard_pu:.3f} pu — 실제 강하 검출 기준 {th['sag_pu'] - seg.guard_pu:.3f} pu")

        out.append(EventResult(
            index=len(out), start_s=seg.start / w.fs, end_s=seg.end / w.fs, duration_s=seg.duration_s(w.fs),
            phase=seg.phase, detected_kind=seg.kind, retained_pu=seg.retained_pu, max_pu=seg.max_pu,
            thd=seg.thd, guard_pu=seg.guard_pu, phase_min=seg.phase_min, snr_est_db=snr,
            event=event, event_rule=ev_rule, event_rule_reason=why, event_rf=ev_rf, event_rf_proba=p1,
            cause=cause, cause_rule=cause_rule, cause_rule_path=cpath, cause_rf=cause_rf, cause_rf_proba=p3,
            status="uncertain" if reasons else "confirmed", reasons=reasons, notes=notes,
            features=feats, window=win))
    summary = {"detected": len(segs), "events": len(out), "dropped_as_normal": dropped, "snr_db": snr_rec,
               "three_phase_cause": w.three_phase_ok, "classification": th}
    return out, summary
