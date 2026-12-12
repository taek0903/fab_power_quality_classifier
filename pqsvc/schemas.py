"""API 요청·응답 스키마 (pydantic). /docs 에 그대로 보인다."""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EventCode = Literal["normal", "sag", "swell", "interruption", "harmonic"]
CauseCode = Literal["normal", "slg_fault", "three_phase_fault", "motor_start", "transformer_inrush",
                    "recloser_interruption", "nonlinear_load"]
Status = Literal["confirmed", "uncertain"]
CurveStatus = Literal["inside", "outside", "undefined"]


class _M(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ── 1층 ──
class FileOut(_M):
    id: int
    sha256: str
    meter: str | None
    name: str
    format: str
    three_phase: bool
    channels: dict[str, str]
    fs_orig: float
    fs: float
    f0: float
    v_nominal_rms: float
    n_samples: int
    duration_s: float
    start_time: str | None
    snr_db: float | None = Field(None, description="기록 전체 계측 SNR [dB] (정격 정현파 기준)")
    notes: list[str]
    uploaded_at: str


class EventOut(_M):
    id: int
    file_id: int
    occurred_at: str
    start_s: float
    end_s: float
    duration_s: float
    meter: str | None
    transformer: str | None
    phase: str
    detected_kind: str
    event: EventCode
    event_ko: str
    cause: CauseCode | None
    cause_ko: str | None
    status: Status
    reasons: list[str] = Field(description="판정 불확실 이유")
    notes: list[str]
    retained_pu: float
    max_pu: float
    thd: float
    snr_db: float
    guard_pu: float
    event_rule: str
    event_rule_reason: str
    event_rf: str
    event_rf_proba: float
    cause_rule: str | None
    cause_rule_path: list[str]
    cause_rf: str | None
    cause_rf_proba: float | None
    phase_min: dict[str, float]
    equipment_tripped: bool
    affected_groups: list[str]
    breaker_tripped: bool
    class_profile_id: str
    class_profile_version: str
    features: dict[str, float] | None = None


class EventRow(_M):
    id: int
    occurred_at: str
    meter: str | None
    transformer: str | None
    event: EventCode
    event_ko: str
    cause: CauseCode | None
    cause_ko: str | None
    status: Status
    retained_pu: float
    duration_s: float
    reasons: list[str]
    equipment_tripped: bool
    curve_status: CurveStatus | None
    profile: str | None
    n_candidates: int


# ── 2·3층 ──
class CurveResult(_M):
    curve: str
    source: str
    status: CurveStatus
    margin_pu: float | None = Field(description="잔존전압 − 곡선값 [pu]. 양수면 안쪽")
    curve_pu: float | None
    reason: str


class PrimaryCurve(_M):
    name: str | None
    reason: str
    status: CurveStatus
    margin_pu: float | None
    curve_pu: float | None


class Unit(_M):
    transformer: str | None
    breaker: str | None
    priority: Literal["A", "B", "C"] | None
    priority_basis: str
    relay_inrush_restraint: str
    coordination_note: str
    groups: list[str]
    unknown_groups: list[str] = []
    meter: str | None = None
    upstream: str | None = None


class ValueOut(_M):
    text: str
    kind: Literal["standard", "case", "vendor", "paper"]
    kind_ko: str = Field(description="규격값 / 사례값 / 제조사값 / 논문값")
    kind_hint: str
    source: str


class CandidateOut(_M):
    id: str
    title: str
    level: int
    level_ko: str
    summary: str
    values: list[ValueOut]
    site_checks: list[str]
    sources: list[str]
    author_judgment: bool
    basis_label: str = Field(description="문헌 근거 / 작성자 판단")


class MitigationOut(_M):
    note: str = Field(description="고정 문구: 검토 후보 — 최종 판단은 담당 엔지니어")
    catalog_version: str
    basis: list[str] = Field(description="적용된 우선순위 조정 근거")
    candidates: list[CandidateOut]
    sources: dict[str, dict[str, Any]]


class Repeat(_M):
    count: int
    window_days: int
    scope: str | None


class Evaluation(_M):
    profile: dict[str, str]
    unit: Unit
    inputs: dict[str, Any]
    curves: list[CurveResult]
    primary_curve: PrimaryCurve
    alarm: str | None
    repeat: Repeat
    mitigation: MitigationOut


class EvaluationMeta(_M):
    id: int
    created_at: str
    profile_id: str
    profile_version: str
    catalog_version: str
    warnings: list[str]


class DecisionOut(_M):
    candidate_id: str
    rank: int
    title: str
    level: int
    decision: Literal["adopt", "hold", "na"] | None
    decision_ko: str | None
    memo: str | None
    decided_by: str | None
    decided_at: str | None


class HistoryRow(_M):
    id: int
    created_at: str
    profile_id: str
    profile_version: str
    curve_name: str | None
    curve_status: str | None
    margin_pu: float | None
    repeat_count: int | None
    transformer: str | None
    priority: str | None
    warnings: list[str]
    is_current: bool


class EventBrief(_M):
    event: EventOut
    evaluation: Evaluation | None
    evaluation_meta: EvaluationMeta | None
    decisions: list[DecisionOut]


class EventDetail(EventBrief):
    file: FileOut
    history: list[HistoryRow]
    model_version: str


class AnalyzeResponse(_M):
    duplicate: bool = Field(description="같은 파일·같은 계측점을 이미 분석했으면 true (기존 결과 반환)")
    file: FileOut
    run_id: int | None = None
    summary: dict[str, Any] | None = None
    reports: dict[int, str] = {}
    repeat_updated: list[int] = Field([], description="이 분석으로 반복 건수가 바뀌어 다시 평가된 기존 이벤트")
    events: list[EventBrief]


# ── 요청 ──
class DecisionIn(BaseModel):
    candidate_id: str
    decision: str | None = Field(None, description="adopt/hold/na 또는 채택/보류/해당 없음. null 이면 판단 지움")
    memo: str | None = None
    decided_by: str | None = None


class DecisionsIn(BaseModel):
    items: list[DecisionIn] = Field(min_length=1)


class ReevaluateIn(BaseModel):
    profile_id: str
    event_ids: list[int] | None = Field(None, description="비우면 아래 필터에 맞는 전체")
    start: dt.date | dt.datetime | None = None
    end: dt.date | dt.datetime | None = None
    transformer: str | None = None


class ChangeOut(_M):
    event_id: int
    before: dict[str, Any] | None
    after: dict[str, Any]
    warnings: list[str]


class ReevaluateOut(_M):
    run_id: int
    profile: dict[str, str]
    count: int
    changes: list[ChangeOut]


class SummaryOut(_M):
    by: Literal["event", "cause"]
    filters: dict[str, Any]
    columns: list[str]
    rows: list[dict[str, Any]] = Field(description="마지막 행이 합계")
    cross: dict[str, Any] | None = Field(None, description="변압기 × 원인 교차표 (cross=true)")


class UnitOut(_M):
    transformer: str
    meter: str | None
    breaker: str | None
    upstream: str | None
    relay_inrush_restraint: str
    coordination_note: str
    top_priority: str | None
    loads: list[dict[str, Any]]
    exposure: dict[str, Any]


class ProfileOut(_M):
    profile_id: str
    status: str = Field(description="ok 또는 오류 메시지")
    version: str | None = None
    owner: str | None = None
    source_note: str | None = None
    classification: dict[str, Any] | None = None
    curves: list[dict[str, Any]] = []
    operation: dict[str, Any] | None = None


class ProfileValidateIn(BaseModel):
    text: str = Field(description="프로파일 YAML 내용")


class Problem(_M):
    line: int | None
    loc: str
    msg: str


class ProfileValidateOut(_M):
    ok: bool
    profile_id: str | None = None
    version: str | None = None
    problems: list[Problem] = []


class CatalogOut(_M):
    version: str
    updated: str | None
    disclaimer: str | None
    note: str
    rules: dict[str, Any]
    items: list[dict[str, Any]]
    sources: dict[str, dict[str, Any]]


class HealthOut(_M):
    status: str
    model: dict[str, Any]
    catalog: dict[str, Any]
    profiles: dict[str, str]
    default_profile: str
    db: str
    store_waveforms: bool
