"""기준 프로파일 — 회사 기준 파일 읽기·검증·허용 곡선 평가.

IEEE 1159 기본값을 코드에 박지 않고 config/profiles/*.yaml 로 뺀다.
로딩 시 pydantic 으로 검증하고, 틀리면 "몇째 줄 어느 항목이 왜 틀렸는지"를 한국어로 돌려준다.

허용 곡선 (계단형)
  points = [[d0, v0], [d1, v1], ...]  — 지속시간 d_i 이상 d_{i+1} 미만이면 최소 잔존전압 v_i
  undefined_outside = [lo, hi]        — 지속시간이 이 범위 밖이면 "곡선 규정 없음"(undefined)
  평가: 잔존전압 ≥ 곡선값 → inside, < → outside. 여유(margin) = 잔존전압 − 곡선값 [pu]
"""
from __future__ import annotations

import glob
import os
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import path as _p

PROFILE_DIR = _p("config", "profiles")
DEFAULT_PROFILE = "ieee1159_default"
EVENTS = ("sag", "swell", "interruption", "harmonic")


class ProfileError(ValueError):
    """프로파일 검증 실패. problems: [{"line", "loc", "msg"}]"""

    def __init__(self, source: str, problems: list[dict]):
        self.source, self.problems = source, problems
        lines = [f"- {p['line']}째 줄 {p['loc']}: {p['msg']}" if p.get("line") else f"- {p['loc']}: {p['msg']}"
                 for p in problems]
        super().__init__(f"기준 프로파일 오류 ({source}):\n" + "\n".join(lines))


# ── 스키마 ──────────────────────────────────────────────────
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Classification(_Strict):
    sag_pu: float = Field(gt=0, lt=1)
    swell_pu: float = Field(gt=1, le=2)
    interruption_pu: float = Field(ge=0, lt=1)
    thd_limit: float = Field(gt=0, lt=1)
    thd_limit_source: str = ""
    min_duration_cycles: float = Field(gt=0, le=60)
    guard_z: float = Field(default=3.0, ge=0, le=10)

    @model_validator(mode="after")
    def _order(self):
        if not self.interruption_pu < self.sag_pu:
            raise ValueError(f"interruption_pu({self.interruption_pu}) 는 sag_pu({self.sag_pu}) 보다 작아야 합니다")
        return self

    def thresholds(self) -> dict:
        """검출·규칙 판정에 넘기는 임계값 dict"""
        return {"sag_pu": self.sag_pu, "swell_pu": self.swell_pu, "interruption_pu": self.interruption_pu,
                "thd_limit": self.thd_limit, "min_duration_cycles": self.min_duration_cycles,
                "guard_z": self.guard_z}


class Curve(_Strict):
    name: str = Field(min_length=1)
    source: str = Field(min_length=1)
    applies_to: list[Literal["sag", "swell", "interruption", "harmonic"]] = ["sag", "interruption"]
    points: list[tuple[float, float]] = Field(min_length=1)
    undefined_outside: tuple[float, float]

    @field_validator("points")
    @classmethod
    def _points(cls, pts):
        prev = None
        for i, (d, v) in enumerate(pts):
            if d < 0:
                raise ValueError(f"{i}번째 점의 지속시간 {d} 가 음수입니다")
            if not 0 <= v <= 1.5:
                raise ValueError(f"{i}번째 점의 잔존전압 {v} pu 가 0–1.5 범위 밖입니다")
            if prev is not None and d <= prev:
                raise ValueError(f"{i}번째 점의 지속시간 {d} s 가 앞 점({prev} s)보다 크지 않습니다 — 오름차순이어야 합니다")
            prev = d
        return pts

    @model_validator(mode="after")
    def _range(self):
        lo, hi = self.undefined_outside
        if not lo < hi:
            raise ValueError(f"undefined_outside [{lo}, {hi}] — 앞 값이 뒤 값보다 작아야 합니다")
        if lo < self.points[0][0]:
            raise ValueError(f"undefined_outside 시작 {lo} s 가 첫 점({self.points[0][0]} s)보다 앞입니다 — 그 구간의 곡선값이 없습니다")
        return self

    def value_at(self, duration_s: float) -> float | None:
        """지속시간에서의 최소 잔존전압 (규정 없음이면 None)"""
        lo, hi = self.undefined_outside
        if duration_s < lo or duration_s > hi:
            return None
        v = None
        for d, val in self.points:
            if duration_s >= d:
                v = val
            else:
                break
        return v


class Operation(_Strict):
    alarm_levels: dict[str, str] = {}
    repeat_window_days: int = Field(gt=0, le=3650)
    snr_floor_db: float = Field(ge=0, le=80)
    rf_confidence_min: float = Field(ge=0, le=1)
    equipment_map_file: str
    default_curve: str | None = None

    @field_validator("equipment_map_file")
    @classmethod
    def _emap(cls, v):
        p = v if os.path.isabs(v) else _p(v)
        if not os.path.exists(p):
            raise ValueError(f"설비 구성 파일이 없습니다: {v}")
        return v

    @field_validator("alarm_levels")
    @classmethod
    def _alarm(cls, v):
        for k, e in v.items():
            if e not in EVENTS:
                raise ValueError(f"alarm_levels.{k} 의 이벤트 '{e}' 는 {', '.join(EVENTS)} 중 하나여야 합니다")
        return v


class Profile(_Strict):
    profile_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_\-]+$")
    version: str = Field(min_length=1)
    owner: str = ""
    source_note: str = ""
    classification: Classification
    tolerance_curves: list[Curve] = []
    operation: Operation

    @model_validator(mode="after")
    def _curves(self):
        names = [c.name for c in self.tolerance_curves]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"곡선 이름 중복: {', '.join(sorted(dup))}")
        dc = self.operation.default_curve
        if dc is not None and dc not in names:
            raise ValueError(f"operation.default_curve '{dc}' 가 tolerance_curves 에 없습니다")
        return self

    @property
    def equipment_map_path(self) -> str:
        p = self.operation.equipment_map_file
        return p if os.path.isabs(p) else _p(p)

    def curve(self, name: str | None) -> Curve | None:
        return next((c for c in self.tolerance_curves if c.name == name), None)

    def stamp(self) -> dict:
        return {"profile_id": self.profile_id, "version": self.version}


# ── 한국어 오류 ─────────────────────────────────────────────
_KO = {
    "missing": "필수 항목이 없습니다",
    "extra_forbidden": "알 수 없는 항목입니다 (철자 확인)",
    "float_parsing": "숫자여야 합니다", "float_type": "숫자여야 합니다",
    "int_parsing": "정수여야 합니다", "int_type": "정수여야 합니다", "int_from_float": "정수여야 합니다",
    "string_type": "문자열이어야 합니다", "list_type": "목록이어야 합니다",
    "tuple_type": "[값, 값] 형태여야 합니다", "dict_type": "항목 묶음(키: 값)이어야 합니다",
    "model_type": "항목 묶음(키: 값)이어야 합니다",
    "too_short": "값이 너무 적습니다", "too_long": "값이 너무 많습니다",
    "string_too_short": "비어 있으면 안 됩니다",
    "string_pattern_mismatch": "영문·숫자·_·- 만 쓸 수 있습니다",
    "literal_error": "허용되지 않는 값입니다",
}


def _ko_msg(err: dict) -> str:
    t = err["type"]
    if t == "value_error":
        return err["msg"].removeprefix("Value error, ")
    c = err.get("ctx", {}) or {}
    if t in ("greater_than", "greater_than_equal", "less_than", "less_than_equal"):
        op = {"greater_than": "보다 커야", "greater_than_equal": "이상이어야",
              "less_than": "보다 작아야", "less_than_equal": "이하여야"}[t]
        lim = next(iter(c.values()))
        return f"값 {err.get('input')} — {lim} {op} 합니다"
    if t == "literal_error":
        return f"'{err.get('input')}' 는 허용되지 않습니다 ({c.get('expected', '')})"
    if t in ("too_short", "too_long") and "min_length" in c:
        return f"최소 {c['min_length']}개가 필요합니다"
    return _KO.get(t, err["msg"])


def _line_of(node, loc) -> int | None:
    """yaml 노드 트리에서 loc 경로를 따라가 줄 번호(1부터)를 찾는다. 끝까지 못 가면 가장 깊이 간 곳."""
    line = node.start_mark.line + 1 if node is not None else None
    for key in loc:
        if node is None:
            break
        nxt = None
        if isinstance(node, yaml.MappingNode):
            for k, v in node.value:
                if k.value == str(key):
                    nxt = (k, v)
                    break
            if nxt:
                line = nxt[0].start_mark.line + 1
                node = nxt[1]
                continue
        elif isinstance(node, yaml.SequenceNode) and isinstance(key, int) and key < len(node.value):
            node = node.value[key]
            line = node.start_mark.line + 1
            continue
        break
    return line


def _loc_str(loc) -> str:
    s = ""
    for k in loc:
        s += f"[{k}]" if isinstance(k, int) else (f".{k}" if s else str(k))
    return s or "(파일 전체)"


def parse_profile(text: str, source: str = "<문자열>") -> Profile:
    try:
        node = yaml.compose(text)
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise ProfileError(source, [{"line": mark.line + 1 if mark else None, "loc": "YAML 문법",
                                     "msg": str(getattr(e, "problem", e))}]) from None
    if not isinstance(data, dict):
        raise ProfileError(source, [{"line": 1, "loc": "(파일 전체)", "msg": "항목 묶음(키: 값) 형태여야 합니다"}])
    try:
        return Profile.model_validate(data)
    except ValidationError as e:
        probs = []
        for err in e.errors():
            loc = tuple(x for x in err["loc"] if x not in ("function-after",))
            # tuple 원소 위치 (points[2][1]) 는 yaml 에서도 같은 경로
            probs.append({"line": _line_of(node, loc), "loc": _loc_str(loc), "msg": _ko_msg(err)})
        raise ProfileError(source, probs) from None


def load_profile(id_or_path: str = DEFAULT_PROFILE) -> Profile:
    p = id_or_path if id_or_path.endswith((".yaml", ".yml")) else os.path.join(PROFILE_DIR, id_or_path + ".yaml")
    if not os.path.exists(p):
        raise FileNotFoundError(f"기준 프로파일을 찾지 못했습니다: {id_or_path} (사용 가능: {', '.join(list_profiles())})")
    with open(p, encoding="utf-8") as f:
        prof = parse_profile(f.read(), os.path.relpath(p, _p()))
    stem = os.path.splitext(os.path.basename(p))[0]
    if not id_or_path.endswith((".yaml", ".yml")) and prof.profile_id != stem:
        raise ProfileError(p, [{"line": None, "loc": "profile_id",
                                "msg": f"파일 이름({stem})과 profile_id({prof.profile_id})가 다릅니다"}])
    return prof


def list_profiles() -> list[str]:
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(PROFILE_DIR, "*.yaml")))


# ── 허용 곡선 평가 ──────────────────────────────────────────
def evaluate_curve(curve: Curve, event: str, retained_pu: float | None, duration_s: float | None) -> dict:
    """→ {"curve", "status": inside/outside/undefined, "margin_pu", "curve_pu", "reason"}"""
    out = {"curve": curve.name, "source": curve.source, "status": "undefined", "margin_pu": None, "curve_pu": None}
    if event not in curve.applies_to:
        return {**out, "reason": f"{curve.name} 은 {event} 에 적용하지 않음"}
    if retained_pu is None or duration_s is None:
        return {**out, "reason": "잔존전압·지속시간 없음"}
    v = curve.value_at(duration_s)
    if v is None:
        lo, hi = curve.undefined_outside
        return {**out, "reason": f"지속시간 {duration_s:.3f} s 가 곡선 규정 범위 {lo}–{hi} s 밖"}
    margin = retained_pu - v
    status = "inside" if margin >= -1e-12 else "outside"
    return {**out, "status": status, "margin_pu": round(margin, 6), "curve_pu": v,
            "reason": f"{duration_s:.3f} s 에서 곡선 {v:.2f} pu, 잔존 {retained_pu:.3f} pu → "
                      + ("안쪽 (장비가 견뎌야 하는 이벤트)" if status == "inside" else "바깥 (곡선보다 깊음)")}


def evaluate_all(profile: Profile, event: str, retained_pu, duration_s) -> list[dict]:
    return [evaluate_curve(c, event, retained_pu, duration_s) for c in profile.tolerance_curves]
